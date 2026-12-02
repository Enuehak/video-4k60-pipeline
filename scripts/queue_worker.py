#!/usr/bin/env python3
"""Pull the openbot.ink video master queue and return 60 fps masters.

Runs on a public GitHub Actions runner (free minutes for public repos) with no
secrets: the queue and the ingest endpoint live on openbot.ink and are guarded by
a one-time key that the backend hands out with each job.

Environment:
  VIDEO_API   base URL of the site (default https://openbot.ink)
  MAX_JOBS    how many queue items to process in one run (default 2)
  MAX_SECONDS skip jobs longer than this (default 60)
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

BASE = os.getenv("VIDEO_API", "https://openbot-web2-enuehak-dev.apps.rm2.thpm.p1.openshiftapps.com").rstrip("/")
MAX_JOBS = int(os.getenv("MAX_JOBS", "2"))
MAX_SECONDS = float(os.getenv("MAX_SECONDS", "60"))
UA = {"User-Agent": "openbot-master/1.0 (+https://openbot.ink)"}


def retarget(url: str) -> str:
    """Serve every call from the router host: openbot.ink's chain misses the intermediate CA."""
    from urllib.parse import urlsplit, urlunsplit

    parts = urlsplit(url)
    base = urlsplit(BASE)
    return urlunsplit((base.scheme, base.netloc, parts.path, parts.query, ""))


def http(url: str, data: bytes | None = None, headers: dict | None = None, timeout: int = 600):
    merged = dict(UA)
    if headers:
        merged.update(headers)
    req = urllib.request.Request(url, data=data, headers=merged,
                                 method="POST" if data is not None else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, resp.read()


def probe(path: Path) -> dict:
    p = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                        "stream=width,height,avg_frame_rate:format=duration", "-of", "json", str(path)],
                       capture_output=True, text=True)
    data = json.loads(p.stdout or "{}")
    stream = (data.get("streams") or [{}])[0]
    num, _, den = str(stream.get("avg_frame_rate") or "0/1").partition("/")
    return {"width": stream.get("width", 0), "height": stream.get("height", 0),
            "fps": round(float(num) / float(den or 1), 3),
            "duration": round(float((data.get("format") or {}).get("duration") or 0), 3)}


def master(src: Path, dst: Path, height: int, duration: float) -> dict:
    """Lanczos upscale + real 60 fps timeline (motion interpolation where it fits the budget)."""
    width = {720: 1280, 1080: 1920, 1440: 2560, 2160: 3840}.get(height, 1920)
    use_motion = duration <= 12 and height <= 1440
    steps = [
        f"scale={width}:{height}:force_original_aspect_ratio=increase:flags=lanczos",
        f"crop={width}:{height}",
        "setsar=1",
    ]
    if use_motion:
        steps.append("minterpolate=fps=60:mi_mode=mci:mc_mode=aobmc:vsbmc=1")
    else:
        steps.append("fps=60")
    steps.append(f"tpad=stop_mode=clone:stop_duration=1.0")
    steps.append(f"trim=duration={duration:.3f}")
    steps.append("setpts=PTS-STARTPTS")
    cmd = ["ffmpeg", "-hide_banner", "-y", "-i", str(src), "-vf", ",".join(steps),
           "-r", "60", "-frames:v", str(int(round(duration * 60))),
           "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", "-an", str(dst)]
    started = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0 or not dst.is_file():
        raise RuntimeError("ffmpeg failed: " + p.stderr[-400:])
    info = probe(dst)
    info["seconds_taken"] = round(time.time() - started, 1)
    info["interp"] = "minterpolate" if use_motion else "fps"
    return info


def handle(item: dict, workdir: Path) -> str:
    job_id = item["id"]
    duration = float(item.get("duration") or 0)
    height = int(item.get("height") or 1080)
    if duration <= 0 or duration > MAX_SECONDS:
        return "skip length=%.1f" % duration
    src = workdir / ("%s-src.mp4" % job_id)
    dst = workdir / ("%s-master.mp4" % job_id)
    status, body = http(retarget(item["source_url"]), timeout=900)
    if status != 200 or len(body) < 20000:
        return "source %d" % status
    src.write_bytes(body)
    info = master(src, dst, height, duration)
    post_status, post_body = http(retarget(item["ingest_url"]), data=dst.read_bytes(),
                                  headers={"Content-Type": "video/mp4"}, timeout=900)
    return "ingested %d %s -> %s" % (post_status, json.dumps(info), post_body[:160].decode("utf-8", "replace"))


def main() -> int:
    try:
        status, body = http(BASE + "/api/video/quota?queue=1", timeout=60)
    except Exception as exc:  # noqa: BLE001
        print("queue fetch failed:", exc)
        return 0
    try:
        data = json.loads(body)
    except Exception:  # noqa: BLE001
        print("bad queue payload", body[:200])
        return 0
    items = data.get("pending_masters") or []
    print("queue", len(items), "jobs")
    if not items:
        return 0
    workdir = Path(tempfile.mkdtemp(prefix="openbot-master-"))
    try:
        for item in items[:MAX_JOBS]:
            try:
                print(item["id"], handle(item, workdir))
            except Exception as exc:  # noqa: BLE001
                print(item["id"], "FAILED", str(exc)[:300])
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
