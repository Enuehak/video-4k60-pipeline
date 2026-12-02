#!/usr/bin/env python3
"""4K 60fps video mastering pipeline.

Takes a source video (URL or generated test clip), upscales it to 3840x2160 with
lanczos + unsharp, converts it to a constant 60fps timeline, and encodes a
10-bit master (HEVC 10-bit, ProRes 422, or high-quality H.264).

Artifacts are written to ./output. When HF_TOKEN and --hf-repo-id are given the
master plus a JSON report are uploaded to a Hugging Face Dataset and a public
URL is printed.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

WIDTH = 3840
HEIGHT = 2160
FPS = 60

CODECS = {
    # name: (ffmpeg video args, output extension, pixel format shown in report)
    "hevc_10bit": (
        [
            "-c:v", "libx265",
            "-preset", "ultrafast",
            "-crf", "20",
            "-pix_fmt", "yuv420p10le",
            "-tag:v", "hvc1",
            "-x265-params", "log-level=error:keyint=60:min-keyint=60",
            "-c:a", "aac", "-b:a", "192k",
        ],
        "mp4",
        "yuv420p10le",
    ),
    "prores": (
        [
            "-c:v", "prores_ks",
            "-profile:v", "2",           # ProRes 422
            "-pix_fmt", "yuv422p10le",
            "-vendor", "apl0",
            "-c:a", "pcm_s16le",
        ],
        "mov",
        "yuv422p10le",
    ),
    "h264_hq": (
        [
            "-c:v", "libx264",
            "-preset", "veryfast",
            "-crf", "16",
            "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k",
            "-movflags", "+faststart",
        ],
        "mp4",
        "yuv420p",
    ),
}


def run(cmd: list[str], **kwargs) -> subprocess.CompletedProcess:
    print("+ " + " ".join(cmd), flush=True)
    return subprocess.run(cmd, text=True, **kwargs)


def probe(path: Path) -> dict:
    out = run(
        [
            "ffprobe", "-v", "error", "-print_format", "json",
            "-show_streams", "-show_format", str(path),
        ],
        capture_output=True, check=True,
    ).stdout
    data = json.loads(out)
    video = next(s for s in data["streams"] if s.get("codec_type") == "video")
    audio = next((s for s in data["streams"] if s.get("codec_type") == "audio"), None)
    num, den = (video.get("avg_frame_rate") or "0/1").split("/")
    fps = float(num) / float(den) if float(den) else 0.0
    return {
        "file": path.name,
        "size_bytes": path.stat().st_size,
        "width": int(video["width"]),
        "height": int(video["height"]),
        "fps": round(fps, 3),
        "r_frame_rate": video.get("r_frame_rate"),
        "pix_fmt": video.get("pix_fmt"),
        "codec": video.get("codec_name"),
        "profile": video.get("profile"),
        "nb_frames": int(video.get("nb_frames") or 0),
        "duration_s": round(float(data["format"].get("duration", 0.0)), 3),
        "bit_rate": int(data["format"].get("bit_rate") or 0),
        "audio": (audio or {}).get("codec_name"),
        "container": data["format"].get("format_name"),
    }


def make_test_clip(dest: Path, duration: float, prompt: str) -> Path:
    """Deterministic offline test clip: moving pattern + timecode + tone."""
    font_candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ]
    font = next((f for f in font_candidates if Path(f).exists()), None)
    label = "PICKLE 4K60 MASTER PIPELINE"
    vf = "format=yuv420p"
    if font:
        vf = (
            f"drawtext=fontfile={font}:text='{label}':fontcolor=white:fontsize=64:"
            "x=(w-text_w)/2:y=80:box=1:boxcolor=black@0.35:boxborderw=20,"
            f"drawtext=fontfile={font}:text='%{{pts\\:hms}}':"
            "fontcolor=yellow:fontsize=48:x=(w-text_w)/2:y=h-140,"
            "format=yuv420p"
        )
    run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", f"testsrc2=size=1920x1080:rate=30:duration={duration}",
            "-f", "lavfi", "-i", f"sine=frequency=440:sample_rate=48000:duration={duration}",
            "-vf", vf,
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k", "-shortest", str(dest),
        ],
        check=True,
    )
    (dest.parent / "prompt.txt").write_text(prompt or "(no prompt)", encoding="utf-8")
    return dest


def fetch_source(url: str, dest: Path) -> Path:
    """Download a source video: yt-dlp first (handles most sites), curl fallback."""
    ytdlp = shutil.which("yt-dlp")
    if ytdlp:
        fmt = "bv*[height<=2160]+ba/b[height<=2160]/b"
        proc = run(
            [ytdlp, "--no-playlist", "-f", fmt, "--merge-output-format", "mp4",
             "-o", str(dest), url],
            capture_output=True,
        )
        if proc.returncode == 0 and dest.exists() and dest.stat().st_size > 0:
            return dest
        print("yt-dlp failed, falling back to curl:\n" + (proc.stderr or "")[-1500:], flush=True)
    proc = run(
        ["curl", "-fsSL", "--max-time", "900", "-o", str(dest), url],
        capture_output=True,
    )
    if proc.returncode != 0 or not dest.exists() or dest.stat().st_size == 0:
        raise SystemExit(f"source download failed: {(proc.stderr or '')[-800:]}")
    return dest


def build_filters(interp: str) -> str:
    if interp == "motion":
        # True motion-compensated interpolation (slow; best for short clips).
        interp_filter = (
            f"minterpolate=fps={FPS}:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1"
        )
    else:
        # Fast constant-framerate path: frame duplication / blending-free, CPU safe.
        interp_filter = f"fps={FPS}"
    return ",".join(
        [
            interp_filter,
            # minterpolate can end a hair short on timestamps; clone the tail so the
            # -frames:v cap below always fills a full 60fps timeline.
            "tpad=stop_mode=clone:stop_duration=1",
            f"scale={WIDTH}:{HEIGHT}:flags=lanczos+accurate_rnd+full_chroma_int",
            "unsharp=5:5:0.8:3:3:0.4",
            "setsar=1",
        ]
    )


def master(input_path: Path, outdir: Path, codec: str, interp: str, duration: float) -> Path:
    video_args, ext, _ = CODECS[codec]
    frames = max(1, int(round(duration * FPS)))
    out = outdir / f"master_{WIDTH}x{HEIGHT}_{FPS}fps_{codec}.{ext}"
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "warning", "-stats",
        # trim the input, not the output: cutting afterwards can drop interpolated
        # frames at the tail and leave the stream short of a full 60fps timeline.
        "-t", f"{duration}",
        "-i", str(input_path),
        "-vf", build_filters(interp),
        "-r", str(FPS),
        "-frames:v", str(frames),
        *video_args,
        "-map_metadata", "-1",
        "-metadata", f"title=4K60 master ({codec})",
        "-metadata", "comment=Generated by github.com/Enuehak/video-4k60-pipeline",
        str(out),
    ]
    run(cmd, check=True)
    return out


def summarize(report: dict) -> None:
    frames_ok = (
        report["nb_frames"] <= 0
        or report["nb_frames"] >= report["duration_s"] * FPS * 0.98
    )
    ok = (
        report["width"] == WIDTH
        and report["height"] == HEIGHT
        and abs(report["fps"] - FPS) < 0.5
        and report["nb_frames"] > 0
        and frames_ok
    )
    report["verified_4k60"] = ok
    lines = [
        "## 4K 60fps master report",
        "",
        f"- **Resolution**: {report['width']}x{report['height']}",
        f"- **Frame rate**: {report['fps']} fps ({report['nb_frames']} frames)",
        f"- **Frames check**: {'OK' if frames_ok else 'SHORT (dropped frames at the tail)'}",
        f"- **Codec**: {report['codec']} / {report['profile']} / {report['pix_fmt']}",
        f"- **Duration**: {report['duration_s']}s",
        f"- **Size**: {report['size_bytes'] / 1_048_576:.1f} MiB",
        f"- **4K60 verified**: {'YES' if ok else 'NO'}",
    ]
    text = "\n".join(lines)
    print(text, flush=True)
    step_summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if step_summary:
        with open(step_summary, "a", encoding="utf-8") as fh:
            fh.write(text + "\n")
    if not ok:
        raise SystemExit("output is not 3840x2160@60 -> aborting")


def upload_hf(outdir: Path, report: dict, repo_id: str) -> dict:
    from huggingface_hub import HfApi  # imported lazily

    token = os.environ.get("HF_TOKEN", "").strip()
    result = {"repo_id": repo_id, "uploaded": False}
    if not token:
        msg = "HF_TOKEN secret not set -> artifact-only run (no Hugging Face upload)."
        print(msg, flush=True)
        result["message"] = msg
        return result
    api = HfApi(token=token)
    try:
        api.create_repo(repo_id=repo_id, repo_type="dataset", exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        target_dir = f"{stamp}/{report['codec']}"
        url = api.upload_file(
            path_or_fileobj=str(outdir / report["file"]),
            path_in_repo=f"{target_dir}/{report['file']}",
            repo_id=repo_id,
            repo_type="dataset",
        )
        api.upload_file(
            path_or_fileobj=str(outdir / "master_report.json"),
            path_in_repo=f"{target_dir}/master_report.json",
            repo_id=repo_id,
            repo_type="dataset",
        )
        result.update(
            uploaded=True,
            public_url=str(url),
            dataset_url=f"https://huggingface.co/datasets/{repo_id}/tree/main/{target_dir}",
        )
        print(f"Hugging Face upload OK: {url}", flush=True)
    except Exception as exc:  # noqa: BLE001 - report, don't lose the artifact
        result["message"] = f"HF upload failed: {type(exc).__name__}: {exc}"
        print(result["message"], flush=True)
    return result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-url", default="")
    ap.add_argument("--prompt", default="")
    ap.add_argument("--codec", default="hevc_10bit", choices=sorted(CODECS))
    ap.add_argument("--interp", default="fast", choices=["fast", "motion"])
    ap.add_argument("--duration", type=float, default=4.0)
    ap.add_argument("--hf-repo-id", default="")
    args = ap.parse_args()

    started = time.time()
    work = Path("work")
    outdir = Path("output")
    work.mkdir(exist_ok=True)
    outdir.mkdir(exist_ok=True)

    if not shutil.which("ffmpeg"):
        raise SystemExit("ffmpeg not found on PATH")

    if args.source_url:
        print(f"Fetching source: {args.source_url}", flush=True)
        input_path = fetch_source(args.source_url, work / "source.mp4")
    else:
        print("No source_url -> generating test clip", flush=True)
        input_path = make_test_clip(work / "source.mp4", args.duration, args.prompt)

    src = probe(input_path)
    print("source: " + json.dumps(src), flush=True)

    src_duration = float(src.get("duration_s") or 0.0)
    effective = min(args.duration, src_duration) if src_duration > 0 else args.duration
    master_path = master(input_path, outdir, args.codec, args.interp, effective)
    report = probe(master_path)
    report.update(
        codec_requested=args.codec,
        interp=args.interp,
        target_duration_s=round(effective, 3),
        source={"url": args.source_url or None,
                "prompt": args.prompt or None,
                "probe": src},
        pipeline={
            "scale": f"{WIDTH}x{HEIGHT} lanczos+accurate_rnd+full_chroma_int",
            "sharpen": "unsharp=5:5:0.8:3:3:0.4",
            "fps_interp": args.interp,
            "target_fps": FPS,
        },
        elapsed_s=round(time.time() - started, 1),
    )
    summarize(report)

    if args.hf_repo_id:
        report["huggingface"] = upload_hf(outdir, report, args.hf_repo_id)
    else:
        report["huggingface"] = {"uploaded": False, "message": "hf_repo_id not provided"}

    (outdir / "master_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    if args.prompt:
        (outdir / "prompt.txt").write_text(args.prompt, encoding="utf-8")

    hf = report["huggingface"]
    extra = ""
    if hf.get("public_url"):
        extra = f"\n- **Hugging Face**: {hf['public_url']}"
    elif hf.get("message"):
        extra = f"\n- **Hugging Face**: {hf['message']}"
    step_summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if step_summary:
        with open(step_summary, "a", encoding="utf-8") as fh:
            fh.write(
                f"\n- **Elapsed**: {report['elapsed_s']}s"
                f"\n- **File**: `{report['file']}`{extra}\n"
            )
    print(f"DONE in {report['elapsed_s']}s -> {master_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
