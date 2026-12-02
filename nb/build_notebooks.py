"""Builds notebooks/colab_4k60_gpu.ipynb and notebooks/kaggle_4k60_gpu.ipynb."""
import json
import pathlib


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": text.strip("\n").splitlines(keepends=True),
    }


COMMON_HELPERS = '''
def sh(cmd, check=True, **kw):
    """Run a shell command (list or string) and echo it."""
    print("+", cmd if isinstance(cmd, str) else " ".join(map(str, cmd)), flush=True)
    return subprocess.run(cmd, shell=isinstance(cmd, str), text=True, check=check, **kw)


def probe(path):
    """ffprobe one file -> dict with the fields the master check needs."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-print_format", "json", "-show_streams", "-show_format", str(path)],
        capture_output=True, text=True, check=True,
    ).stdout
    data = json.loads(out)
    v = next(s for s in data["streams"] if s.get("codec_type") == "video")
    a = next((s for s in data["streams"] if s.get("codec_type") == "audio"), None)
    num, den = (v.get("avg_frame_rate") or "0/1").split("/")
    return {
        "file": pathlib.Path(path).name,
        "size_bytes": pathlib.Path(path).stat().st_size,
        "width": int(v["width"]),
        "height": int(v["height"]),
        "fps": round(float(num) / float(den), 3) if float(den) else 0.0,
        "pix_fmt": v.get("pix_fmt"),
        "codec": v.get("codec_name"),
        "profile": v.get("profile"),
        "nb_frames": int(v.get("nb_frames") or 0),
        "duration_s": round(float(data["format"].get("duration", 0.0)), 3),
        "audio": (a or {}).get("codec_name"),
    }


CODECS = {
    "hevc_10bit": (["-c:v", "libx265", "-preset", "medium", "-crf", "20",
                    "-pix_fmt", "yuv420p10le", "-tag:v", "hvc1"], "mp4"),
    "prores": (["-c:v", "prores_ks", "-profile:v", "2", "-pix_fmt", "yuv422p10le",
                "-vendor", "apl0"], "mov"),
    "h264_hq": (["-c:v", "libx264", "-preset", "slow", "-crf", "16",
                 "-pix_fmt", "yuv420p", "-movflags", "+faststart"], "mp4"),
}


def master_4k60(src, codec=CODEC, out_name=None):
    """lanczos 4K + unsharp + 60fps timeline -> 10-bit master, verified with ffprobe."""
    args, ext = CODECS[codec]
    out = OUT / (out_name or f"master_3840x2160_60fps_{codec}.{ext}")
    sh([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "warning", "-stats",
        "-i", str(src),
        "-vf", "fps=60,scale=3840:2160:flags=lanczos+accurate_rnd+full_chroma_int,"
               "unsharp=5:5:0.8:3:3:0.4,setsar=1",
        "-r", "60", *args, "-c:a", "aac", "-b:a", "192k",
        "-map_metadata", "-1", str(out),
    ])
    r = probe(out)
    assert r["width"] == 3840 and r["height"] == 2160, r
    assert abs(r["fps"] - 60) < 0.5, r
    assert r["pix_fmt"] in ("yuv420p10le", "yuv422p10le", "yuv420p"), r
    print(json.dumps(r, ensure_ascii=False, indent=2))
    return out, r
'''

SOURCE_CELL = '''
SRC = WORK / "source.mp4"

def test_clip(dest):
    """Offline fallback clip: moving pattern + timecode + tone (no model needed)."""
    sh(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", f"testsrc2=size=1280x720:rate=30:duration={DURATION}",
        "-f", "lavfi", "-i", f"sine=frequency=440:sample_rate=48000:duration={DURATION}",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "128k", "-shortest", str(dest)])
    return dest


def t2v_ltx(prompt, dest):
    """LTX-Video 2B text-to-video on a T4 (fp16, CPU offload + VAE tiling)."""
    import torch
    from diffusers import LTXPipeline
    from diffusers.utils import export_to_video

    pipe = LTXPipeline.from_pretrained("Lightricks/LTX-Video", torch_dtype=torch.float16)
    pipe.enable_model_cpu_offload()
    pipe.vae.enable_tiling()
    frame_count = max(49, (int(DURATION * 24) // 8) * 8 + 1)   # LTX needs 8k+1 frames
    frames = pipe(
        prompt=prompt, width=768, height=512, num_frames=frame_count,
        num_inference_steps=30, guidance_scale=3.0,
    ).frames[0]
    export_to_video(frames, str(dest), fps=24)
    return dest


if MODE == "video" and SRC_URL:
    sh(["pip", "install", "-q", "yt-dlp"])
    if sh(["yt-dlp", "--no-playlist", "-f", "bv*[height<=2160]+ba/b",
           "-o", str(SRC), SRC_URL], check=False).returncode != 0:
        sh(["curl", "-fsSL", "-o", str(SRC), SRC_URL])
elif MODE == "t2v" and PROMPT:
    try:
        t2v_ltx(PROMPT, SRC)
    except Exception as exc:
        print("LTX-Video 실패 -> 테스트 클립으로 계속:", type(exc).__name__, exc)
        test_clip(SRC)
else:
    test_clip(SRC)

print(probe(SRC))
'''

ESRGAN_CELL = '''
if USE_REALESRGAN:
    try:
        sh(["pip", "install", "-q", "basicsr", "facexlib", "gfpgan"], check=False)
        # basicsr가 최신 torchvision에서 functional_tensor를 찾지 못하는 문제 보정
        import torchvision
        try:
            import torchvision.transforms.functional_tensor  # noqa: F401
        except Exception:
            import torchvision.transforms.functional as _F
            sys.modules["torchvision.transforms.functional_tensor"] = _F

        repo = pathlib.Path("/content/Real-ESRGAN")
        if not repo.exists():
            sh(["git", "clone", "-q", "--depth", "1",
                "https://github.com/xinntao/Real-ESRGAN", str(repo)])
        weights = repo / "weights/RealESRGAN_x4plus.pth"
        if not weights.exists():
            weights.parent.mkdir(parents=True, exist_ok=True)
            sh(["wget", "-q", "-O", str(weights),
                "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth"])

        info = probe(SRC)
        outscale = 4 if info["width"] < 1000 else 2      # 3840 폭을 목표로
        frames_in, frames_out = WORK / "frames", WORK / "frames_up"
        for d in (frames_in, frames_out):
            shutil.rmtree(d, ignore_errors=True)
            d.mkdir(parents=True)
        sh(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(SRC),
            "-qscale:v", "1", str(frames_in / "%06d.png")])
        sh(["python", str(repo / "inference_realesrgan.py"),
            "-n", "RealESRGAN_x4plus", "-i", str(frames_in), "-o", str(frames_out),
            "--outscale", str(outscale), "--half", "--tile", "256", "--suffix", ""])
        upscaled = WORK / "upscaled.mp4"
        sh(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-framerate", str(info["fps"]), "-i", str(frames_out / "%06d.png"),
            "-i", str(SRC), "-map", "0:v", "-map", "1:a?", "-c:v", "libx264",
            "-crf", "12", "-preset", "medium", "-pix_fmt", "yuv420p",
            "-c:a", "copy", "-shortest", str(upscaled)])
        SRC = upscaled
        print("Real-ESRGAN 업스케일 완료:", probe(SRC))
    except Exception as exc:
        print("Real-ESRGAN 실패 -> lanczos 업스케일로 계속:", type(exc).__name__, exc)
else:
    print("Real-ESRGAN 건너뜀 (ffmpeg lanczos가 4K 규격을 맞춥니다)")
'''

RIFE_CELL = '''
RIFE_OK = False
if USE_RIFE:
    rife_dir = pathlib.Path("/content/Practical-RIFE")
    if not rife_dir.exists():
        sh(["git", "clone", "-q", "--depth", "1", "https://github.com/hzwer/Practical-RIFE", str(rife_dir)])
    weight_zip = rife_dir / "RIFE_trained_model_v3.6.zip"
    if not weight_zip.exists():
        sh(["gdown", "--fuzzy",
            "https://drive.google.com/file/d/1VIR_AatOkCYz_F5sOCG--LnFOtlu3DK4/view",
            "-O", str(weight_zip)], check=False)
    if weight_zip.exists():
        sh(["unzip", "-q", "-o", str(weight_zip)], check=False)
        sh(["git", "checkout", "-q", "--", "."], check=False)
    if sh(["python", "inference_video.py", "--multi=2.0",
           f"--video={SRC}", f"--output={WORK / 'rife60.mp4'}"],
          check=False, cwd=str(rife_dir)).returncode == 0 and (WORK / "rife60.mp4").exists():
        SRC = WORK / "rife60.mp4"
        RIFE_OK = True
        print("RIFE 보간 완료:", probe(SRC))
    else:
        print("RIFE 실패 -> ffmpeg minterpolate로 60fps 보간")

if not RIFE_OK:
    sh(["ffmpeg", "-y", "-hide_banner", "-loglevel", "warning",
        "-i", str(SRC),
        "-vf", "minterpolate=fps=60:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1",
        "-c:v", "libx264", "-crf", "14", "-preset", "medium", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", str(WORK / "interp.mp4")])
    SRC = WORK / "interp.mp4"
'''

ENCODE_CELL = '''
# 최종 4K60 마스터: RIFE/ESRGAN을 건너뛰었더라도 이 단계가 규격을 보장합니다.
master, report = master_4k60(SRC, codec=CODEC)
(OUT / "master_report.json").write_text(json.dumps({"master": report, "prompt": PROMPT,
                                                    "mode": MODE}, indent=2, ensure_ascii=False))
print("마스터:", master, master.stat().st_size / 1_048_576, "MiB")
'''

COLAB_DELIVERY = '''
import requests

def hf_token():
    try:
        from google.colab import userdata
        return userdata.get("HF_TOKEN")
    except Exception:
        return os.environ.get("HF_TOKEN", "")

token = hf_token()
if token and HF_REPO:
    from huggingface_hub import HfApi
    api = HfApi(token=token)
    api.create_repo(repo_id=HF_REPO, repo_type="dataset", exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    for f in (master, OUT / "master_report.json"):
        api.upload_file(path_or_fileobj=str(f), path_in_repo=f"{stamp}/{f.name}",
                        repo_id=HF_REPO, repo_type="dataset")
    url = f"https://huggingface.co/datasets/{HF_REPO}/resolve/main/{stamp}/{master.name}"
    print("HF 공개 URL:", url)
else:
    print("HF_TOKEN(Colab 시크릿)이 없어 업로드를 건너뜁니다 -> 좌측 파일창에서 master 파일을 내려받으세요")

gh_token = os.environ.get("GH_TOKEN", "")
if gh_token and GH_REPO:
    headers = {"Authorization": f"Bearer {gh_token}", "Accept": "application/vnd.github+json"}
    rel = requests.post(f"https://api.github.com/repos/{GH_REPO}/releases",
                        headers=headers, json={"tag_name": f"master-{time.strftime('%Y%m%d-%H%M%S')}",
                                               "name": "4K60 master"}).json()
    with open(master, "rb") as fh:
        r = requests.post(f"https://uploads.github.com/repos/{GH_REPO}/releases/{rel['id']}/assets",
                          headers={**headers, "Content-Type": "application/octet-stream"},
                          params={"name": master.name}, data=fh)
    print("GitHub Release 자산:", r.status_code, r.json().get("browser_download_url"))

rh_route, rh_token = os.environ.get("REDHAT_ROUTE", ""), os.environ.get("REDHAT_TOKEN", "")
if rh_route and rh_token:
    with open(master, "rb") as fh:
        r = requests.put(rh_route.rstrip("/") + "/" + master.name,
                         headers={"Authorization": f"Bearer {rh_token}"}, data=fh, timeout=1800)
    print("Red Hat OpenShift 업로드:", r.status_code)
'''

KAGGLE_DELIVERY = '''
import requests

def hf_token():
    try:
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret("HF_TOKEN")
    except Exception:
        return os.environ.get("HF_TOKEN", "")

token = hf_token()
if token and HF_REPO:
    from huggingface_hub import HfApi
    api = HfApi(token=token)
    api.create_repo(repo_id=HF_REPO, repo_type="dataset", exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    for f in (master, OUT / "master_report.json"):
        api.upload_file(path_or_fileobj=str(f), path_in_repo=f"{stamp}/{f.name}",
                        repo_id=HF_REPO, repo_type="dataset")
    print("HF 공개 URL:", f"https://huggingface.co/datasets/{HF_REPO}/resolve/main/{stamp}/{master.name}")
else:
    print("Kaggle Secrets의 HF_TOKEN이 없어 업로드를 건너뜁니다 -> /kaggle/working 에서 파일을 내려받으세요")

gh_token = os.environ.get("GH_TOKEN", "")
if gh_token and GH_REPO:
    headers = {"Authorization": f"Bearer {gh_token}", "Accept": "application/vnd.github+json"}
    rel = requests.post(f"https://api.github.com/repos/{GH_REPO}/releases",
                        headers=headers, json={"tag_name": f"master-{time.strftime('%Y%m%d-%H%M%S')}",
                                               "name": "4K60 master"}).json()
    with open(master, "rb") as fh:
        r = requests.post(f"https://uploads.github.com/repos/{GH_REPO}/releases/{rel['id']}/assets",
                          headers={**headers, "Content-Type": "application/octet-stream"},
                          params={"name": master.name}, data=fh)
    print("GitHub Release 자산:", r.status_code, r.json().get("browser_download_url"))
'''


def build(platform: str) -> dict:
    colab = platform == "colab"
    work = "/content/4k60" if colab else "/kaggle/working/4k60"
    setup_setup = (
        '''#@title 1) GPU · ffmpeg 확인
import os, sys, json, time, shutil, subprocess, pathlib
print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                     capture_output=True, text=True).stdout.strip() or "GPU 없음")
if not shutil.which("ffmpeg"):
    subprocess.run("apt-get -qq update && apt-get -qq install -y ffmpeg fonts-dejavu-core",
                   shell=True, check=True)
print(subprocess.run(["ffmpeg", "-hide_banner", "-version"], capture_output=True, text=True
                     ).stdout.splitlines()[0])'''
        if colab else
        '''#@title 1) GPU · ffmpeg 확인 (Kaggle T4 x2 세션)
import os, sys, json, time, shutil, subprocess, pathlib
print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                     capture_output=True, text=True).stdout.strip() or "GPU 없음")
if not shutil.which("ffmpeg"):
    subprocess.run("apt-get -qq update && apt-get -qq install -y ffmpeg", shell=True, check=True)
print(subprocess.run(["ffmpeg", "-hide_banner", "-version"], capture_output=True, text=True
                     ).stdout.splitlines()[0])'''
    )
    pip_cell = (
        '''%pip -q install "diffusers>=0.32" transformers accelerate safetensors huggingface_hub gdown requests imageio imageio-ffmpeg
import torch
print("torch", torch.__version__, "| cuda", torch.cuda.is_available(),
      "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-")'''
        if colab else
        '''!pip -q install "diffusers>=0.32" transformers accelerate safetensors huggingface_hub gdown requests imageio imageio-ffmpeg
import torch
print("torch", torch.__version__, "| cuda", torch.cuda.is_available(),
      "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-")'''
    )
    config_cell = f'''#@title 2) 설정
MODE = "video"          # "video": SRC_URL 입력 영상 | "t2v": LTX-Video 생성 | "test": 테스트 클립
SRC_URL = ""            # 예: https://media.w3.org/2010/05/sintel/trailer.mp4
PROMPT = "a cinematic drone shot over Seoul at golden hour, ultra detailed"
DURATION = 4            # t2v/test 클립 길이(초)
CODEC = "hevc_10bit"    # "hevc_10bit" | "prores" | "h264_hq"
USE_REALESRGAN = True    # Real-ESRGAN 4K 업스케일 (실패하면 자동으로 lanczos)
USE_RIFE = True         # RIFE 30->60fps 보간 (실패하면 minterpolate)
HF_REPO = "Enuehak/video-4k60-masters"   # HF Dataset ID (비우면 업로드 안 함)
GH_REPO = "Enuehak/video-4k60-pipeline"  # GitHub Release로도 받고 싶을 때

WORK = pathlib.Path("{work}"); OUT = WORK / "out"
OUT.mkdir(parents=True, exist_ok=True)
print("WORK:", WORK)'''

    return {
        "cells": [
            md(
                f"""# 🎬 4K60 마스터 — {"Google Colab (T4)" if colab else "Kaggle (T4 x2, 주 30시간)"}

`Enuehak/video-4k60-pipeline`의 GPU판입니다. **입력 영상 또는 LTX-Video 생성 → Real-ESRGAN 4K 업스케일 → RIFE 60fps 보간 → ffmpeg ProRes/10-bit HEVC → HF Dataset·GitHub·Red Hat 전달** 순서로 한 번에 돌립니다.

- 위에서부터 **모두 실행**(Colab: 런타임 → 모두 실행)만 누르면 됩니다.
- 모델을 못 받거나 OOM이 나도 ffmpeg 경로로 자동 대체되어 **3840x2160·60fps 마스터는 항상 나옵니다**.
- {"HF 토큰은 Colab 좌측 🔑(시크릿)에 `HF_TOKEN` 이름으로 넣어 두세요." if colab else "HF 토큰은 Add-ons → Secrets에 `HF_TOKEN` 이름으로 넣어 두세요."}
- CPU만 있는 러닝타임에서는 GitHub Actions 워크플로우(`.github/workflows/video-4k60.yml`)를 쓰는 편이 빠릅니다."""
            ),
            code(setup_setup),
            code(pip_cell),
            code(config_cell),
            code(COMMON_HELPERS),
            code(SOURCE_CELL),
            code(ESRGAN_CELL),
            code(RIFE_CELL),
            code(ENCODE_CELL),
            code(COLAB_DELIVERY if colab else KAGGLE_DELIVERY),
            md(
                """## 메모

| 항목 | 내용 |
|---|---|
| 해상도/프레임 | 항상 `3840x2160`, `60fps` (ffprobe로 검증, 실패 시 assert) |
| 코덱 | `hevc_10bit`(libx265 10-bit) · `prores`(ProRes 422) · `h264_hq` |
| 업스케일 | Real-ESRGAN(있으면) + `lanczos` + `unsharp` |
| 보간 | RIFE(multi=2) → 실패 시 `minterpolate` |
| 전달 | HF Dataset 공개 URL · GitHub Release 자산 · Red Hat OpenShift 라우트(선택) |

- ProRes 422 4K60은 초당 약 100MB입니다. 길게 뽑을 땐 `CODEC = "hevc_10bit"`.
- T4 16GB에서 LTX-Video는 512x768·5초 이하가 안전합니다. 더 긴 영상은 입력 영상 경로를 쓰세요.
- Kaggle은 세션당 12시간·주 30시간 GPU 한도가 있습니다(계정 등급에 따라 다름)."""
            ),
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            **({"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"}} if colab else
               {"kaggle": {"accelerator": "nvidiaTeslaT4", "dataSources": [], "isGpuEnabled": True,
                           "isInternetEnabled": True, "language": "python", "sourceType": "notebook"}}),
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main():
    root = pathlib.Path(__file__).resolve().parents[1]
    outdir = root / "notebooks"
    outdir.mkdir(exist_ok=True)
    for platform, name in (("colab", "colab_4k60_gpu.ipynb"), ("kaggle", "kaggle_4k60_gpu.ipynb")):
        nb = build(platform)
        (outdir / name).write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print("wrote", outdir / name)


if __name__ == "__main__":
    main()
