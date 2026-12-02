# 🎬 video-4k60-pipeline

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Enuehak/video-4k60-pipeline/blob/main/notebooks/colab_4k60_gpu.ipynb)
[![Kaggle](https://img.shields.io/badge/Kaggle-Open%20Notebook-20BEFF?logo=kaggle&logoColor=white)](https://github.com/Enuehak/video-4k60-pipeline/blob/main/notebooks/kaggle_4k60_gpu.ipynb)
[![4K60 Video Master](https://github.com/Enuehak/video-4k60-pipeline/actions/workflows/video-4k60.yml/badge.svg)](https://github.com/Enuehak/video-4k60-pipeline/actions/workflows/video-4k60.yml)

GitHub Actions(**Public → Actions 시간 무제한 무료**)에서 영상을 **3840×2160 · 60fps · 10-bit** 마스터로
만들어 GitHub Artifact와 Hugging Face Dataset에 저장하는 파이프라인입니다.

- 입력: 영상 URL 또는 텍스트 프롬프트(프롬프트만 주면 오프라인 테스트 클립 생성)
- 처리: `lanczos` 업스케일 → `unsharp` 선명화 → 60fps(고속 `fps` 또는 `minterpolate` 모션보간)
- 출력: `hevc_10bit`(기본, `libx265 -pix_fmt yuv420p10le`), `prores`(ProRes 422 `prores_ks -profile:v 2`), `h264_hq`
- 저장: Actions Artifact 즉시 다운로드 + `HF_TOKEN`이 있으면 HF Dataset 자동 업로드(공개 URL 출력)
- 검증: 출력을 `ffprobe`로 다시 읽어 `3840x2160 / 60fps / 10-bit`가 아니면 실패 처리

## 바로 실행

```bash
# 웹: Actions → "4K60 Video Master" → Run workflow
# CLI:
gh workflow run video-4k60.yml -R Enuehak/video-4k60-pipeline \
  -f codec=hevc_10bit -f interp=fast -f duration=4
gh run list -R Enuehak/video-4k60-pipeline --limit 3
gh run download <run-id> -R Enuehak/video-4k60-pipeline
```

API로도 동일하게 트리거할 수 있습니다(토큰은 저장소 외부에 보관):

```bash
curl -X POST -H "Authorization: Bearer $GH_TOKEN" \
  -H "Accept: application/vnd.github+json" \
  https://api.github.com/repos/Enuehak/video-4k60-pipeline/actions/workflows/video-4k60.yml/dispatches \
  -d '{"ref":"main","inputs":{"codec":"hevc_10bit","interp":"fast","duration":"4"}}'
```

### 입력 파라미터

| 이름 | 필수 | 설명 |
|---|---|---|
| `source_url` | ✗ | 원본 영상 URL. 비우면 테스트 클립(testsrc2 + 톤) 생성 |
| `prompt` | ✗ | 텍스트 프롬프트. 샘플 클립 라벨/메타데이터로 기록 |
| `codec` | ✓ | `hevc_10bit`(기본) · `prores` · `h264_hq` |
| `interp` | ✓ | `fast`(프레임 복제, CPU 안전) · `motion`(minterpolate, 짧은 클립 권장) |
| `duration` | ✗ | 마스터 길이(초), 기본 4 |
| `hf_repo_id` | ✗ | 예: `Enuehak/video-4k60-masters` (Dataset) |

## HF_TOKEN 시크릿 등록 (1줄)

```bash
gh secret set HF_TOKEN -R Enuehak/video-4k60-pipeline --body "hf_xxxxxxxx"
```

등록하면 `hf_repo_id`를 준 실행에서 `https://huggingface.co/datasets/<id>/resolve/main/...` 공개 URL이
Step Summary와 로그에 출력됩니다. 미등록이면 Artifact만 올라가고 안내만 출력합니다.
토큰·키는 코드에 절대 넣지 마세요(이 저장소는 Public입니다).

## 외부 도구 연동

### Colab

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Enuehak/video-4k60-pipeline/blob/main/notebooks/colab_4k60_gpu.ipynb)

위 배지를 누르면 T4 러닝타임으로 **`notebooks/colab_4k60_gpu.ipynb`**가 바로 열립니다(모두 실행).
입력 영상 또는 LTX-Video 텍스트→영상 → Real-ESRGAN 4K → RIFE 60fps → ffmpeg ProRes/10-bit HEVC → HF 업로드까지 한 번에 돕니다.

```python
!pip -q install huggingface_hub
from huggingface_hub import hf_hub_download
p = hf_hub_download("Enuehak/video-4k60-masters", "<stamp>/master_3840x2160_60fps_hevc_10bit.mp4",
                    repo_type="dataset")   # HF_TOKEN 등록 시
import shutil; shutil.copy(p, "/content/master_4k60.mp4")
```

노트북 안에서 고르는 값: `MODE`(video/t2v/test) · `SRC_URL` · `PROMPT` · `CODEC` · `USE_REALESRGAN` · `USE_RIFE` · `HF_REPO`.

### Kaggle

[![Kaggle](https://img.shields.io/badge/Kaggle-Open%20Notebook-20BEFF?logo=kaggle&logoColor=white)](https://github.com/Enuehak/video-4k60-pipeline/blob/main/notebooks/kaggle_4k60_gpu.ipynb)

**`notebooks/kaggle_4k60_gpu.ipynb`**를 내려받아 [kaggle.com/code](https://www.kaggle.com/code) → *File → Import Notebook* 으로 올리면
T4 ×2(주 30시간 한도)에서 같은 파이프라인이 실행됩니다. 토큰은 *Add-ons → Secrets* 에 `HF_TOKEN` 으로 넣으세요.

```python
import subprocess
subprocess.run("gh run download <run-id> -R Enuehak/video-4k60-pipeline -n 4k60-master-hevc_10bit-<run_id>", shell=True)
# 또는 Kaggle Secrets에 HF_TOKEN을 넣고 hf_hub_download 사용
```

### Modal

```python
import modal
app = modal.App("master-4k60")
img = modal.Image.debian_slim().apt_install("ffmpeg").pip_install("huggingface_hub")

@app.function(image=img, timeout=3600)
def master(src_url: str):
    import subprocess, pathlib
    out = pathlib.Path("/tmp/m.mp4")
    subprocess.run(["ffmpeg","-y","-i",src_url,"-vf",
        "fps=60,scale=3840:2160:flags=lanczos,unsharp=5:5:0.8:3:3:0.4,setsar=1",
        "-r","60","-c:v","libx265","-preset","ultrafast","-crf","20",
        "-pix_fmt","yuv420p10le","-tag:v","hvc1",str(out)], check=True)
    return out.read_bytes()
```

(같은 ffmpeg 필터 체인을 `scripts/master_4k60.py`에서 그대로 재사용합니다.)

### Krea / 외부 생성 툴

Krea·Runway 등에서 받은 원본 클립을 이 파이프라인의 `source_url`로 넘기면 4K60 10-bit 마스터로
정리됩니다. 생성 결과가 720p/1080p라도 lanczos 업스케일 + unsharp로 마스터 규격을 맞춥니다.
(진짜 4K 디테일이 필요하면 4K 원본을 넣는 쪽이 좋습니다 — 업스케일은 해상도 규격을 맞추는 처리입니다.)

## 로컬 실행

```bash
sudo apt-get install -y ffmpeg
python3 -m pip install huggingface_hub yt-dlp
python3 scripts/master_4k60.py --codec hevc_10bit --interp fast --duration 4 \
  --source-url "https://example.com/clip.mp4" --hf-repo-id Enuehak/video-4k60-masters
# 결과: output/master_3840x2160_60fps_hevc_10bit.mp4 + output/master_report.json
```

## 비용/시간 메모

- Public 저장소라 Actions **실행 시간은 무료·무제한**, Artifact 보관은 14일(용량만 차지).
- ProRes 422 4K60은 초당 약 100MB 수준이라 4초 클립도 수백 MB입니다. 길게 뽑을 땐 `hevc_10bit`를 쓰세요.
- `interp=motion`(minterpolate)은 CPU에서 매우 느립니다. 4초 이하에서만 쓰세요.

## 구성

```
.github/workflows/video-4k60.yml   # workflow_dispatch 트리거, artifact 업로드
scripts/master_4k60.py             # 다운로드 → 4K60 마스터링 → ffprobe 검증 → HF 업로드
notebooks/colab_4k60_gpu.ipynb     # Colab T4: LTX-Video / 입력영상 → Real-ESRGAN 4K → RIFE 60fps → 인코딩 → 전달
notebooks/kaggle_4k60_gpu.ipynb    # Kaggle T4 x2: 같은 파이프라인 (주 30시간 한도)
nb/build_notebooks.py              # 두 노트북을 만드는 빌더(공통 코드 한 곳에서 관리)
```

## 테스트 실행 결과 (2026-12-02, 실제 Actions 실행)

| 실행 | 입력 | 산출물 (ffprobe 검증) | Run |
|---|---|---|---|
| `hevc_10bit` / `fast` / 4s | 테스트 클립 1080p30 | 3840x2160 · 60fps · 240프레임 · Main 10 · 7.8MiB | [46829445920](https://github.com/Enuehak/video-4k60-pipeline/actions/runs/46829445920) |
| `hevc_10bit` / `motion` / 2s | 테스트 클립 1080p30 | 3840x2160 · 60fps · 120프레임 · Main 10 · 3.8MiB | [46829149919](https://github.com/Enuehak/video-4k60-pipeline/actions/runs/46829149919) |
| `prores` / `fast` / 2s | 테스트 클립 1080p30 | 3840x2160 · 60fps · 120프레임 · ProRes 422 10-bit · 122MiB | [46827807158](https://github.com/Enuehak/video-4k60-pipeline/actions/runs/46827807158) |
| `h264_hq` / `fast` / 3s | 테스트 클립 1080p30 | 3840x2160 · 60fps · 180프레임 · High · 9.9MiB | [46828379890](https://github.com/Enuehak/video-4k60-pipeline/actions/runs/46828379890) |
| `hevc_10bit` / `fast` / 3s | `source_url` = Sintel trailer (854x480, 24fps) | 3840x2160 · 60fps · 180프레임 · Main 10 | [46829687401](https://github.com/Enuehak/video-4k60-pipeline/actions/runs/46829687401) |

프레임 수가 모자란 실행은 일부러 실패로 처리됩니다(검증 게이트): [46828826107](https://github.com/Enuehak/video-4k60-pipeline/actions/runs/46828826107) → `Frames check: SHORT`, job exit 1. 이후 `tpad` + 정확한 프레임 수로 수정했습니다.
