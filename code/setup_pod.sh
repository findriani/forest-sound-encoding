#!/usr/bin/env bash
# One-off setup of the network volume, run on the Stage 1 CPU pod. Safe to rerun: finished steps are skipped.
# Everything goes to the volume, so the GPU pod later starts with software and weights ready.
# Written 1 Nov 2026 before pod access: versions and URLs are confirmed on the pod in Stage 1.
set -euo pipefail
R="${SH_ROOT:-/workspace/suarahutan}"
mkdir -p "$R"/{raw,cache/torch,cache/hf,cache/ffmpeg,env,logs}
command -v tmux >/dev/null || (apt-get update -qq && apt-get install -y -qq tmux)

# Python 3.11 and a virtual environment on the volume. scikit-learn 1.8.0 (as on the laptop, which builds the
# folds) needs Python >= 3.11; 1.7.2 assigns very different, unbalanced folds. laion_clap 1.1.7 needs numpy < 2.
export UV_INSTALL_DIR="$R/env/bin" UV_PYTHON_INSTALL_DIR="$R/env/python" UV_CACHE_DIR="$R/cache/uv"
[ -x "$R/env/bin/uv" ] || curl -LsSf https://astral.sh/uv/install.sh | sh
UV="$R/env/bin/uv"
PY="$R/env/venv/bin/python"
[ -x "$PY" ] || "$UV" venv --python 3.11 "$R/env/venv"
"$UV" pip install --python "$PY" torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
# transformers 4.30.2: later versions fail to load the 630k checkpoints (unexpected position_ids key).
# laion_clap 1.1.7: the float input path (use_tensor=True) is missing in 1.1.5, which uv picks unpinned.
"$UV" pip install --python "$PY" "laion_clap==1.1.7" "transformers==4.30.2" "scikit-learn==1.8.0" soxr scipy pandas matplotlib

# Static ffmpeg 8.1 (GPL build: includes libmp3lame and libopus); its SHA-256 is recorded
if [ ! -x "$R/cache/ffmpeg/ffmpeg" ]; then
  url="https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-n8.1-latest-linux64-gpl-8.1.tar.xz"
  curl -L "$url" -o "$R/cache/ffmpeg/ffmpeg.tar.xz"
  tar --no-same-owner -xJf "$R/cache/ffmpeg/ffmpeg.tar.xz" -C "$R/cache/ffmpeg" --strip-components=2 --wildcards "*/bin/ffmpeg" "*/bin/ffprobe"
  sha256sum "$R/cache/ffmpeg/ffmpeg.tar.xz" "$R/cache/ffmpeg/ffmpeg" > "$R/cache/ffmpeg/SHA256SUMS"
  echo "$url" >> "$R/cache/ffmpeg/SHA256SUMS"
fi

# ESC-50 from GitHub (the zip itself may differ from the laptop's; every WAV is checked by `verify`)
[ -f "$R/raw/ESC-50-master.zip" ] || \
  curl -L https://github.com/karolpiczak/ESC-50/archive/refs/heads/master.zip -o "$R/raw/ESC-50-master.zip"
# FSC22 is uploaded from the laptop with upload_fsc22.sh (no token needed)

# Model weights: CLAP checkpoint, the text-encoder files laion_clap loads at start, ImageNet ResNet-18
[ -f "$R/cache/630k-audioset-best.pt" ] || \
  curl -L https://huggingface.co/lukewys/laion_clap/resolve/main/630k-audioset-best.pt -o "$R/cache/630k-audioset-best.pt"
export TORCH_HOME="$R/cache/torch" HF_HOME="$R/cache/hf" SH_ROOT="$R"
"$PY" - <<'EOF'
import os
import torch
from torchvision.models import ResNet18_Weights, resnet18
resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
import laion_clap
m = laion_clap.CLAP_Module(enable_fusion=False, amodel="HTSAT-tiny", device="cpu")
m.load_ckpt(os.environ["SH_ROOT"] + "/cache/630k-audioset-best.pt")
# The pipeline's input path: float tensors, use_tensor=True (no int16 rounding or clipping)
with torch.no_grad():
    e = m.get_audio_embedding_from_data(x=torch.zeros(2, 240000), use_tensor=True)
    t = m.get_text_embedding(["This is a sound of rain.", "This is a sound of wind."], use_tensor=False)
print("CLAP loads; audio embedding", tuple(e.shape), "text embedding", t.shape)
EOF
sha256sum "$R/cache/630k-audioset-best.pt" > "$R/cache/630k-audioset-best.sha256"
"$UV" pip freeze --python "$PY" > "$R/env/pip_freeze.txt"
echo "setup done"
