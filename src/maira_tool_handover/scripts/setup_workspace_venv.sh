#!/usr/bin/env bash
set -euo pipefail

workspace_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
venv_path="${workspace_root}/.venv"

python3 -m venv --system-site-packages "${venv_path}"
"${venv_path}/bin/python" -m pip install --upgrade pip setuptools wheel
"${venv_path}/bin/python" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
"${venv_path}/bin/python" -m pip install "numpy<2" "opencv-python<4.11" ultralytics PyYAML onnx

echo "Workspace venv ready at ${venv_path}"
