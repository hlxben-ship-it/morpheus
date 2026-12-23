#!/bin/bash
# Side venv: ROCm 10.2 + torch 2.15, copied from venv10. venv10 (production) stays untouched.
cd /root; [ -d venv102 ] || cp -a venv10 venv102
sed -i 's|/root/venv10\b|/root/venv102|g' venv102/bin/activate venv102/bin/pip* 2>/dev/null
PY=/root/venv102/bin/python
$PY -m pip install --no-cache-dir --index-url https://stable.repo.amd.com/rocm/whl-next/ --extra-index-url https://pypi.org/simple "torch[device-gfx1100]==2.13.0+rocm10.2.0" "torchvision[device-gfx1100]" "torchaudio" 2>&1 | tail -15
$PY -m pip list 2>/dev/null | grep -iE "^torch|triton|rocm|amd|numpy"
