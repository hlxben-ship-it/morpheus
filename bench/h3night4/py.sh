#!/bin/bash
# py.sh <venv> <script in h3night4> args...
unset ROCM_HOME ROCM_PATH LD_LIBRARY_PATH
V=$1; S=$2; shift 2; export PATH=/root/$V/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
export FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE HSA_ENABLE_DXG_DETECTION=1 MIOPEN_FIND_MODE=FAST PYTHONUNBUFFERED=1
[ -d /root/$V/dxg ] && export LD_LIBRARY_PATH=/root/$V/dxg
cd /root/wangp; /root/$V/bin/python /mnt/c/dev/morpheus/bench/h3night4/$S "$@" 2>&1 | grep -v "^$"
