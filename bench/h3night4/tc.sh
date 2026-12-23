for v in venv10 venv102; do P=/root/$v/lib/python3.12/site-packages; ls $P | grep -i rocm; find $P -name "clang*" -type f -perm -1 | head -3; find $P -name "libhiprtc*" -o -name "libamd_comgr.so*" -o -name "hip_runtime.h"| head; done
sed -n '/def _round_to_int8/,/^def /p' /root/wangp/shared/sol_attn/saganaki/quant.py | head -30
grep -n "def prepare_kv" -A45 /root/wangp/shared/sol_attn/interface.py | head -80
grep -n "def prepare_kv" -A60 /root/wangp/shared/sol_attn/saganaki/fwd.py | head -90
