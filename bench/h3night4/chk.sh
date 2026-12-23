pkill -f "^find /" ; find / -xdev -name "librocdxg*" 2>/dev/null | xargs ls -la
dpkg -l | grep -i rocdxg; pgrep -af "gemm.py|run.py" | cut -c1-110
curl -s -m 20 "https://api.github.com/repos/ROCm/librocdxg/releases" | grep -E '"tag_name"|browser_download|published' | head -12
find /root/venv102 /root/venv10 -name "libhsa-runtime64.so*" | xargs ls -la
grep -c hsaKmtSetPersistingCacheSize /root/venv102/lib/python3.12/site-packages/_rocm_sdk_core/lib/librocdxg.so* 2>/dev/null
