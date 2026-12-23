# asm.sh a.hip b.hip: checksum of the generated gfx1100 code
C=$(ls /root/venv10/lib/python3.12/site-packages/_rocm_sdk_core/lib/llvm/bin/clang* | grep -E "/clang(\+\+|-[0-9]+)?$" | head -1); echo "$C"
for f in "$@"; do "$C" -x hip --cuda-device-only -nogpuinc -nogpulib --offload-arch=gfx1100 -O3 -fgpu-flush-denormals-to-zero -ffp-contract=fast -mno-cumode -Wno-ignored-attributes "$f" -S --no-gpu-bundle-output -o - | grep -v "^\s*[;.]" | grep -v hip_cuid > /tmp/a.s; wc -l < /tmp/a.s; md5sum < /tmp/a.s; done
