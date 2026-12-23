L=/root/venv10/lib/python3.12/site-packages/_rocm_sdk_core; C=$L/lib/llvm/bin/clang-23
mkdir -p /tmp/p; cd /tmp/p
cat > a.hip <<'X'
typedef float v8f __attribute__((ext_vector_type(8))); typedef int v8i __attribute__((ext_vector_type(8))); typedef int v4i __attribute__((ext_vector_type(4)));
extern "C" __attribute__((device)) void f(){ __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(1); __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(1); __builtin_amdgcn_permlanex16(1); __builtin_amdgcn_ballot_w32(1,2); 
 __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(1,2,3); __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(1,2,3,4,5,6); }
X
$C --version | head -1
$C -x hip --cuda-device-only -nogpuinc -nogpulib --offload-arch=gfx1100 -O3 -c a.hip -o a.o 2>&1 | grep -E "error|note" | head -20
strings $C | grep -E "wmma_(f32|i32)_16x16x16_(bf16|iu8)_w32" | head
