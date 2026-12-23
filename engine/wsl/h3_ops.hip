// Small element-wise kernels of MiniMax H3's video decoder (h3_decoder.py), FP16 in and out, FP32 inside, one rounding. One work-group = one wave.
#define G extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(32, 32)))
#define S __attribute__((shared))
#define UNROLL _Pragma("clang loop unroll(full)")
typedef _Float16 h; typedef long long i64;
S float part[32];
// sum over the 32 lanes of the wave
__attribute__((device)) static inline __attribute__((always_inline)) float sum(float x, int lane) {
  part[lane] = x; __builtin_amdgcn_fence(__ATOMIC_SEQ_CST, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_SEQ_CST, "workgroup");
  float s = 0.f; UNROLL for (int i = 0; i < 32; i++) s += part[i];
  __builtin_amdgcn_fence(__ATOMIC_SEQ_CST, "workgroup"); __builtin_amdgcn_s_barrier(); return s;
}
// out = x * rsqrt(mean(x^2) + eps) * weight, rows of 2048
G void rms_norm(const h* __restrict__ x, const h* __restrict__ w, h* __restrict__ o, float eps) {
  const int l = __builtin_amdgcn_workitem_id_x(); const i64 row = __builtin_amdgcn_workgroup_id_x();
  float v[64], s = 0.f;
  UNROLL for (int i = 0; i < 64; i++) { v[i] = (float)x[row * 2048 + l * 64 + i]; s += v[i] * v[i]; }
  const float f = 1.f / __builtin_sqrtf(sum(s, l) / 2048.f + eps);
  UNROLL for (int i = 0; i < 64; i++) o[row * 2048 + l * 64 + i] = (h)(v[i] * f * (float)w[l * 64 + i]);
}
// q / k of the fused projection [B, N, 3, 32 heads, 64] -> per-head RMSNorm, split-half RoPE of the first 48 dims -> [B, 32, N, 64]; one group per token and q / k
G void norm_rope(const h* __restrict__ qkv, h* __restrict__ q, h* __restrict__ k, const float* __restrict__ cs, const float* __restrict__ sn, int N, float eps) {
  const int l = __builtin_amdgcn_workitem_id_x(), is_k = __builtin_amdgcn_workgroup_id_y(); const i64 t = __builtin_amdgcn_workgroup_id_x(), b = t / N, n = t % N;
  const int d0 = l < 24 ? l : 48 + 2 * (l - 24), d1 = l < 24 ? l + 24 : d0 + 1;   // a lane holds a rotated pair, the last 8 lanes the 16 dims without rotation
  const float c = l < 24 ? cs[n * 48 + l] : 1.f, s = l < 24 ? sn[n * 48 + l] : 0.f;
  h* o = is_k ? k : q;
  for (int j = 0; j < 32; j++) {
    const h* x = qkv + ((t * 3 + is_k) * 32 + j) * 64; const float a = (float)x[d0], e = (float)x[d1];
    const float f = 1.f / __builtin_sqrtf(sum(a * a + e * e, l) / 64.f + eps), u = a * f, v = e * f;
    h* y = o + ((b * 32 + j) * N + n) * 64; y[d0] = (h)(u * c - v * s); y[d1] = (h)(v * c + u * s);
  }
}
// silu(x[:8192]) * x[8192:]
G void swiglu(const h* __restrict__ x, h* __restrict__ o) {
  const int l = __builtin_amdgcn_workitem_id_x(); const i64 row = __builtin_amdgcn_workgroup_id_x();
  for (int i = l * 4; i < 8192; i += 128) UNROLL for (int j = 0; j < 4; j++) {
    const float g = (float)x[row * 16384 + i + j], v = (float)x[row * 16384 + 8192 + i + j];
    o[row * 8192 + i + j] = (h)(g / (1.f + __builtin_exp2f(-1.4426950408889634f * g)) * v);
  }
}
