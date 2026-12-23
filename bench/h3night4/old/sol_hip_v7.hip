// Sol attention for MiniMax H3 on RDNA3 (gfx11, wave32): sol_kernel.py's Triton kernel by hand, on the WMMA units.
// One work-group = one 64-row query block of one head, 4 waves of 16 query rows. K (INT8), centroids: rows as they lie, V and the
// value centroids packed per 16 x 16 tile ([.., 16 rows][dims][16]) so that every WMMA operand is one 32 byte load per lane.
// WMMA (measured, micro.py): lane r (and r + 16) holds row r of A / row r of B-transposed; the result's column is lane & 15, its rows 0, 2, .. 14 lie in
// lanes 0-15 and 1, 3, .. 15 in lanes 16-31. Of operand A the hardware only reads the even rows from lanes 0-15 and the odd ones from 16-31
// (measured, dup.py): the other 16 lanes need no data, so A tiles are loaded with half the lanes masked off (`feeds`) - half the traffic. So the query side is always operand B: a lane then owns one query row and every second K row / dim.
#define COL(n, j) ((n) * 16 + 2 * (j) + hi)
#define G __attribute__((global))
#define S __attribute__((shared))
#define D __attribute__((device)) static inline __attribute__((always_inline))
typedef float v8f __attribute__((ext_vector_type(8)));
typedef int v8i __attribute__((ext_vector_type(8)));
typedef int v4i __attribute__((ext_vector_type(4)));
typedef float v4f __attribute__((ext_vector_type(4)));
typedef unsigned u4 __attribute__((ext_vector_type(4)));
typedef __attribute__((__vector_size__(16 * sizeof(short)))) short bf16x16;   // the builtin's operand type (bits of bf16)
typedef __attribute__((__vector_size__(8 * sizeof(int)))) int i32x8;
typedef unsigned short u16; typedef unsigned u32; typedef long long i64; typedef unsigned long long u64;
#define NEG_INF (-__builtin_inff())
D u32 f2u(float x) { u32 u; __builtin_memcpy(&u, &x, 4); return u; }
D float u2f(u32 u) { float x; __builtin_memcpy(&x, &u, 4); return x; }
D float bf(u16 u) { return u2f((u32)u << 16); }
D u32 to_bf(float x) { u32 u = f2u(x); return (u + 0x7fffu + ((u >> 16) & 1u)) >> 16; }  // nearest even
D float exp2f_(float x) { return __builtin_exp2f(x); }
D u32 swap(u32 x) { return __builtin_amdgcn_permlanex16(x, x, 0x76543210u, 0xfedcba98u, false, false); }  // lane i <-> i + 16
D float swapf(float x) { return u2f(swap(f2u(x))); }
D void barrier() { __builtin_amdgcn_fence(__ATOMIC_SEQ_CST, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_SEQ_CST, "workgroup"); }
D float maxf(float a, float b) { return __builtin_fmaxf(a, b); }

// own: the lane's 8 bf16 values (two per word), the partner lane has the odd / even ones between them -> all 16 in order
D bf16x16 join(const u32* own, int hi) {
  i32x8 t;
  for (int j = 0; j < 4; j++) { const u32 o = swap(own[j]), e = hi ? o : own[j], d = hi ? own[j] : o; t[2 * j] = (e & 0xffffu) | d << 16; t[2 * j + 1] = e >> 16 | (d & 0xffff0000u); }
  return (bf16x16)t;
}
#define ROWS 64
#define GROUP 32
#define KT 8              // 128 dims / 16
S float lds_s[ROWS][GROUP];   // the approximate scores of the group, [row][tile][odd col][j]
S float lds_c[2][4][32];      // column sums of the four waves; two buffers in turn, so one barrier per group is enough
#define NOUNROLL _Pragma("clang loop unroll(disable)")
#ifndef ALOOP
#define ALOOP UNROLL
#endif
#ifndef BLOOP
#define BLOOP UNROLL
#endif
#ifndef KB
#define KB 1   // K tiles (x 4) and V tiles per masked load batch
#endif
#ifndef VB
#define VB 2
#endif
#define UNROLL _Pragma("clang loop unroll(full)")

extern "C" G __attribute__((amdgpu_flat_work_group_size(128, 128)))
void sol_hip(const u16* __restrict__ q_ptr, u16* __restrict__ o_ptr, const signed char* __restrict__ k8, const float* __restrict__ ks_ptr, const u16* __restrict__ vt,
             const u16* __restrict__ kc, const u16* __restrict__ vct, const float* __restrict__ thr_ptr,
             float scale_log2, float tau, int T, int NT, int NTP, int H, int q_first, int sink_start, int sink_end, i64 sq_t, i64 sq_h) {
  const int id = __builtin_amdgcn_workitem_id_x(), lane = id & 31, wave = id >> 5, r = lane & 15, hi = lane >> 4;
  const int qb = __builtin_amdgcn_workgroup_id_x() + q_first, h = __builtin_amdgcn_workgroup_id_y();
  const bool feeds = (r & 1) == hi;
  const int row = wave * 16 + r;                       // query row in the block
  const i64 q_row = (i64)(qb - q_first) * ROWS + row;  // in q / o
  const bool q_ok = qb * ROWS + row < T;
  const u16* q_line = q_ptr + q_row * sq_t + (i64)h * sq_h;

  // INT8 query of this wave's 16 rows
  v4i qi[KT]; float amax = 0.f;
  v4i qlo[KT], qhi[KT];
  for (int d = 0; d < KT; d++) { qlo[d] = 0; qhi[d] = 0; if (q_ok) { qlo[d] = *(const v4i*)(q_line + d * 16); qhi[d] = *(const v4i*)(q_line + d * 16 + 8); } }
  for (int d = 0; d < KT; d++) for (int j = 0; j < 4; j++) {
    u32 a = qlo[d][j], b = qhi[d][j];
    amax = maxf(amax, maxf(maxf(__builtin_fabsf(bf(a)), __builtin_fabsf(bf(a >> 16))), maxf(__builtin_fabsf(bf(b)), __builtin_fabsf(bf(b >> 16)))));
  }
  const float qs = maxf(amax / 127.0f, 1e-8f);
  #define I8(x) ((u32)(int)((x) >= 0.f ? (x) + 0.5f : (x) - 0.5f) & 255u)
  for (int d = 0; d < KT; d++) for (int j = 0; j < 4; j++) {
    const v4i w = j < 2 ? qlo[d] : qhi[d]; u32 a = w[(j & 1) * 2], b = w[(j & 1) * 2 + 1];
    qi[d][j] = I8(bf(a) / qs) | I8(bf(a >> 16) / qs) << 8 | I8(bf(b) / qs) << 16 | I8(bf(b >> 16) / qs) << 24;
  }
  const float thr = thr_ptr[(qb - q_first) * H + h];   // on the column SUM of the scores (times q_len already)

  v8f O[KT]; for (int d = 0; d < KT; d++) O[d] = 0.f;
  float row_sum = 0.f, row_max = NEG_INF;
  const int tail = T - (NT - 1) * ROWS;

  for (int g0 = 0; g0 < NT; g0 += GROUP) {
    v8f s[2]; float colsum = 0.f;
    v8f cc[2], tt[2]; UNROLL for (int n = 0; n < 2; n++) { cc[n] = 0.f; tt[n] = 0.f; }   // cc: a lane = a query row; tt: the same product transposed, a lane = a K column
    const bf16x16* kl = (const bf16x16*)(kc + ((i64)h * NTP + g0 + r) * 128);
    ALOOP for (int d = 0; d < KT; d++) {
      bf16x16 a = {}; if (q_ok) a = *(const bf16x16*)(q_line + d * 16);
      const bf16x16 k0 = kl[d], k1 = kl[128 + d];
      cc[0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(k0, a, cc[0]); cc[1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(k1, a, cc[1]);
      tt[0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, k0, tt[0]); tt[1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, k1, tt[1]);
    }
    UNROLL for (int n = 0; n < 2; n++) {
      const v8f c = cc[n], t = tt[n];
      s[n] = c * scale_log2;
      *(v4f*)&lds_s[row][n * 16 + hi * 8] = s[n].lo; *(v4f*)&lds_s[row][n * 16 + hi * 8 + 4] = s[n].hi;
      float m = 0.f; for (int j = 0; j < 8; j++) m += t[j] * scale_log2;
      m += swapf(m); if (n == hi) colsum = m;
    }
    float (*cb)[32] = lds_c[g0 / GROUP & 1];
    cb[wave][lane] = colsum;
    barrier();
    const int b_ = g0 + lane, dist = qb - b_;
    const float cs = cb[0][lane] + cb[1][lane] + cb[2][lane] + cb[3][lane];
    const bool ex = (cs > thr || (dist <= 1 && dist >= -1) || (b_ >= sink_start && b_ < sink_end)) && b_ < NT;
    u32 exact = __builtin_amdgcn_ballot_w32(ex);
    const u32 approx = __builtin_amdgcn_ballot_w32(b_ < NT) & ~exact;

#ifdef NOAPPROX
    if (0) {
#else
    if (approx) {
#endif
      float m = NEG_INF;
      for (int n = 0; n < 2; n++) for (int j = 0; j < 8; j++) { if (!(approx >> (COL(n, j)) & 1)) s[n][j] = NEG_INF; m = maxf(m, s[n][j]); }
      m = maxf(m, swapf(m));
      const float nm = maxf(row_max, m), alpha = exp2f_(row_max == nm ? 0.f : row_max - nm);
      float sum = 0.f; bf16x16 P[2];
      for (int n = 0; n < 2; n++) {
        u32 own[4];
        for (int j = 0; j < 8; j++) {
          const float p = exp2f_(s[n][j] - nm); const int b = g0 + COL(n, j);
          sum += p * (float)(b == NT - 1 ? tail : ROWS);
          if (j & 1) own[j >> 1] |= to_bf(p) << 16; else own[j >> 1] = to_bf(p);
        }
        P[n] = join(own, hi);
      }
      UNROLL for (int d = 0; d < KT; d++) O[d] *= alpha;
      const bf16x16* wl = (const bf16x16*)(vct + (((i64)h * NTP + g0) * 128 + r * 16));
      BLOOP for (int i = 0; i < 2 * KT; i += 4) {
        bf16x16 t[4]; if (feeds) { UNROLL for (int d = 0; d < 4; d++) t[d] = wl[i / KT * 128 + (i % KT + d) * 16]; }
        UNROLL for (int d = 0; d < 4; d++) O[i % KT + d] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(t[d], P[i / KT], O[i % KT + d]);
      }
      row_sum = row_sum * alpha + (sum + swapf(sum)); row_max = nm;
    }

#ifdef NOEXACT
    exact = 0;
#endif
    while (exact) {
      const int o = __builtin_ctz(exact); exact &= exact - 1;
      const int b = g0 + o; const i64 k_row = ((i64)h * NTP + b) * ROWS;
      const float ac = lds_s[row][(o & 16) + (o & 1) * 8 + ((o & 15) >> 1)];
      v8f f[4]; float m = NEG_INF;
      {
        const v4i* kl = (const v4i*)(k8 + (k_row + r) * 128);
        i32x8 c[4] = {};
        // the next batch is fetched while this one is computed
        v4i t[KB][4], u[KB][4];
        #define KLOAD(x, d0) if (feeds) { UNROLL for (int d = 0; d < KB; d++) UNROLL for (int n = 0; n < 4; n++) x[d][n] = kl[n * 128 + (d0) + d]; }
        #define KMUL(x, d0) UNROLL for (int d = 0; d < KB; d++) UNROLL for (int n = 0; n < 4; n++) c[n] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, x[d][n], true, qi[(d0) + d], c[n], false);
        KLOAD(t, 0)
        UNROLL for (int d0 = 0; d0 < KT; d0 += 2 * KB) {
          KLOAD(u, d0 + KB) KMUL(t, d0)
          if (d0 + 2 * KB < KT) { KLOAD(t, d0 + 2 * KB) } KMUL(u, d0 + KB)
        }
        UNROLL for (int n = 0; n < 4; n++) { const v8f ks = *(const v8f*)(ks_ptr + k_row + n * 16 + hi * 8); f[n] = __builtin_convertvector((v8i)c[n], v8f) * (qs * ks) * scale_log2 + ac; }
      }
      if (b == NT - 1) for (int n = 0; n < 4; n++) for (int j = 0; j < 8; j++) if (COL(n, j) >= tail) f[n][j] = NEG_INF;
      for (int n = 0; n < 4; n++) for (int j = 0; j < 8; j++) m = maxf(m, f[n][j]);
      m = maxf(m, swapf(m));
      const float nm = maxf(row_max, m), alpha = exp2f_(row_max - nm);
      float sum = 0.f; bf16x16 P[4];
      for (int n = 0; n < 4; n++) {
        u32 own[4];
        for (int j = 0; j < 8; j++) { const float p = exp2f_(f[n][j] - nm); sum += p; if (j & 1) own[j >> 1] |= to_bf(p) << 16; else own[j >> 1] = to_bf(p); }
        P[n] = join(own, hi);
      }
      UNROLL for (int d = 0; d < KT; d++) O[d] *= alpha;
      const bf16x16* vl = (const bf16x16*)(vt + (k_row * 128 + r * 16));   // [tile n][dims 128][16 rows]
      bf16x16 t[VB], u[VB];
      #define VLOAD(x, i) if (feeds) { UNROLL for (int d = 0; d < VB; d++) x[d] = vl[(i) / KT * 128 + ((i) % KT + d) * 16]; }
      #define VMUL(x, i) UNROLL for (int d = 0; d < VB; d++) O[(i) % KT + d] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(x[d], P[(i) / KT], O[(i) % KT + d]);
      VLOAD(t, 0)
      UNROLL for (int i = 0; i < 4 * KT; i += 2 * VB) {
        VLOAD(u, i + VB) VMUL(t, i)
        if (i + 2 * VB < 4 * KT) { VLOAD(t, i + 2 * VB) } VMUL(u, i + VB)
      }
      row_sum = row_sum * alpha + (sum + swapf(sum)); row_max = nm;
    }
  }
  if (q_ok) {
    u16* o_line = o_ptr + (q_row * H + h) * 128;
    for (int d = 0; d < KT; d++) {
      u32 own[4]; for (int j = 0; j < 4; j++) own[j] = to_bf(O[d][2 * j] / row_sum) | to_bf(O[d][2 * j + 1] / row_sum) << 16;
      const i32x8 t = (i32x8)join(own, hi); u4 w; for (int j = 0; j < 4; j++) w[j] = hi ? t[4 + j] : t[j];
      *(u4*)(o_line + d * 16 + hi * 8) = w;
    }
  }
}

// Everything the kernel above reads, from K, V (whole sequence) and Q (its last rows) in one pass. One work-group = one 64-row block of one head,
// one lane = one of the 128 dims. As WanGP's preprocess.py: K centred on its block mean (bf16) and quantized per row, V summed per block.
S u32 lds_amax[ROWS];
extern "C" G __attribute__((amdgpu_flat_work_group_size(128, 128)))
void sol_pack(const u16* __restrict__ q, const u16* __restrict__ k, const u16* __restrict__ v, signed char* __restrict__ k8, float* __restrict__ ks, u16* __restrict__ vt,
              u16* __restrict__ kc, u16* __restrict__ vct, float* __restrict__ qc, i64 sq_t, i64 sq_h, i64 sk_t, i64 sk_h, i64 sv_t, i64 sv_h,
              int T, int NT, int NTP, int H, int q_first) {
  const int d = __builtin_amdgcn_workitem_id_x(), b = __builtin_amdgcn_workgroup_id_x(), h = __builtin_amdgcn_workgroup_id_y();
  const i64 r0 = (i64)b * ROWS; const int n = b >= NT ? 0 : T - r0 < ROWS ? (int)(T - r0) : ROWS;
  const i64 row0 = ((i64)h * NTP + b) * ROWS;
  if (d < ROWS) lds_amax[d] = 0;
  barrier();
  float x[ROWS], sum = 0.f;
  UNROLL for (int i = 0; i < ROWS; i++) { x[i] = i < n ? bf(k[(r0 + i) * sk_t + h * sk_h + d]) : 0.f; sum += x[i]; }
  const u32 mb = to_bf(n ? sum / (float)n : 0.f); const float mean = bf(mb);
  kc[((i64)h * NTP + b) * 128 + d] = mb;
  UNROLL for (int i = 0; i < ROWS; i++) { x[i] = i < n ? x[i] - mean : 0.f; __atomic_fetch_max(&lds_amax[i], f2u(__builtin_fabsf(x[i])), __ATOMIC_RELAXED); }
  barrier();
  UNROLL for (int i = 0; i < ROWS; i++) { const float sc = maxf(u2f(lds_amax[i]) / 127.0f, 1e-8f), y = x[i] / sc; k8[(row0 + i) * 128 + d] = (signed char)(int)(y >= 0.f ? y + 0.5f : y - 0.5f); }
  if (d < ROWS) ks[row0 + (d & ~15) + (d & 1) * 8 + ((d & 15) >> 1)] = maxf(u2f(lds_amax[d]) / 127.0f, 1e-8f);   // per 16 rows: even ones, then odd ones
  float vs = 0.f;
  UNROLL for (int t = 0; t < 4; t++) {
    u32 w[8] = {};
    UNROLL for (int i = 0; i < 16; i++) { const int r = t * 16 + i; const u32 y = r < n ? v[(r0 + r) * sv_t + h * sv_h + d] : 0; vs += bf(y); w[i >> 1] |= y << ((i & 1) * 16); }
    u4* o = (u4*)(vt + ((row0 + t * 16) * 128 + d * 16));
    o[0] = (u4){w[0], w[1], w[2], w[3]}; o[1] = (u4){w[4], w[5], w[6], w[7]};
  }
  vct[((i64)h * NTP + (b & ~15)) * 128 + d * 16 + (b & 15)] = to_bf(vs);
  if (b >= q_first && b < NT) {
    float c = 0.f; const i64 q0 = r0 - (i64)q_first * ROWS;
    UNROLL for (int i = 0; i < ROWS; i++) c += i < n ? bf(q[(q0 + i) * sq_t + h * sq_h + d]) : 0.f;
    qc[((i64)(b - q_first) * H + h) * 128 + d] = c / (float)n;
  }
}
