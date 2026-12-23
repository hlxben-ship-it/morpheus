"""Speed night 4: the Sol kernel with NH query blocks (NH x 64 rows) per program. Neighbouring query blocks route mostly the same K/V blocks,
and the kernel is bound by K/V loads: NH blocks share one load. Routing stays per 64-row block, so the output should not change."""
import torch, triton, triton.language as tl
from shared.sol_attn.saganaki import fwd as _fwd
from shared.sol_attn.saganaki.quant import _round_to_int8
BLOCK, GROUP = _fwd.BLOCK, _fwd.GROUP
_NS = ['T', 'NT', 'sink_start', 'sink_end', 'sink2_start', 'sink2_end']


@triton.jit(do_not_specialize=_NS, do_not_specialize_on_alignment=_NS)
def _forward_nh(q_ptr, v_ptr, kc_ptr, vc_ptr, ki_ptr, k_scale, kc_mean_ptr, kc_var_ptr, o_ptr, scale, tau, sink_start, sink_end, sink2_start, sink2_end, T, sq_b, sq_t, sq_h, sv_b, sv_t, sv_h,
                H: tl.constexpr, D: tl.constexpr, NT, NH: tl.constexpr, BS: tl.constexpr, G: tl.constexpr):
    R: tl.constexpr = NH * BS
    qp, batch_head = tl.program_id(1), tl.program_id(2)
    batch, head = batch_head // H, batch_head % H
    group_offsets = tl.max_contiguous(tl.arange(0, G), G)
    token_offsets = tl.max_contiguous(tl.arange(0, BS), BS)
    halves = tl.arange(0, NH)
    d_offsets = tl.arange(0, D)
    q_start = qp * R
    q_rows = q_start + tl.arange(0, R)
    q_valid = q_rows < T
    q = tl.load(q_ptr + batch * sq_b + q_rows[:, None].to(tl.int64) * sq_t + head * sq_h + d_offsets[None, :], mask=q_valid[:, None], other=0.0)
    q_fp32 = q.to(tl.float32)
    qs = tl.maximum(tl.max(tl.abs(q_fp32), axis=1) / 127.0, 1e-8)
    qi = _round_to_int8(q_fp32 / qs[:, None])
    q_len = tl.maximum(tl.minimum(BS, T - q_start - halves * BS), 1).to(tl.float32)
    qblocks = qp * NH + halves
    output = tl.zeros([R, D], dtype=tl.float32)
    row_sum = tl.zeros((R,), dtype=tl.float32)
    row_max = tl.full((R,), -float("inf"), tl.float32)
    scale_log2 = scale * 1.4426950408889634
    tail_length = T - (NT - 1) * BS
    centroid = tl.sum(tl.reshape(q_fp32, (NH, BS, D)), axis=1) / q_len[:, None]
    mean_kc = tl.load(kc_mean_ptr + batch_head * D + d_offsets)
    var_kc = tl.load(kc_var_ptr + batch_head * D + d_offsets)
    threshold_mean = tl.sum(centroid * mean_kc[None, :], axis=1) * scale_log2
    threshold_variance = tl.sum(centroid * centroid * var_kc[None, :], axis=1) * (scale_log2 * scale_log2)
    route_threshold = threshold_mean + tau * tl.sqrt(tl.maximum(threshold_variance, 0.0) + 1.0e-6)
    for group_start in range(0, NT, G):
        block_indices = group_start + group_offsets
        valid = block_indices < NT
        kc = tl.load(kc_ptr + ((batch * NT + block_indices[:, None]) * H + head) * D + d_offsets[None, :], mask=valid[:, None], other=0.0)
        vc = tl.load(vc_ptr + ((batch * NT + block_indices[:, None]) * H + head) * D + d_offsets[None, :], mask=valid[:, None], other=0.0)
        scores = tl.dot(q, kc.T).to(tl.float32) * scale_log2
        sink_kv = ((block_indices >= sink_start) & (block_indices < sink_end)) | ((block_indices >= sink2_start) & (block_indices < sink2_end))
        col = tl.sum(tl.reshape(scores, (NH, BS, G)), axis=1) / q_len[:, None]
        exact = ((col > route_threshold[:, None]) | (tl.abs(qblocks[:, None] - block_indices[None, :]) <= 1) | sink_kv[None, :]) & valid[None, :]
        exact_rows = tl.reshape(tl.broadcast_to(exact[:, None, :], (NH, BS, G)), (R, G))
        approximate = valid[None, :] & ~exact_rows
        approximate_scores = tl.where(approximate, scores, -float("inf"))
        new_max = tl.maximum(row_max, tl.max(approximate_scores, axis=1))
        alpha = tl.math.exp2(tl.where(row_max == new_max, 0.0, row_max - new_max))
        approximate_probability = tl.where(approximate, tl.math.exp2(approximate_scores - new_max[:, None]), 0.0)
        output = output * alpha[:, None] + tl.dot(approximate_probability.to(vc.dtype), vc)
        lengths = tl.where(block_indices == NT - 1, tail_length, BS).to(tl.float32)
        row_sum = row_sum * alpha + tl.sum(approximate_probability * lengths[None, :], axis=1)
        row_max = new_max
        union = tl.max(exact.to(tl.int32), axis=0) > 0
        exact_offsets = tl.where(union, group_offsets, G)
        for _ in range(tl.sum(union.to(tl.int32))):
            offset = tl.min(exact_offsets)
            block = group_start + offset
            pick = group_offsets == offset
            exact_offsets = tl.where(pick, G, exact_offsets)
            on = tl.max((exact & pick[None, :]).to(tl.int32), axis=1) > 0
            on_rows = tl.reshape(tl.broadcast_to(on[:, None], (NH, BS)), (R,))
            k_rows = block * BS + token_offsets
            k_valid = k_rows < T
            approx_col = tl.sum(tl.where(pick[None, :], scores, 0.0), axis=1)
            ki = tl.load(ki_ptr + ((batch * H + head) * T + k_rows[:, None]).to(tl.int64) * D + d_offsets[None, :], mask=k_valid[:, None], other=0)
            ks = tl.load(k_scale + (batch * H + head) * T + k_rows, mask=k_valid, other=1.0)
            s32 = tl.dot(qi, ki.T, out_dtype=tl.int32)
            exact_scores = s32.to(tl.float32) * (qs[:, None] * ks[None, :]) * scale_log2 + approx_col[:, None]
            exact_scores = tl.where(on_rows[:, None] & k_valid[None, :], exact_scores, -float("inf"))
            new_max = tl.maximum(row_max, tl.max(exact_scores, axis=1))
            alpha = tl.where(on_rows, tl.math.exp2(row_max - new_max), 1.0)
            exact_probability = tl.where(on_rows[:, None], tl.math.exp2(exact_scores - new_max[:, None]), 0.0)
            row_sum = row_sum * alpha + tl.sum(exact_probability, axis=1)
            vb = tl.load(v_ptr + batch * sv_b + k_rows[:, None].to(tl.int64) * sv_t + head * sv_h + d_offsets[None, :], mask=k_valid[:, None], other=0.0)
            output = output * alpha[:, None] + tl.dot(exact_probability.to(vb.dtype), vb)
            row_max = new_max
    tl.store(o_ptr + ((batch * T + q_rows[:, None]) * H + head) * D + d_offsets[None, :], (output / row_sum[:, None]).to(tl.bfloat16), mask=q_valid[:, None])


def attention(q, v, prepared, *, scale=None, tau=1.0, sink_blocks=(0, 0), sink2=(0, 0), out=None, NH=2, warps=8):
    kc, vc, sm, sv, k8, ks = prepared
    scale = q.shape[-1] ** -0.5 if scale is None else float(scale)
    B, T, H, D = q.shape; NT = triton.cdiv(T, BLOCK)
    o = torch.empty(q.shape, device=q.device, dtype=q.dtype) if out is None else out
    v = v.permute(0, 2, 1, 3).contiguous(); k8, ks = k8.permute(0, 2, 1, 3).contiguous(), ks.permute(0, 2, 1).contiguous()
    _forward_nh[(1, triton.cdiv(NT, NH), B * H)](q, v, kc, vc, k8, ks, sm, sv, o, scale, float(tau), int(sink_blocks[0]), int(sink_blocks[1]), int(sink2[0]), int(sink2[1]), T,
                                                q.stride(0), q.stride(1), q.stride(2), v.stride(0), v.stride(2), v.stride(1), H=H, D=D, NT=NT, NH=NH, BS=BLOCK, G=GROUP, num_warps=warps, num_stages=1)
    return o
