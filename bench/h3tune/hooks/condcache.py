# Speed night 4, E4: conditioning cache. The rows in front of the target audio / video (text, reference pictures) are computed in full only in the
# steps of var "cond_full" (default [0]); in the others the blocks run on the target rows alone and attend to the K / V the conditioning rows had in
# the last full step (after norm and RoPE, kept per layer on the GPU). Cut at a whole 64-token block, so Sol's blocks stay the same ones.
import torch as _torch, sys as _sys
_sys.path.insert(0, "/mnt/c/dev/morpheus/bench/h3night4")
import kwin as _kw, shared.sol_attn as _ss
from shared.sol_attn import interface as _itf
from models.minimax_h3 import transformer as _tr, sol_attention as _sa
_full = set(var.get("cond_full", [0]))
_S = {"step": -1, "mode": None, "cut": 0, "kv": {}, "layer": None, "last_tau": None, "seen": None}
_bf = _sa.MiniMaxH3SolAttention.begin_forward
def _begin(self, layout, device, dtype, tau, grouped_video=False):
    _bf(self, layout, device, dtype, tau, grouped_video)
    S = _S
    if S["last_tau"] is None or float(tau) > S["last_tau"]: S["step"], S["kv"] = -1, {}
    S["last_tau"] = float(tau); S["step"] += 1
    first = min(int(layout.audio_indices[layout.num_condition_audio_rows]), int(layout.video_indices[layout.num_condition_video_rows]))
    S["cut"] = first // 64 * 64
    if S["step"] in _full: S["kv"] = {}
    S["mode"] = "store" if S["step"] in _full else "use"
    if S["mode"] == "store" and S["step"] == max(_full | {0}) and False: pass
    print(f"## condcache step {S['step']} {S['mode']} cut {S['cut']}/{layout.sequence_length} vram {_torch.cuda.memory_allocated() / 2**30:.1f} GB", flush=True)
_sa.MiniMaxH3SolAttention.begin_forward = _begin
_blk = _tr.DiTBlock.forward
def _block(self, x_list, temb, segments, rope, residual_signature_elements=0):
    S = _S
    if S["mode"] is None or type(self) is not _tr.DiTBlock or residual_signature_elements: return _blk(self, x_list, temb, segments, rope, residual_signature_elements)
    i = self._cc
    S["layer"] = i
    if S["mode"] == "store":
        out = _blk(self, x_list, temb, segments, rope); S["layer"] = None; return out
    c = S["cut"]
    if i == S["first"]: h = x_list[0]; x_list.clear(); x_list = [h[c:]]; h = None
    seg = [(max(a, c) - c, b - c, r) for a, b, r in segments if b > c]
    rp = tuple(None if t is None else t[:, c:] for t in rope) if isinstance(rope, tuple) else rope[:, c:]
    out = _blk(self, x_list, temb, seg, rp); S["layer"] = None
    if i == S["last"]:  # the head reads rows by their place in the whole sequence
        full = out.new_zeros((out.shape[0] + c, out.shape[1])); full[c:] = out; out = full
    return out
_tr.DiTBlock.forward = _block
_mf = _tr.MiniMaxH3Model.forward
def _model(self, *a, **k):
    for i, b in enumerate(self.blocks): b._cc = i
    _S["first"], _S["last"] = self.kept_blocks[0], self.kept_blocks[-1]
    try: return _mf(self, *a, **k)
    finally: _S["mode"] = None
_tr.MiniMaxH3Model.forward = _model
_ca = _sa.MiniMaxH3SolAttention.__call__
def _call(self, qkv_list, use_sol):
    S = _S; i = S["layer"]
    if i is None or not use_sol: return _ca(self, qkv_list, use_sol)
    q, k, v = qkv_list; c = S["cut"]
    if S["mode"] == "store":
        S["kv"][i] = (k[:, :c].clone(memory_format=_torch.contiguous_format), v[:, :c].clone(memory_format=_torch.contiguous_format)); q = k = v = None
        return _ca(self, qkv_list, use_sol)
    qkv_list.clear(); ck, cv = S["kv"][i]
    k = _torch.cat((ck, k), 1); v = _torch.cat((cv, v), 1); p = _ss.prepare_kv(k, v); k = None
    return _kw.attention(q, v, p, tau=self.tau, sink_blocks=_itf._sink_block_range(v.shape[1], 0, self.sink_tokens))
_sa.MiniMaxH3SolAttention.__call__ = _call
def _st(*a, **k): raise RuntimeError("condcache: staged Sol path not covered")
_sa.MiniMaxH3SolAttention.attention = _st
print("## condcache loaded, full steps", sorted(_full), flush=True)
