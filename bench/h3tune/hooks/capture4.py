# Speed night 4: save q, k, v of several Sol calls (step:layer) plus the packed layout, then stop the run.
import os as _os, torch as _torch
import shared.sol_attn as _sol
from models.minimax_h3 import sol_attention as _sa, transformer as _tr
_os.makedirs("/root/solbench/n4", exist_ok=True)
_want = {tuple(int(x) for x in w.split(":")) for w in var.get("capture", ["1:10", "1:35", "4:25", "6:12", "6:40"])}
_st = {"step": -1, "call": 0, "k": None, "layout": None}; _left = [len(_want)]
_b0 = _sa.MiniMaxH3SolAttention.begin_forward
def _begin(self, layout, device, dtype, tau, grouped_video=False):
    _st["step"] += 1; _st["call"] = 0
    _st["layout"] = {"T": layout.sequence_length, "text": len(layout.text_indices), "cond_video": layout.num_condition_video_rows, "cond_audio": layout.num_condition_audio_rows,
                     "sink": int(layout.video_indices[layout.num_condition_video_rows]), "dense": layout.dense_spans, "pos": layout.position_ids.clone()}
    if _st["step"] == 0: print("## LAYOUT", {k: v for k, v in _st["layout"].items() if k != "pos"}, flush=True)
    _b0(self, layout, device, dtype, tau, grouped_video)
_sa.MiniMaxH3SolAttention.begin_forward = _begin
_plain = lambda t: _torch.Tensor.as_subclass(t.detach(), _torch.Tensor).cpu().clone().contiguous()
_u0 = _sol.sol_attn
def _un(q, k, v, **kw):  # 10Eros: fused qkv -> the unstaged entry
    if (_st["step"], _st["call"]) in _want:
        f = f"/root/solbench/n4/s{_st['step']}_l{_st['call']}.pt"
        _torch.save({"q": _plain(q), "k": _plain(k), "v": _plain(v), "kw": {a: b for a, b in kw.items() if a in ("tau", "sink_start", "sink_tokens")}, "layout": _st["layout"]}, f)
        _left[0] -= 1; print("## captured", f, tuple(q.shape), kw, flush=True)
        if not _left[0]: print("## capture done", flush=True); _os._exit(0)
    _st["call"] += 1
    return _u0(q, k, v, **kw)
_sol.sol_attn = _un
