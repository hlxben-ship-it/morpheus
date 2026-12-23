# Speed night 4: the target video's tokens in 3D order (var "order": "4x4x4" tiles, "hilbert") instead of raster strips, through WanGP's own
# target_video_order permutation (grouped masks use it). Only the order changes: same tokens, same RoPE per token, output put back.
import torch as _torch, sys as _sys
_sys.path.insert(0, "/mnt/c/dev/morpheus/bench/h3night4")
from tokens import video_order as _vo
from models.minimax_h3 import transformer as _tr, sol_attention as _sa
_o = {}
_fwd0 = _tr.MiniMaxH3Model.forward
def _forward(self, video_x, audio_x, sigma_video, sigma_audio, context, payload, *a, **k):
    if payload.get("target_video_order") is None and video_x.shape[0] == 1 and sigma_video.numel() == 1:
        t, h, w = video_x.shape[2], video_x.shape[3] // self.patch_size[1], video_x.shape[4] // self.patch_size[2]
        if (t, h, w) not in _o:
            _o[t, h, w] = _vo(t, h, w, var["order"]); print("## order", var["order"], (t, h, w), flush=True)
        o = _o[t, h, w].to(video_x.device); payload["target_video_order"] = o; payload["target_video_inverse_order"] = _torch.argsort(o)
        payload["target_video_fixed_rows"] = 0; payload["target_video_mask_active"] = False
    return _fwd0(self, video_x, audio_x, sigma_video, sigma_audio, context, payload, *a, **k)
_tr.MiniMaxH3Model.forward = _forward
_bf = _sa.MiniMaxH3SolAttention.begin_forward
_sa.MiniMaxH3SolAttention.begin_forward = lambda self, layout, device, dtype, tau, grouped_video=False: _bf(self, layout, device, dtype, tau, False)
