# Speed night 4: the final video latent of the job, for decoder benches (nbdec.py).
import torch as _torch
from models.minimax_h3.video_vae import MiniMaxH3VideoVAE as _V
_d0 = _V.decode
def _dec(self, latents, *a, **k):
    _torch.save({"z": latents.detach().cpu().clone(), "a": a, "k": k}, "/root/solbench/lat_%s.pt" % var["name"]); return _d0(self, latents, *a, **k)
_V.decode = _dec
