import sys, glob, os, time; sys.path[:0] = ["/mnt/c/dev/morpheus/engine/wsl", "/root/wangp"]; os.chdir("/root/wangp"); import amdspoof  # noqa
import torch, cProfile, pstats
from models.minimax_h3 import minimax_h3_main as m; import h3_decoder as hd
f = ["ckpts/minimax_h3/minimax_h3_video_vae_int8_convrot.safetensors"]
torch.set_grad_enabled(False); vae = m._load_video_vae(os.path.abspath(f[0])); print("supported", hd.supported(vae), vae.decoder.transformer_blocks[0].ff.w1.weight._data.device)
torch.zeros(1).cuda(); hd.LIB.load()
for r in range(3):
    torch.cuda.synchronize(); t = time.time(); w = hd.weights(vae); torch.cuda.synchronize(); print("weights %.2f s" % (time.time() - t), "GB %.1f" % (torch.cuda.memory_allocated() / 2**30), flush=True); del w; torch.cuda.empty_cache()
A = {}
def T(k, f):
    torch.cuda.synchronize(); t = time.time(); r = f(); torch.cuda.synchronize(); A[k] = A.get(k, 0) + time.time() - t; return r
for b in vae.decoder.transformer_blocks:
    for l in (b.attn.to_q, b.attn.to_k, b.attn.to_v, b.attn.to_out, b.ff.w1, b.ff.w2):
        q = l.weight; d = T("copy", lambda: q._data.to("cuda")); s = T("scale", lambda: q._scale.to("cuda").float()); x = T("float", lambda: d.float()); x = T("mul", lambda: x * s); x = T("rotate", lambda: hd._rotate_activation(x, l._convrot_group_size)); x = T("fp16", lambda: x.to(torch.float16)); x = T("contig", lambda: x.contiguous())
print({k: round(v, 2) for k, v in A.items()}, type(q._data), q._data.is_pinned())
