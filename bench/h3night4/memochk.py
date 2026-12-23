"""Reuse of unpacked GGUF weights inside kernels.mlp: identical output, no leak past the call, DoRA-style callers get their own tensor."""
import sys; sys.path[:0] = ["/mnt/c/dev/morpheus/engine/wsl", "/root/wangp"]; import amdspoof  # noqa
import torch, gguf_triton as g, gguf; from shared.kernels import ops
torch.set_grad_enabled(False); Q = gguf.GGMLQuantizationType.Q6_K; W = g._G.GGUFWeightTensor
def lin(a, b):
    raw = torch.randint(0, 255, (a * b // 256, 210), dtype=torch.uint8, device="cuda"); raw[:, 208:] = torch.tensor([0x00, 0x10], dtype=torch.uint8, device="cuda")
    w = W.create(raw.reshape(-1), (b, a), (a, 1), torch.bfloat16, tensor_type=Q, tensor_shape=(b, a))
    m = torch.nn.Module(); m.w = w; m.out_features = b; m.forward = lambda x: w.linear(x); return m
f1, f2 = lin(5376, 28672), lin(14336, 5376); x = torch.randn(36829, 5376, device="cuda", dtype=torch.bfloat16); n = [0]; o = g._gguf_dequantize_tensor
def count(*a, **k): n[0] += 1; return o(*a, **k)
g._G._gguf_dequantize_tensor = count
out = {}
for name, fn in (("before", g._plain_mlp), ("reuse", ops.mlp)):
    n[0] = 0; torch.cuda.reset_peak_memory_stats(); out[name] = fn([x.clone()], f1, f2, "swiglu"); print(name, "unpacks", n[0], "peak GB %.2f" % (torch.cuda.max_memory_allocated() / 2**30), "finite", bool(out[name].isfinite().all()))
print("identical", torch.equal(out["before"], out["reuse"]), "| memo empty after the call", g._memo is None)
g._memo = {}; a, b = f1.w.dequantize(), f1.w.dequantize(); c, d = (f1.w.dequantize(dtype=torch.bfloat16) for _ in "ab"); print("no dtype: own tensors", a.data_ptr() != b.data_ptr(), "| dtype: shared", c is d); g._memo = None
