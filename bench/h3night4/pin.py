import torch, time
torch.set_grad_enabled(False); src = [torch.randint(-127, 127, (16384, 2048), dtype=torch.int8) for _ in range(40)]; torch.zeros(1).cuda(); H = torch.randn(256, 256, device="cuda")
def t(name, f):
    torch.cuda.synchronize(); a = time.time(); f(); torch.cuda.synchronize(); d = time.time() - a; print(f"{name:34s} {d:.3f} s  {40*2**25/d/2**30:.1f} GB/s", flush=True)
stage = [None]
def alloc(): stage[0] = [torch.empty(2**25, dtype=torch.int8, pin_memory=True) for _ in range(2)]
def pinned():
    ev = [None, None]
    for i, s in enumerate(src):
        j = i % 2
        if ev[j]: ev[j].synchronize()
        stage[0][j].copy_(s.view(-1)); s2 = stage[0][j].to("cuda", non_blocking=True); ev[j] = torch.cuda.Event(); ev[j].record()
for r in range(2):
    t("pageable .to(cuda)", lambda: [s.to("cuda") for s in src]); t("allocate 2 x 32 MB pinned", alloc); t("through pinned staging", pinned)
g = src[0].cuda(); t("40x float * scale", lambda: [g.float() * 0.01 for _ in range(40)]); f = g.float()
t("40x rotate fp32", lambda: [torch.matmul(f.view(-1, 8, 256), H) for _ in range(40)]); t("40x rotate fp32, 2D", lambda: [torch.matmul(f.view(-1, 256), H) for _ in range(40)]); t("40x to fp16", lambda: [f.half() for _ in range(40)])
