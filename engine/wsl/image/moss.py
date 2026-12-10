"""MOSS-Image (spike 2026-12-09): Stable Yogi's "Realism by Stable Yogi - Moss" v2.0 in the WSL warm worker.

- The DiT and the sampler come from OpenMOSS's own pipeline file (moss_pipeline.py = pipeline_moss_image.py from
  OpenMOSS-Team/MOSS-Image-SFT, Apache-2.0), vendored like krea2.py's DiT. It needs transformers >= 5.3 and diffusers
  >= 0.38: the "moss" worker stack puts /root/mosssite (transformers 5.12.1, diffusers 0.38.0, peft 0.22) first.
- The checkpoint is Civitai's ComfyUI "fp8-scaled" file: the big block linears are fp8 with one fp32 scale each and a fused
  qkv. They stay fp8 on the card (Fp8Linear: dequantised per call), the rest is bf16. ~5.4 GB.
- The text encoder is Qwen3.5-9B (its language model only; OpenMOSS's shards, the vision tower is skipped). bf16 it is
  16 GB, which with the DiT would spill the 20 GB card, so its linears are quantised to fp8 here, per tensor (~7.5 GB on the
  card); the 2 GB token table stays in RAM (a lookup, then the rows go to the card).
- The VAE is FLUX.2's (AutoencoderKLFlux2, OpenMOSS's copy), decoded in tiles.
Distilled realism finetune: 8 steps, CFG 1 (author). The author's ComfyUI sampler is ER SDE + beta; this runs OpenMOSS's
Euler on its own sigma grid (shift 5): a spike, compare before trusting the look.
"""
import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import common

ROOT = Path("/root/models/image/moss")
CHECKPOINTS = {"realism_v20": ROOT / "realism_v20_fp8.safetensors"}
STEPS = 8
FP8_MAX = 448.0


SHIFT = 5.0


def beta_sigmas(steps, alpha=0.6, beta=0.6):
    """ComfyUI samplers.beta_scheduler over ModelSamplingDiscreteFlow(shift 5, multiplier 1): 1000 shifted sigmas, picked at
    the beta distribution's quantiles; ends in 0."""
    import numpy as np
    import scipy.stats
    t = torch.arange(1, 1001, dtype=torch.float64) / 1000
    table = SHIFT * t / (1 + (SHIFT - 1) * t)
    ts = np.rint(scipy.stats.beta.ppf(1 - np.linspace(0, 1, steps, endpoint=False), alpha, beta) * 999)
    out, last = [], -1
    for v in ts:
        if v != last:
            out.append(float(table[int(v)]))
        last = v
    return torch.tensor(out + [0.0], dtype=torch.float32)


@torch.no_grad()
def er_sde(denoise, x, sigmas, gen, tick, s_noise=1.0, max_stage=3):
    """ComfyUI k_diffusion.sample_er_sde for a flow (CONST) model: lambda = sigma / (1 - sigma)."""
    scaler = lambda v: v * ((v ** 0.3).exp() + 10.0)
    n = 200.0
    pts = torch.arange(0, n, dtype=torch.float32, device=x.device)
    sigmas = sigmas.clone()
    if sigmas[0] >= 1:
        t = 1e-4  # percent_to_sigma(1e-4) of the shifted flow
        sigmas[0] = 1.0 - t if SHIFT == 1 else SHIFT * (1 - t) / (1 + (SHIFT - 1) * (1 - t))
    lam = sigmas / (1 - sigmas).clamp(min=1e-12)  # exp(-half_log_snr), half_log_snr = -logit(sigma)
    lam[-1] = 0.0
    old, old_d = None, None
    for i in range(len(sigmas) - 1):
        den = denoise(x, sigmas[i])
        tick(i, den)
        stage = min(max_stage, i + 1)
        if sigmas[i + 1] == 0:
            x = den
        else:
            ls, lt = lam[i], lam[i + 1]
            a_s, a_t = sigmas[i] / ls, sigmas[i + 1] / lt
            r = scaler(lt) / scaler(ls)
            x = (a_t / a_s) * r * x + a_t * (1 - r) * den
            if stage >= 2:
                dt = lt - ls
                step = -dt / n
                pos = lt + pts * step
                sp = scaler(pos)
                d = (den - old) / (ls - lam[i - 1])
                x = x + a_t * (dt + torch.sum(1 / sp) * step * scaler(lt)) * d
                if stage >= 3:
                    u = (d - old_d) / ((ls - lam[i - 2]) / 2)
                    x = x + a_t * ((dt ** 2) / 2 + torch.sum((pos - ls) / sp) * step * scaler(lt)) * u
                old_d = d
            if s_noise > 0:
                noise = torch.randn(x.shape, generator=gen, dtype=torch.float32).to(x.device)
                x = x + a_t * noise * s_noise * (lt ** 2 - ls ** 2 * r ** 2).sqrt().nan_to_num(nan=0.0)
        old = den
    return x


class Fp8Linear(nn.Module):
    """y = x @ (w_fp8 * scale).T (+ b): the weight stays 1 byte per value on the card, compute in bf16."""

    def __init__(self, qweight, scale, bias=None):
        super().__init__()
        self.register_buffer("qweight", qweight)
        self.register_buffer("scale", scale.float().reshape(()))
        self.bias = None if bias is None else nn.Parameter(bias, requires_grad=False)
        # the official blocks read .weight.dtype to cast their input: an empty bf16 stand-in
        self.register_buffer("weight", torch.empty(0, dtype=torch.bfloat16, device=qweight.device))
        self.in_features, self.out_features = qweight.shape[1], qweight.shape[0]

    @staticmethod
    def quantise(w):
        w = w.float()
        scale = (w.abs().amax() / FP8_MAX).clamp(min=1e-12)
        return (w / scale).to(torch.float8_e4m3fn), scale

    def forward(self, x):
        w = self.qweight.to(torch.bfloat16) * self.scale.to(torch.bfloat16)
        return F.linear(x.to(torch.bfloat16), w, None if self.bias is None else self.bias.to(torch.bfloat16))


def _set(root, name, module):
    parent, _, leaf = name.rpartition(".")
    setattr(root.get_submodule(parent) if parent else root, leaf, module)


def _dit(path):
    """The DiT from Civitai's ComfyUI fp8-scaled file: fused qkv split into q/k/v (same per-tensor scale, so exact)."""
    from safetensors import safe_open
    from .moss_pipeline import MOSSImageTransformer
    cfg = json.loads((ROOT / "transformer" / "config.json").read_text())
    with torch.device("meta"):
        dit = MOSSImageTransformer(**{k: v for k, v in cfg.items() if not k.startswith("_")})
    dev = common.DEVICE
    with safe_open(str(path), framework="pt", device="cpu") as f:
        keys = set(f.keys())
        done = set()
        for k in sorted(keys):
            if not k.endswith(".weight_scale"):
                continue
            base = k.removesuffix(".weight_scale")
            q, s = f.get_tensor(base + ".weight").to(dev), f.get_tensor(k).to(dev)
            done |= {base + ".weight", k, base + ".comfy_quant"}
            if base.endswith(".proj.qkv"):
                stem = base.removesuffix(".qkv")
                for part, name in zip(q.chunk(3, dim=0), ("q", "k", "v")):
                    _set(dit, f"{stem}.{name}", Fp8Linear(part.contiguous(), s))
            else:
                _set(dit, base, Fp8Linear(q, s))
        sd = {k: f.get_tensor(k) for k in keys - done if k != "rope.bands"}
    _, unexpected = dit.load_state_dict(sd, strict=False, assign=True)
    dit.rope.bands = dit.rope._default_bands(torch.device("cpu"))
    left = [n for n, t in list(dit.named_parameters()) + list(dit.named_buffers()) if t.device.type == "meta"]
    if unexpected or left:
        raise RuntimeError(f"Moss checkpoint does not match: not loaded {left[:5]}, unexpected {unexpected[:5]}")
    return _to_device(dit, dev)


def _to_device(model, dev):
    """Everything onto the card; floating weights in bf16, except the fp8 buffers, their scales and the fp32 RoPE bands."""
    for name, p in list(model.named_parameters()):
        _set(model, name, nn.Parameter(p.data.to(dev, torch.bfloat16), requires_grad=False))
    for name, b in list(model.named_buffers()):
        if b.device.type == "meta":
            continue
        keep = b.dtype in (torch.float8_e4m3fn,) or name.endswith((".scale", "bands"))
        model.get_submodule(name.rpartition(".")[0]).register_buffer(name.rpartition(".")[2], b.to(dev) if keep else b.to(dev, torch.bfloat16))
    return model.eval()


def _text_encoder():
    """Qwen3.5-9B's language model with fp8 linears; the embedding table in RAM."""
    from safetensors import safe_open
    from transformers import AutoConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel
    cfg = AutoConfig.from_pretrained(ROOT / "text_encoder").text_config
    with torch.device("meta"):
        te = Qwen3_5TextModel(cfg)
    linears = {n for n, m in te.named_modules() if isinstance(m, nn.Linear)}
    index = json.loads((ROOT / "text_encoder" / "model.safetensors.index.json").read_text())["weight_map"]
    dev = common.DEVICE
    by_file = {}
    for k, fn in index.items():
        if k.startswith("language_model."):
            by_file.setdefault(fn, []).append(k)
    rest = {}
    for fn, ks in by_file.items():
        with safe_open(str(ROOT / "text_encoder" / fn), framework="pt", device="cpu") as f:
            for k in ks:
                name = k.removeprefix("language_model.")
                mod = name.rpartition(".")[0]
                if mod in linears and name.endswith(".weight"):
                    q, s = Fp8Linear.quantise(f.get_tensor(k).to(dev))
                    bias_key = k.removesuffix(".weight") + ".bias"
                    bias = f.get_tensor(bias_key).to(dev, torch.bfloat16) if bias_key in index else None
                    _set(te, mod, Fp8Linear(q, s, bias))
                elif name.endswith(".bias") and name.rpartition(".")[0] in linears:
                    continue
                elif name == "embed_tokens.weight":
                    rest[name] = f.get_tensor(k).to(torch.bfloat16)  # stays on the CPU
                else:
                    t = f.get_tensor(k)
                    rest[name] = t.to(dev) if t.dtype == torch.float32 else t.to(dev, torch.bfloat16)
    te.load_state_dict(rest, strict=False, assign=True)
    # buffers that are not in the file (rotary inv_freq) were left on meta: rebuild those modules' buffers
    for name, mod in te.named_modules():
        if "rotary" in type(mod).__name__.lower():
            _set(te, name, type(mod)(config=cfg, device=dev)) if name else None
    left = [n for n, p in list(te.named_parameters()) + list(te.named_buffers()) if p.device.type == "meta"]
    if left:
        raise RuntimeError(f"Moss text encoder: not loaded {left[:5]}")
    return te.eval(), cfg


class Moss:
    family = "moss"

    def __init__(self, checkpoint="realism_v20"):
        from diffusers import AutoencoderKLFlux2
        from transformers import AutoTokenizer
        from .moss_pipeline import MOSSImagePipeline, MOSSImageScheduler
        self.dit = _dit(CHECKPOINTS[checkpoint])
        common.free_vram()
        self.te, cfg = _text_encoder()
        # the encoder (~7.5 GB fp8) waits in RAM and visits the card only to read a new prompt (~2 s). Resident it left the
        # card at ~13.7 GB, and Windows' own dwm.exe holds ~5 GB of the 20 GB: some renders spilled and took a minute longer
        self.te.to("cpu")
        common.free_vram()
        self.tok = AutoTokenizer.from_pretrained(ROOT / "tokenizer")
        self.vae = AutoencoderKLFlux2.from_pretrained(ROOT / "vae", torch_dtype=torch.bfloat16).to(common.DEVICE).eval()
        # tiles of 512 px: the config's 1024 never tiled an 832x1216 picture, and the whole decode at once pushed the card past
        # 20 GB for a moment - WSL spilled into shared memory and the PC froze just before the picture came (2026-12-09)
        self.vae.enable_tiling()
        self.vae.tile_sample_min_size, self.vae.tile_latent_min_size = 512, 64
        self.pipe = MOSSImagePipeline(self.dit, MOSSImageScheduler(), None, None, self.vae)
        self.pipe.__class__ = type("MossOnCard", (MOSSImagePipeline,), {"_execution_device": property(lambda _: common.DEVICE)})
        self.pipe.set_progress_bar_config(disable=True)
        self._cache = (None, None)
        self.loras = ()

    def gb(self):
        return 21.0

    def release(self):
        for m in (self.dit, self.te, self.vae):
            m.to("meta")
        self.pipe = self.dit = self.te = self.vae = None

    @torch.no_grad()
    def encode(self, prompt):
        text = self.tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                            add_generation_prompt=True, enable_thinking=True)
        ids = self.tok(text, return_tensors="pt", truncation=True, max_length=4096)["input_ids"]
        emb = F.embedding(ids, self.te.embed_tokens.weight).to(common.DEVICE)
        table = self.te.embed_tokens
        self.te.embed_tokens = None  # the 2 GB token table stays on the CPU
        try:
            self.te.to(common.DEVICE)
            out = self.te(inputs_embeds=emb, use_cache=False, return_dict=True).last_hidden_state
        finally:
            self.te.to("cpu")
            self.te.embed_tokens = table
            common.free_vram()
        return out.to(torch.bfloat16), torch.ones(out.shape[:2], dtype=torch.bool, device=out.device)

    @torch.no_grad()
    def set_loras(self, loras):
        """LoRAs as a bf16 side path per layer (y += B(Ax)·scale), like zimage.py: merging into the fp8 weights would drown them.
        Kohya names (lora_unet_layers_N_proj_q) or peft ones (layers.N.proj.q.lora_A); a fused qkv LoRA is split in thirds."""
        import re
        from safetensors.torch import load_file
        key = tuple((l["path"], float(l["strength"])) for l in loras)
        if key == self.loras:
            return
        for h in getattr(self, "_hooks", []):
            h.remove()
        self._hooks = []
        mods = dict(self.dit.named_modules())
        rx = re.compile(r"layers[._](\d+)[._]proj[._](qkv|q|k|v|o|ffn_up_gate|ffn_down)$")
        side = {}
        for path, strength in key:
            sd = load_file(path)
            for k in [k for k in sd if k.endswith((".lora_down.weight", ".lora_A.weight"))]:
                base = k.rsplit(".lora_", 1)[0]
                up = sd.get(base + ".lora_up.weight", sd.get(base + ".lora_B.weight"))
                m = rx.search(base.removeprefix("lora_unet_").removeprefix("diffusion_model."))
                if m is None or up is None:
                    raise ValueError(f"This LoRA does not fit MOSS-Image ({base}).")
                down, alpha = sd[k], sd.get(base + ".alpha")
                scale = strength * (float(alpha) / down.shape[0] if alpha is not None else 1.0)
                n, part = m.groups()
                targets = [(f"layers.{n}.proj.{x}", u) for x, u in zip("qkv", up.chunk(3, dim=0))] if part == "qkv" else [(f"layers.{n}.proj.{part}", up)]
                for name, u in targets:
                    if name not in mods:
                        raise ValueError(f"This LoRA does not fit MOSS-Image ({name}).")
                    side.setdefault(name, []).append((down.to(common.DEVICE, torch.bfloat16), u.contiguous().to(common.DEVICE, torch.bfloat16), scale))

        def hook(pairs):
            def add(mod, inp, out):
                x = inp[0].to(torch.bfloat16)
                for a, b, sc in pairs:
                    out = out + ((x @ a.T) @ b.T * sc).to(out.dtype)
                return out
            return add

        for name, pairs in side.items():
            self._hooks.append(mods[name].register_forward_hook(hook(pairs)))
        self.loras = key
        common.free_vram()

    @torch.no_grad()
    def generate(self, p, emit, stopped):
        """p: prompt, width, height, seed, steps (8), cfg (1), sampler ("er_sde" | "euler"). -> PIL image.
        ComfyUI's way, as the Civitai pictures were made: flow sigmas with shift 5 (supported_models.MOSSImage), the beta
        scheduler (alpha = beta = 0.6), ER-SDE (k_diffusion.sample_er_sde, VP ER-SDE-Solver-3), CFG against the empty prompt
        (no skipped block). OpenMOSS's own sampler (Euler, CFG with block 22 skipped) stays as sampler "euler"."""
        self.set_loras(p.get("loras") or [])
        steps, cfg = int(p.get("steps") or STEPS), float(p.get("cfg") or 1.0)
        if self._cache[0] != p["prompt"]:
            self._cache = (p["prompt"], self.encode(p["prompt"]))
        pos, pos_mask = self._cache[1]
        neg = None
        if cfg != 1.0:
            if getattr(self, "_empty", None) is None:
                self._empty = self.encode("")
            neg = self._empty
        h, w = int(p["height"]) // 16, int(p["width"]) // 16
        gen = torch.Generator("cpu").manual_seed(int(p["seed"]))
        x = torch.randn((1, 128, h, w), generator=gen, dtype=torch.float32).to(common.DEVICE)
        sigmas = beta_sigmas(steps).to(common.DEVICE)

        def denoise(x, sigma):
            t = (sigma * 1000).reshape(1)
            v = self.dit(x.to(torch.bfloat16), t, pos, pos_mask).sample.float()
            if neg is not None:
                u = self.dit(x.to(torch.bfloat16), t, neg[0], neg[1]).sample.float()
                v = u + cfg * (v - u)
            return x - sigma * v  # flow: x0 = x - sigma * velocity

        def tick(i, x0):
            if stopped():
                raise InterruptedError("stopped")
            emit(i + 1, steps, x0[0])

        if p.get("sampler", "er_sde") == "euler":
            for i in range(len(sigmas) - 1):
                x0 = denoise(x, sigmas[i])
                x = x0 + (x - x0) * (sigmas[i + 1] / sigmas[i])
                tick(i, x0)
        else:
            x = er_sde(denoise, x, sigmas, gen, tick)
        return self.decode(x)

    @torch.no_grad()
    def decode(self, z):
        """OpenMOSS's decode: undo the latent batch norm, unpatch 2x2, FLUX.2 VAE (tiled)."""
        z = z.to(self.vae.dtype)
        bn, eps = self.vae.bn, self.vae.config.batch_norm_eps
        z = z * (bn.running_var + eps).sqrt().to(z).view(1, -1, 1, 1) + bn.running_mean.to(z).view(1, -1, 1, 1)
        b, c, h, w = z.shape
        z = z.reshape(b, c // 4, 2, 2, h, w).permute(0, 1, 4, 2, 5, 3).reshape(b, c // 4, 2 * h, 2 * w)
        img = self.vae.decode(z, return_dict=False)[0].clamp(-1, 1)
        common.free_vram()
        from PIL import Image
        arr = ((img[0].float().permute(1, 2, 0) + 1) * 127.5).round().byte().cpu().numpy()
        return Image.fromarray(arr)

    def preview_factors(self):
        return None, None  # no RGB table for the FLUX.2 latent yet: no live preview (common.preview never raises)
