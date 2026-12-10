"""Z-Image-Turbo (Glia seed dreamforge_wsl_rework): Dreamforge's text-to-image model, in the WSL warm worker.

diffusers 0.36's ZImagePipeline on the same files ComfyUI used (copied to ext4 under ROOT): the bf16 DiT through
from_single_file (diffusers converts ComfyUI's fused qkv keys), Qwen3-4B as the text encoder from ComfyUI's single file
(keys lose their "model." prefix), the FLUX VAE (ae.safetensors). Configs + tokenizer come from Tongyi-MAI/Z-Image-Turbo
(json/txt only, in ROOT/repo). Turbo = distilled: 8 steps, no CFG. The DiT is stored as fp8
(layerwise casting, computed in bf16), so DiT + bf16 encoder + VAE stay on the card with room to spare.
"""
from pathlib import Path

import torch

from . import common

ROOT = Path("/root/models/image/zimage")
REPO = ROOT / "repo"
STEPS = 8

# ComfyUI latent_formats.Flux: a cheap picture of the 16-channel latent for the step preview
FLUX_RGB = ([[-0.0346, 0.0244, 0.0681], [0.0034, 0.0210, 0.0687], [0.0275, -0.0668, -0.0433], [-0.0174, 0.0160, 0.0617],
             [0.0859, 0.0721, 0.0329], [0.0004, 0.0383, 0.0115], [0.0405, 0.0861, 0.0915], [-0.0236, -0.0185, -0.0259],
             [-0.0245, 0.0250, 0.1180], [0.1008, 0.0755, -0.0421], [-0.0515, 0.0201, 0.0011], [0.0428, -0.0012, -0.0036],
             [0.0817, 0.0765, 0.0749], [-0.1264, -0.0522, -0.1103], [-0.0280, -0.0881, -0.0499], [-0.1262, -0.0982, -0.0778]],
            [-0.0329, -0.0718, -0.0851])


def _text_encoder():
    from safetensors.torch import load_file
    from transformers import AutoConfig, Qwen3Model
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding
    cfg = AutoConfig.from_pretrained(REPO / "text_encoder")
    with torch.device("meta"):
        te = Qwen3Model(cfg)
    # assign = the loaded tensors become the weights: one 8 GB copy in RAM, not two (two spilled the 24 GB VM, 2026-12-09)
    te.load_state_dict({k.removeprefix("model."): v for k, v in load_file(str(ROOT / "qwen_3_4b.safetensors")).items()
                        if not k.startswith("lm_head")}, assign=True, strict=True)
    te.rotary_emb = Qwen3RotaryEmbedding(config=cfg)  # its inv_freq buffer is not in the file (it was left on meta)
    return te.to(torch.bfloat16).eval()


class ZImage:
    family = "z_image"

    def __init__(self):
        from diffusers import AutoencoderKL, ZImagePipeline, ZImageTransformer2DModel
        dit = ZImageTransformer2DModel.from_single_file(str(ROOT / "z_image_turbo_bf16.safetensors"),
                                                        config=str(REPO), subfolder="transformer", torch_dtype=torch.bfloat16)
        vae = AutoencoderKL.from_single_file(str(ROOT / "ae.safetensors"), config=str(REPO), subfolder="vae",
                                             torch_dtype=torch.bfloat16)
        self.pipe = ZImagePipeline.from_pretrained(str(REPO), transformer=dit, vae=vae, text_encoder=_text_encoder(),
                                                   torch_dtype=torch.bfloat16)  # the tokenizer from REPO/tokenizer
        # the DiT stored as fp8 (6 GB, as ComfyUI loaded it), computed in bf16: DiT + encoder + VAE stay on the card (~15 GB).
        # Near the card's 20 GB WSL spills into shared memory: everything crawls, the whole PC too (2026-12-09)
        dit.enable_layerwise_casting(storage_dtype=torch.float8_e4m3fn, compute_dtype=torch.bfloat16)
        self.pipe.__class__ = type("ZImageOnCard", (type(self.pipe),), {"_execution_device": property(lambda _: common.DEVICE)})
        self.pipe.to(common.DEVICE)
        vae.enable_tiling()  # a whole 1024² decode wants 4.5 GB at once; 512 px tiles keep the card under the spill line
        vae.tile_sample_min_size, vae.tile_latent_min_size = 512, 64  # the config's 1024 would never tile a 1024² picture
        self._cache = (None, None)
        self.pipe.set_progress_bar_config(disable=True)
        self.loras = ()

    def gb(self):
        return 21.0

    def release(self):
        """Drop every weight (runner: before another model loads). The pipeline holds its modules in hook closures, so
        dropping the object alone left ~15 GB on the card and the next model ran out of memory (2026-12-09)."""
        self.pipe.transformer.to("meta"); self.pipe.text_encoder.to("meta"); self.pipe.vae.to("meta")
        self._hooks = []
        self.pipe = None

    # ---- LoRA: merged into the weights (the DiT is stored fp8, where PEFT's adapters can't run, and diffusers 0.36 does
    # not map ComfyUI-style Z-Image LoRAs onto its split attention). A touched weight is rebuilt from the original file + every
    # active delta, so taking a LoRA off is exact, not an fp8 subtraction.
    def _target(self, base):
        """ComfyUI module path (layers.N.attention.qkv) -> [(diffusers parameter, rows slice or None)]."""
        if base.endswith(".attention.qkv"):
            stem = base.removesuffix(".qkv")
            return [(f"{stem}.to_{x}.weight", n) for n, x in enumerate("qkv")]
        return [(base.replace(".attention.out", ".attention.to_out.0") + ".weight", None)]

    def _parts(self, path, strength):
        """{diffusers parameter: [(down, up, scale, rows chunk or None)]} of one LoRA file: small, kept on the CPU."""
        from safetensors.torch import load_file
        sd = load_file(path)
        out = {}
        for k in [k for k in sd if k.endswith(".lora_A.weight")]:
            base = k.removesuffix(".lora_A.weight")
            alpha = sd.get(base + ".alpha")
            scale = strength * (float(alpha) / sd[k].shape[0] if alpha is not None else 1.0)
            for param, chunk in self._target(base.removeprefix("diffusion_model.")):
                out.setdefault(param, []).append((sd[k], sd[base + ".lora_B.weight"], scale, chunk))
        return out

    @torch.no_grad()
    def set_loras(self, loras):
        """LoRAs as a bf16 side path per layer (y += B(Ax)·scale), never merged into the weights. Merging into the fp8
        storage drowned them: a LoRA moves a weight by ~0.3-1.4 %, fp8's rounding step is ~6 %, so the measured rounding
        error was 1.5-5x the LoRA's own change (Instapic, 2026-12-09) - the look barely came through."""
        key = tuple((l["path"], float(l["strength"])) for l in loras)
        if key == self.loras:
            return
        for h in getattr(self, "_hooks", []):
            h.remove()
        self._hooks = []
        mods = dict(self.pipe.transformer.named_modules())
        side = {}
        for path, strength in key:
            for param, ps in self._parts(path, strength).items():
                name = param.removesuffix(".weight")
                if name not in mods:
                    raise ValueError(f"This LoRA does not fit Z-Image-Turbo ({param}).")
                for down, up, scale, chunk in ps:
                    up = up.chunk(3, dim=0)[chunk] if chunk is not None else up
                    side.setdefault(name, []).append((down.to(common.DEVICE, torch.bfloat16),
                                                      up.contiguous().to(common.DEVICE, torch.bfloat16), scale))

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
        """p: prompt, width, height, seed, steps (default 8), loras. emit(step, total, latent) per step. -> PIL image."""
        self.set_loras(p.get("loras") or [])
        steps = int(p.get("steps") or STEPS)

        def on_step(pipe, i, t, kw):
            if stopped():
                pipe._interrupt = True
            emit(i + 1, steps, kw["latents"][0])
            return kw

        if self._cache[0] != p["prompt"]:
            embeds, _ = self.pipe.encode_prompt(p["prompt"], device=common.DEVICE, do_classifier_free_guidance=False)
            self._cache = (p["prompt"], embeds)
        out = self.pipe(prompt_embeds=self._cache[1], width=int(p["width"]), height=int(p["height"]), num_inference_steps=steps,
                        guidance_scale=0.0, generator=torch.Generator("cpu").manual_seed(int(p["seed"])),
                        callback_on_step_end=on_step, callback_on_step_end_tensor_inputs=["latents"])
        return out.images[0]

    def preview_factors(self):
        return FLUX_RGB
