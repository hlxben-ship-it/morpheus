"""morpheus — the ComfyUI side of Morpheus: workflows for Soulforge (FLUX.2 Klein, NoobAI) and Yumeko (JANKU), the
ComfyUI client, and gallery helpers (keep, slug, pixelate).

Dreamforge's chat no longer renders here: it runs in the WSL engine (dreamforge.py, Glia seed dreamforge_wsl_rework).
"""
import asyncio
import json
import re
import threading
import time
import uuid
import urllib.parse
import urllib.request
from io import BytesIO
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).parent
SERVER = "http://127.0.0.1:8188"
COMFY_MODELS = ROOT / "ComfyUI" / "models"
OUTPUT = ROOT / "output"
COMFY_INPUT = ROOT / "ComfyUI" / "input"
COMFY_TEMP = ROOT / "ComfyUI" / "temp"



def flux2_klein_workflow(prompt: str, width: int, height: int, seed: int, steps: int) -> dict:
    """FLUX.2 [klein] 4B, distilled: 4 steps, cfg 1, after ComfyUI's image_flux2_klein_text_to_image template.

    Its text encoder is the Qwen3-4B file. The encoder stays on the
    GPU: FLUX.2's text encoding on the CPU did not finish in 13 minutes, and model (7.7 GB) plus
    encoder (8 GB) fit the 20 GB card together.
    """
    return {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "flux-2-klein-4b.safetensors", "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen_3_4b.safetensors", "type": "flux2", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": "flux2-vae.safetensors"}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": prompt}},
        "6": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["5", 0]}},
        "7": {"class_type": "EmptyFlux2LatentImage", "inputs": {"width": width, "height": height, "batch_size": 1}},
        "8": {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}},
        "9": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
        "11": {"class_type": "Flux2Scheduler", "inputs": {"steps": steps, "width": width, "height": height}},
        "12": {"class_type": "CFGGuider", "inputs": {"model": ["1", 0], "positive": ["5", 0], "negative": ["6", 0], "cfg": 1.0}},
        "13": {"class_type": "SamplerCustomAdvanced", "inputs": {
            "noise": ["8", 0], "guider": ["12", 0], "sampler": ["9", 0], "sigmas": ["11", 0], "latent_image": ["7", 0]}},
        "14": {"class_type": "VAEDecode", "inputs": {"samples": ["13", 0], "vae": ["3", 0]}},
        "10": {"class_type": "SaveImage", "inputs": {"images": ["14", 0], "filename_prefix": "morpheus"}},
    }


def sdxl_workflow(ckpt: str, sampler: str, scheduler: str, cfg: float, negative: str, prefix: str = "", clip_skip: int = 1,
                  hires: float = 1.0):
    """Build a workflow function for an SDXL (or SD 1.5) checkpoint (model, text encoders and VAE in one file).

    negative is the default; a call can pass its own (Manual's Negative field). build.negative exposes the default.
    clip_skip 2 reads the text encoder's second-to-last layer, which Pony was trained with.
    hires above 1 is a hires fix: the picture is scaled up in latent space and sampled again at half strength, for
    SD 1.5, whose small native size looks soft. width and height stay the first pass, the output is hires times larger.
    """
    default, default_prefix = negative, prefix

    def build(prompt: str, width: int, height: int, seed: int, steps: int, negative: str | None = None,
              prefix: str | None = None, loras: list | None = None) -> dict:
        negative = default if negative is None else negative
        prefix = default_prefix if prefix is None else prefix
        clip = ["1", 1] if clip_skip == 1 else ["2", 0]
        graph = {
            "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": ckpt}},
            "5": {"class_type": "CLIPTextEncode", "inputs": {"clip": clip, "text": prefix + prompt}},
            "6": {"class_type": "CLIPTextEncode", "inputs": {"clip": clip, "text": negative}},
            "7": {"class_type": "EmptyLatentImage", "inputs": {"width": width, "height": height, "batch_size": 1}},
            "8": {"class_type": "KSampler", "inputs": {
                "model": ["1", 0], "positive": ["5", 0], "negative": ["6", 0], "latent_image": ["7", 0],
                "seed": seed, "steps": steps, "cfg": cfg, "sampler_name": sampler, "scheduler": scheduler, "denoise": 1.0}},
            "9": {"class_type": "VAEDecode", "inputs": {"samples": ["8", 0], "vae": ["1", 2]}},
            "10": {"class_type": "SaveImage", "inputs": {"images": ["9", 0], "filename_prefix": "morpheus"}},
        }
        if clip_skip != 1:
            graph["2"] = {"class_type": "CLIPSetLastLayer", "inputs": {"clip": ["1", 1], "stop_at_clip_layer": -clip_skip}}
        if hires != 1:
            graph["11"] = {"class_type": "LatentUpscaleBy", "inputs": {"samples": ["8", 0], "upscale_method": "nearest-exact", "scale_by": hires}}
            graph["12"] = {"class_type": "KSampler", "inputs": {
                "model": ["1", 0], "positive": ["5", 0], "negative": ["6", 0], "latent_image": ["11", 0],
                "seed": seed, "steps": max(10, steps // 2), "cfg": cfg, "sampler_name": sampler, "scheduler": scheduler, "denoise": 0.5}}
            graph["9"]["inputs"]["samples"] = ["12", 0]
        graph, model = lora_chain(graph, ["1", 0], loras or [])
        graph["8"]["inputs"]["model"] = model
        if "12" in graph:
            graph["12"]["inputs"]["model"] = model
        triggers = "".join(LORAS[k]["trigger"] + ", " for k in loras or [] if LORAS[k].get("trigger"))
        graph["5"]["inputs"]["text"] = triggers + graph["5"]["inputs"]["text"]
        return graph
    build.negative, build.prefix = default, default_prefix
    return build


def flux2_klein_edit_workflow(prompt: str, image: str, width: int, height: int, seed: int, steps: int) -> dict:
    """FLUX.2 [klein] 4B as an editor, after ComfyUI's image_flux2_klein_image_edit template.

    The source image is VAE-encoded and attached to both conditionings as a reference latent;
    the model follows the instruction and keeps what it does not mention.
    """
    graph = flux2_klein_workflow(prompt, width, height, seed, steps)
    graph.update({
        "20": {"class_type": "LoadImage", "inputs": {"image": image}},
        "21": {"class_type": "ImageScale", "inputs": {"image": ["20", 0], "upscale_method": "lanczos",
                                                      "width": width, "height": height, "crop": "center"}},
        "22": {"class_type": "VAEEncode", "inputs": {"pixels": ["21", 0], "vae": ["3", 0]}},
        "23": {"class_type": "ReferenceLatent", "inputs": {"conditioning": ["5", 0], "latent": ["22", 0]}},
        "24": {"class_type": "ReferenceLatent", "inputs": {"conditioning": ["6", 0], "latent": ["22", 0]}},
    })
    graph["12"]["inputs"].update({"positive": ["23", 0], "negative": ["24", 0]})
    return graph


def qwen_edit_workflow(prompt: str, image: str, width: int, height: int, seed: int, steps: int, loras: list | None = None) -> dict:
    """Qwen-Image-Edit-2511 (20B, Q5_K_M GGUF) with the 4-step Lightning LoRA, after ComfyUI's image_qwen_image_edit_2511
    template. Its Qwen2.5-VL encoder reads the picture along with the instruction, which keeps who she is through
    an outfit change better than Klein, at the cost of loading 22 GB in turns.

    loras are LORAS keys (None = the defaults), chained after the model. Without a speed LoRA (Lightning) it samples
    the base model's way: 40 steps at cfg 4, about ten times slower.
    """
    loras = lora_keys("qwen-image-edit-2511", loras)
    graph, model = lora_chain({"1": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": "qwen-image-edit-2511-Q5_K_M.gguf"}}},
                              ["1", 0], loras)
    fast = any(LORAS[k].get("speed") for k in loras)
    if not fast:
        steps = 40
    return graph | {
        "16": {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": model, "shift": 3.1}},
        "17": {"class_type": "CFGNorm", "inputs": {"model": ["16", 0], "strength": 1.0}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen_2.5_vl_7b_fp8_scaled.safetensors", "type": "qwen_image", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": "qwen_image_vae.safetensors"}},
        "20": {"class_type": "LoadImage", "inputs": {"image": image}},
        "21": {"class_type": "ImageScale", "inputs": {"image": ["20", 0], "upscale_method": "lanczos",
                                                      "width": width, "height": height, "crop": "center"}},
        "5": {"class_type": "TextEncodeQwenImageEditPlus", "inputs": {"clip": ["2", 0], "prompt": prompt, "vae": ["3", 0], "image1": ["21", 0]}},
        "6": {"class_type": "TextEncodeQwenImageEditPlus", "inputs": {"clip": ["2", 0], "prompt": "", "vae": ["3", 0], "image1": ["21", 0]}},
        "25": {"class_type": "FluxKontextMultiReferenceLatentMethod", "inputs": {"conditioning": ["5", 0], "reference_latents_method": "index_timestep_zero"}},
        "26": {"class_type": "FluxKontextMultiReferenceLatentMethod", "inputs": {"conditioning": ["6", 0], "reference_latents_method": "index_timestep_zero"}},
        "22": {"class_type": "VAEEncode", "inputs": {"pixels": ["21", 0], "vae": ["3", 0]}},
        "8": {"class_type": "KSampler", "inputs": {
            "model": ["17", 0], "positive": ["25", 0], "negative": ["26", 0], "latent_image": ["22", 0],
            "seed": seed, "steps": steps, "cfg": 1.0 if fast else 4.0, "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0}},
        "9": {"class_type": "VAEDecode", "inputs": {"samples": ["8", 0], "vae": ["3", 0]}},
        "10": {"class_type": "SaveImage", "inputs": {"images": ["9", 0], "filename_prefix": "morpheus"}},
    }


SDXL_NEGATIVE ="lowres, blurry, out of focus, deformed, bad anatomy, bad hands, extra limbs, mutated, watermark, text, logo, signature"

# A model is usable when all its files are present under ComfyUI/models. Entries without a
# workflow are listed so the UI can show what could be added, but cannot be selected yet.
# Every workflow ends in node "10" (SaveImage), which generate() reads the result from.
MODELS = {
    "flux2-klein-4b": {
        "category": "realism",
        "family": "FLUX.2",
        "label": "FLUX.2 [klein] 4B",
        "note": "Balanced, Apache 2.0",
        "files": ["diffusion_models/flux-2-klein-4b.safetensors", "text_encoders/qwen_3_4b.safetensors", "vae/flux2-vae.safetensors"],
        "steps": 4,
        "workflow": flux2_klein_workflow,
    },
    # civitai.com/models/1277670 v5.0 (Illustrious/NoobAI/RouWei finetune); author: Euler a, cfg 3-5, 25-30 steps,
    # "nsfw" in the negative for safe pictures
    "janku-v5": {
        "category": "manga",
        "family": "SDXL",
        "label": "JANKU v5.0 (SDXL)",
        "note": "Polished modern anime, Danbooru tags, artist styles via \"by name\"",
        "files": ["checkpoints/JANKUTrainedChenkinNoobai_v50.safetensors"],
        "steps": 30,
        "manual_only": True,  # the chat doesn't offer it
        "workflow": sdxl_workflow("JANKUTrainedChenkinNoobai_v50.safetensors", "euler_ancestral", "normal", 5.0,
                                  "nsfw, worst quality, low quality, " + SDXL_NEGATIVE,
                                  prefix="masterpiece, best quality, absurdres, "),
    },
    # civitai.com/models/1025051 Illustrij v21 (Illustrious merge, VAE baked in); the author's v20 settings: Euler a, 30 steps,
    # cfg 7, their quality tags. File needs a Civitai login to download.
    # civitai.com/models/4384 DreamShaper 8, SD 1.5: trained at 512 px, so "pixels" renders the picked format at about
    # 0.4 MP (1024 px would double bodies and faces); DPM++ 2M Karras, cfg 7
    # civitai.com/models/376130 Nova Anime XL IL v19.0 (Illustrious: NoobAI + Illustrious 2.0 + ChenkinNoob merge);
    # the author's Illustrious settings: Euler a, cfg 4-6, 20-30 steps, their quality tags and negative
    # Meina V12, SD 1.5 anime; author: DPM++ 2M Karras 20-60 steps, cfg 4-9, CLIP skip 2, 512x768. Their hires.fix isn't
    # available here, so this uses their negative for going without it
    # RealCartoon3D V18, SD 1.5 3D cartoon; author: Euler a, VAE baked in, 512x768 or 512x904. Author names no steps or cfg, so
    # 30 and 7 are the usual SD 1.5 values. Their easynegative and badhandv4 embeddings aren't installed and are left out
    # CetusMix Coda 1, SD 1.5 anime; author: DPM++ 2M Karras 20+ steps, cfg 4-8, CLIP skip 2. Their Pastel VAE, hires.fix and
    # bad_prompt_v2 embedding aren't available, so this uses the baked VAE and spells out that embedding's kind of negative
    # Hassaku XL V3.4, Illustrious line, Fair AI Public License 1.0-SD; author: Euler a, cfg 6, 832x1216 most recommended, "signature"
    # in the negative. Tag order: number of characters, character, the rest. No metadata or franchise tags. Author names no steps
    # HC Tai Pony v1.1, an SDXL Pony merge with its VAE baked in (header: hardcore_hentai_pony_v1.1). Author's text is for SD 1.5
    # sizes (512x768), which don't suit SDXL, so sizes, score tags and CLIP skip 2 follow Pony. From the author: DPM++ 2M Karras, 25-50 steps,
    # cfg 7, Danbooru tags or sentences, tag only what is visible, generic negative
    # civitai.com/models/4468 Counterfeit V3.0, SD 1.5 anime; natural language or tags, CLIP skip 2 like the NovelAI-era
    # anime models, DPM++ 2M Karras, cfg 7; small native size like the other SD 1.5 models
    # civitai.com/models/15003 CyberRealistic Final, SD 1.5 photoreal; author: DPM++ 2M Karras, 30 steps, cfg 5, 512x768
    # civitai.com/models/372465 Pony Realism v2.2 (Pony finetune, photoreal); author: DPM++ SDE / Euler a, 30+ steps,
    # cfg 6-7, CLIP skip 2, score_9/8_up/7_up before, score_4/5/6 in the negative, "female"/"male" over "woman"/"man"
    # civitai.com/models/257749 V6 "start with this one"; score tags lead the prompt, CLIP skip 2, cfg 7, 25 steps
}


LORAS = {
    # Trained in the Yumeko spike: 31 JANKU pictures, 2000 steps, UNet only. "trigger" goes in front of the prompt while it is on
    "zzsorc-v1": {
        "label": "Gothic Sorceress",
        "note": "Trained character with moon earrings; hair behind ear shows them best",
        "file": "zzsorc_v1.safetensors",
        "model": "janku-v5",
        "strength": 1.0,
        "trigger": "zzsorc",
    },
    "qwen-lightning": {
        "label": "Lightning 4-step",
        "note": "About 10x faster; off = 40 full steps",
        "file": "Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors",
        "model": "qwen-image-edit-2511",
        "strength": 1.0,
        "default": True,
        "speed": True,
    },
    # lrzjason/Anything2Real on Hugging Face; prompt as "change the picture 1 to realistic photograph, <description>"
    "qwen-anything2real": {
        "label": "Anything2Real",
        "note": "Anime, art, cartoon → photo; prompt: change the picture 1 to realistic photograph, …",
        "file": "anything2real_2601_A_final_patched.safetensors",
        "model": "qwen-image-edit-2511",
        "strength": 0.85,
        "default": False,
    },
    # fal/Qwen-Image-Edit-2511-Multiple-Angles-LoRA; prompt as "<sks> [azimuth] [elevation] [distance]"
    "qwen-multiple-angles": {
        "label": "Multiple Angles",
        "note": "New camera angle; prompt: <sks> front-left quarter view low-angle shot medium shot",
        "file": "qwen-image-edit-2511-multiple-angles-lora.safetensors",
        "model": "qwen-image-edit-2511",
        "strength": 1.0,
        "default": False,
    },
    # fal/Qwen-Image-Edit-2511-SFW
    "qwen-sfw": {
        "label": "SFW",
        "note": "Generate SFW images",
        "file": "qwen-image-edit-2511-sfw-lora.safetensors",
        "model": "qwen-image-edit-2511",
        "strength": 1.0,
        "default": False,
    },
}


def lora_chain(graph: dict, model: list, loras: list) -> tuple[dict, list]:
    """Chain LoraLoaderModelOnly nodes (ids 40, 41, ...) after model; returns the graph and the last model output."""
    for i, k in enumerate(loras):
        graph[f"4{i}"] = {"class_type": "LoraLoaderModelOnly", "inputs": {
            "model": model, "lora_name": LORAS[k]["file"], "strength_model": LORAS[k]["strength"]}}
        model = [f"4{i}", 0]
    return graph, model


def has_loras(model: str) -> bool:
    """Whether the model's workflow takes loras (it has entries in LORAS)."""
    return any(l["model"] == model for l in LORAS.values())


def lora_installed(key: str) -> bool:
    return (COMFY_MODELS / "loras" / LORAS[key]["file"]).exists()


def lora_keys(model: str, wanted: list | None = None) -> list:
    """The LoRAs to use for model: the wanted ones (None = its defaults), installed and meant for it, in LORAS order."""
    return [k for k, l in LORAS.items() if l["model"] == model and lora_installed(k)
            and (k in wanted if wanted is not None else l.get("default"))]


# Edit models take a source image plus an instruction. Same rules as MODELS; the workflow gets the
# image's name in ComfyUI/input and an output size that follows the source's aspect ratio.
EDIT_MODELS = {
    "flux2-klein-4b-edit": {
        "family": "FLUX.2",
        "manual_note": "Edits a source picture: fast, leaves the rest alone",
        "label": "FLUX.2 [klein] 4B",
        "note": "Fast, leaves the rest of the picture alone",
        "files": MODELS["flux2-klein-4b"]["files"],
        "steps": 4,
        "workflow": flux2_klein_edit_workflow,
    },
    "qwen-image-edit-2511": {
        "family": "Qwen",
        "manual_note": "Edits a source picture: restyles, keeps the person",
        "label": "Qwen-Image-Edit 2511",
        "note": "Best at outfit and detail changes, keeps the person and style; slower",
        "files": ["unet/qwen-image-edit-2511-Q5_K_M.gguf",
                  "text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors", "vae/qwen_image_vae.safetensors"],
        "steps": 4,
        "pixel_art": True,  # keeps a pixel-art source's grid and flat colours on its own (Soulforge skips its restyle)
        "workflow": qwen_edit_workflow,
    },
}


def installed(key: str) -> bool:
    m = MODELS.get(key) or EDIT_MODELS[key]
    return m["workflow"] is not None and all((COMFY_MODELS / f).exists() for f in m["files"])


def call(path: str, data: dict | None = None) -> dict:
    req = urllib.request.Request(SERVER + path, data=json.dumps(data).encode() if data else None,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as r:
        return json.loads(r.read())


def comfy_up() -> bool:
    try:
        call("/system_stats")
        return True
    except OSError:
        return False


def watch(client: str, progress, ready: threading.Event, done: threading.Event) -> None:
    """Follow one client's ComfyUI websocket: sampler steps as progress(step=, total=), and the live
    preview frames (JPEG, sent when ComfyUI runs with --preview-method) as progress(preview=bytes)."""
    import aiohttp  # ComfyUI's own dependency, so it is in the venv

    async def run():
        async with aiohttp.ClientSession() as http, http.ws_connect(f"{SERVER.replace('http', 'ws')}/ws?clientId={client}") as ws:
            ready.set()
            while not done.is_set():
                try:
                    msg = await ws.receive(timeout=0.5)
                except asyncio.TimeoutError:
                    continue
                if msg.type == aiohttp.WSMsgType.TEXT:
                    data = json.loads(msg.data)
                    if data.get("type") == "progress":
                        progress(step=data["data"]["value"], total=data["data"]["max"])
                elif msg.type == aiohttp.WSMsgType.BINARY and msg.data[:4] == b"\x00\x00\x00\x01":
                    progress(preview=msg.data[8:])  # event 1 = preview image, then 4 bytes format, then the image
                elif msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                    return
    try:
        asyncio.run(run())
    except Exception:
        pass  # progress is a nicety; the render itself is followed through /history
    finally:
        ready.set()


def generate(graph: dict, ghost: bool = False, progress=None) -> Image.Image:
    """Run a graph and return its image. Ghost runs save to ComfyUI's temp folder instead of its output
    folder, and the file is deleted again as soon as it is read. progress, if given, gets the live steps
    and preview frames (see watch)."""
    if ghost:
        graph = {**graph, "10": {"class_type": "PreviewImage", "inputs": {"images": graph["10"]["inputs"]["images"]}}}
    client, done = uuid.uuid4().hex, threading.Event()
    if progress:
        ready = threading.Event()
        threading.Thread(target=watch, args=(client, progress, ready, done), daemon=True).start()
        ready.wait(3)
    try:
        try:
            return wait(call("/prompt", {"prompt": graph, "client_id": client})["prompt_id"], ghost)
        except RuntimeError as e:
            if "has no attribute 'model_size'" not in str(e):
                raise
            # a dead model left in ComfyUI's list (see comfy_ext/morpheus_status.py): clear it, try once more
            call("/morpheus/cleanup", {"now": True})  # call() sends an empty dict as a GET
            return wait(call("/prompt", {"prompt": graph, "client_id": client})["prompt_id"], ghost)
    finally:
        done.set()


def wait(prompt_id: str, ghost: bool) -> Image.Image:
    while True:
        hist = call(f"/history/{prompt_id}").get(prompt_id)
        if hist and hist.get("status", {}).get("completed"):
            break
        if hist and hist.get("status", {}).get("status_str") == "error":
            raise RuntimeError(f"ComfyUI error: {json.dumps(hist['status'])}")
        time.sleep(0.5)
    img = hist["outputs"]["10"]["images"][0]
    query = urllib.parse.urlencode({"filename": img["filename"], "subfolder": img["subfolder"], "type": img["type"]})
    with urllib.request.urlopen(f"{SERVER}/view?{query}") as r:
        result = Image.open(BytesIO(r.read())).convert("RGB")
    if ghost:
        (COMFY_TEMP / img["subfolder"] / img["filename"]).unlink(missing_ok=True)
    return result


def pixelate(img: Image.Image, grid: int, colors: int) -> Image.Image:
    """Snap to a real pixel grid: average down, cut the palette, scale back up with hard edges."""
    w, h = img.size
    small = img.resize((grid, round(grid * h / w)), Image.Resampling.BOX)
    # Fast octree keeps small saturated areas (a green cap, blond hair) that median cut drops for background shades.
    small = small.quantize(colors=colors, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE).convert("RGB")
    return small.resize((w, h), Image.Resampling.NEAREST)


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:40] or "image"


def keep(meta: dict, final: Image.Image, raw: Image.Image, out: Path, name: str, ghost: bool) -> dict:
    """Save images and sidecar under out/, or for a ghost run hand the images back in the metadata."""
    if ghost:
        return {**meta, "pictures": {"image": final, "raw": raw}}
    out.mkdir(parents=True, exist_ok=True)
    raw.save(out / meta["raw"])
    if meta["image"] != meta["raw"]:
        final.save(out / meta["image"])
    (out / f"{name}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


def edit_size(width: int, height: int, pixels: int = 1024 * 1024) -> tuple[int, int]:
    """Keep the source's aspect ratio at about one megapixel, both sides a multiple of 16."""
    scale = (pixels / (width * height)) ** 0.5
    return max(16, round(width * scale / 16) * 16), max(16, round(height * scale / 16) * 16)


def stop_comfy() -> None:
    """Kill whatever listens on ComfyUI's port and wait until it is gone. /interrupt only acts between steps."""
    import psutil
    for c in psutil.net_connections(kind="tcp"):
        if c.laddr and c.laddr.port == 8188 and c.status == psutil.CONN_LISTEN and c.pid:
            psutil.Process(c.pid).kill()
    for _ in range(40):
        if not comfy_up():
            return
        time.sleep(0.25)
