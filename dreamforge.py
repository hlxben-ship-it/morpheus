"""Dreamforge (Glia seeds dreamforge_wsl_rework, dreamforge_muse): the chat's two models and the jobs it hands the WSL worker.

dreamforge.json names one generate model and one edit model (both from image_models.json, rendered by the WSL warm worker's
own loops, no ComfyUI). The chat has no LoRA choice; a model's own default_loras (Qwen's 4-step Lightning) are a fixed part
of it. Results land in output/ with a sidecar, like every gallery picture.
"""
import json
import math
import random
import time
from pathlib import Path

from PIL import Image

import image_models as im
import lora_library
import morpheus

FILE = Path(__file__).with_name("dreamforge.json")
SEED_MAX = 2 ** 32
# the chat's model keys in sidecars and the gallery (the edit key is kept from the ComfyUI days)
KEYS = {"generate": "muse-krea2", "edit": "qwen-image-edit-2511"}
LABELS = {KEYS["generate"]: "Muse V4", KEYS["edit"]: "Qwen-Image-Edit 2511",
          "z-image-turbo": "Z-Image-Turbo"}  # the generate model until 2026-12-10: its pictures stay in the gallery


def config() -> dict:
    try:
        data = json.loads(FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise ValueError(f"dreamforge.json: {e}")
    for role in ("generate", "edit"):
        if not im.get(data.get(role)):
            raise ValueError(f"dreamforge.json: {role} must be a model id from image_models.json.")
    chat = data.get("chat_models")
    if not (isinstance(chat, list) and chat and all(isinstance(m, dict) and m.get("id") and m.get("label") for m in chat)):
        raise ValueError("dreamforge.json: chat_models must be a list of models with id and label.")
    return data


def chat_model(wanted=None) -> dict | None:
    """The OpenRouter model a request names, or None for the default (Sonnet on the Claude login)."""
    models = config()["chat_models"]
    if not wanted or wanted == models[0]["id"]:
        return None
    for m in models[1:]:
        if m["id"] == wanted:
            return m
    raise ValueError("This session's chat model is no longer offered. Pick another one.")


def built_in_loras(m: dict) -> list:
    """The LoRAs a model can't do without (its default_loras: Qwen's 4 steps need Lightning), as the worker takes them."""
    out = []
    for lid in m.get("default_loras") or []:
        e = lora_library.get(lid)
        path = lora_library.file_path(e) if e else None
        if not path or not path.is_file():
            raise ValueError(f"{m['label']} needs the LoRA {lid}, and its file is missing. Upload it again in Settings.")
        out.append({"path": str(path.resolve()), "strength": 1.0})
    return out


def sizes() -> list:
    """The generate model's sizes as (w, h); the first is the default."""
    return [im.wh(s) for s in im.get(config()["generate"])["sizes"]]


def fit_size(width, height) -> tuple:
    """The generate model's size for a wish: that size, else the closest shape (then area), so an old Z-Image 832x1216 stays
    portrait on Again. No usable wish: the default."""
    if not (isinstance(width, int) and isinstance(height, int) and width > 0 and height > 0):
        return sizes()[0]
    return min(sizes(), key=lambda s: (round(abs(math.log(s[0] / s[1] * height / width)), 3), abs(s[0] * s[1] - width * height)))


def generate_job(prompt: str, width: int, height: int, seed: int) -> dict:
    m = im.get(config()["generate"])
    params = {"prompt": prompt, "negative": "", "width": width, "height": height, "seed": seed, **im.defaults(m),
              "loras": built_in_loras(m)}
    if m.get("checkpoint"):  # Krea 2: which finetune
        params["checkpoint"] = m["checkpoint"]
    return {"kind": "image", "family": m["family"], "count": 1, "params": params}


def edit_job(prompt: str, source: Path, seed: int) -> dict:
    m = im.get(config()["edit"])
    with Image.open(source) as img:
        w, h = morpheus.edit_size(*img.size)
    params = {"prompt": prompt, "negative": "", "width": w, "height": h, "seed": seed, **im.defaults(m),
              "images": [str(Path(source).resolve())], "loras": built_in_loras(m)}
    return {"kind": "image", "family": m["family"], "count": 1, "params": params}


def new_seed(seed=None) -> int:
    return int(seed) if seed is not None and str(seed).strip() else random.randrange(1, SEED_MAX)


def keep(role: str, prompt: str, file: Path, seed: int, seconds, ghost: bool, source_ref=None) -> dict:
    """The worker's PNG as a gallery picture (output/ + sidecar), or for ghost mode held in memory only."""
    img = Image.open(file).convert("RGB")
    key = KEYS[role]
    name = f"{time.strftime('%Y%m%d-%H%M%S')}_{key}_{morpheus.slug(prompt)[:30]}_{seed}"
    meta = {"image": f"{name}_raw.png", "raw": f"{name}_raw.png", "prompt": prompt, "style": "none", "model": key,
            "width": img.width, "height": img.height, "seed": seed, "seconds": seconds,
            "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    if role == "edit":
        meta["source"] = source_ref
    try:
        return morpheus.keep(meta, img, img, morpheus.OUTPUT, name, ghost)
    finally:
        Path(file).unlink(missing_ok=True)
