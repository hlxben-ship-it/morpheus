"""Dreamforge (Glia seed dreamforge_wsl_rework): the chat's two models, its curated LoRAs, and the jobs it hands the WSL worker.

dreamforge.json names one generate model and one edit model (both from image_models.json, rendered by the WSL warm worker's
own loops, no ComfyUI) and the LoRAs the chat agent may turn on, each with a rule for when it fires. The LoRA files live in
the LoRA library (Settings); this file only picks them. Results land in output/ with a sidecar, like every gallery picture.
"""
import json
import random
import time
from pathlib import Path

from PIL import Image

import image_models as im
import lora_library
import morpheus

FILE = Path(__file__).with_name("dreamforge.json")
SEED_MAX = 2 ** 32
# the chat's model keys in sidecars and the gallery (kept from the ComfyUI days, so old pictures and new ones read alike)
KEYS = {"generate": "z-image-turbo", "edit": "qwen-image-edit-2511"}


def config() -> dict:
    try:
        data = json.loads(FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise ValueError(f"dreamforge.json: {e}")
    for role in ("generate", "edit"):
        if not im.get(data.get(role)):
            raise ValueError(f"dreamforge.json: {role} must be a model id from image_models.json.")
    for n, l in enumerate(data.get("loras") or []):
        if l.get("model") not in ("generate", "edit") or not str(l.get("lora") or "").strip():
            raise ValueError(f"dreamforge.json: loras[{n}] needs lora (a library id) and model (generate | edit).")
    return data


def loras(role: str | None = None) -> list:
    """The curated LoRAs (of one role), with their library entry: [{id, name, model, strength, always, when, path, ok}]."""
    out = []
    for l in config().get("loras") or []:
        if role and l["model"] != role:
            continue
        e = lora_library.get(l["lora"])
        path = lora_library.file_path(e) if e else None
        out.append({"id": l["lora"], "name": e["name"] if e else l["lora"], "model": l["model"],
                    "strength": float(l.get("strength", 1.0)), "always": bool(l.get("always")), "when": str(l.get("when", "")),
                    "path": str(path.resolve()) if path else "", "ok": bool(path and path.is_file())})
    return out


def picked(role: str, wanted) -> list:
    """The LoRAs one render uses: every "always" one plus those the agent named (unknown or missing files dropped)."""
    wanted = {str(w) for w in (wanted or [])}
    return [l for l in loras(role) if l["ok"] and (l["always"] or l["id"] in wanted)]


def sizes() -> list:
    """The generate model's sizes as (w, h); the first is the default."""
    return [im.wh(s) for s in im.get(config()["generate"])["sizes"]]


def prompt_section() -> str:
    """What the chat's system prompt says about the LoRAs: id, when it fires."""
    lines = []
    for role in ("generate", "edit"):
        for l in loras(role):
            if l["ok"] and not l["always"]:
                lines.append(f"- {l['id']} ({role}): {l['when']}")
    return "\n".join(lines) or "(none)"


def generate_job(prompt: str, width: int, height: int, seed: int, wanted) -> tuple[dict, list]:
    m = im.get(config()["generate"])
    used = picked("generate", wanted)
    params = {"prompt": prompt, "width": width, "height": height, "seed": seed, **im.defaults(m),
              "loras": [{"path": l["path"], "strength": l["strength"]} for l in used]}
    return {"kind": "image", "family": m["family"], "count": 1, "params": params}, used


def edit_job(prompt: str, source: Path, seed: int, wanted) -> tuple[dict, list, tuple]:
    m = im.get(config()["edit"])
    used = picked("edit", wanted)
    with Image.open(source) as img:
        w, h = morpheus.edit_size(*img.size)
    params = {"prompt": prompt, "negative": "", "width": w, "height": h, "seed": seed, **im.defaults(m),
              "images": [str(Path(source).resolve())], "loras": [{"path": l["path"], "strength": l["strength"]} for l in used]}
    return {"kind": "image", "family": m["family"], "count": 1, "params": params}, used, (w, h)


def new_seed(seed=None) -> int:
    return int(seed) if seed is not None and str(seed).strip() else random.randrange(1, SEED_MAX)


def keep(role: str, prompt: str, file: Path, seed: int, used: list, seconds, ghost: bool, source_ref=None) -> dict:
    """The worker's PNG as a gallery picture (output/ + sidecar), or for ghost mode held in memory only."""
    img = Image.open(file).convert("RGB")
    key = KEYS[role]
    name = f"{time.strftime('%Y%m%d-%H%M%S')}_{key}_{morpheus.slug(prompt)[:30]}_{seed}"
    meta = {"image": f"{name}_raw.png", "raw": f"{name}_raw.png", "prompt": prompt, "style": "none", "model": key,
            "width": img.width, "height": img.height, "seed": seed, "seconds": seconds,
            "created": time.strftime("%Y-%m-%d %H:%M:%S"), "loras": [l["id"] for l in used],
            "lora_names": [l["name"] for l in used]}
    if role == "edit":
        meta["source"] = source_ref
    try:
        return morpheus.keep(meta, img, img, morpheus.OUTPUT, name, ghost)
    finally:
        Path(file).unlink(missing_ok=True)
