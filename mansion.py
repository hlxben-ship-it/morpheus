"""Mansion (Glia seed mansion): prebuilt Krea 2 character LoRAs as characters, with Use and a gallery per character.

Own store, apart from the LoRA library (grill #2): models/loras/mansion/<id>/ holds lora.safetensors, an optional cover
and gallery/<stem>.png + <stem>.json; index.json beside the folders lists the characters. A file is accepted only when
its header reads as Krea 2 (lora_library.detect_family). Renders run as Krea 2 text to image in the WSL warm worker,
one character per render (grill #3), Muse V4 by default, Lustify V10 by choice (grill #1); the model params are the
Image Playground's (image_models.json), so both modes stay in sync (grill #5).
"""
import base64
import json
import random
import shutil
import threading
import time
from pathlib import Path

import image_models as im
import lora_library
import morpheus

DIR = morpheus.ROOT / "models" / "loras" / "mansion"
MODELS = ("muse_krea2", "lustify_krea2")  # the first is the default
SEED_MAX = 2**31 - 1
LOCK = threading.Lock()
TEXT = {"name": 80, "example": 4000, "negative": 2000}  # "description" (Stage 1) was replaced by "source"; old entries keep theirs, unused


def index_path() -> Path:
    return DIR / "index.json"


def entries() -> list:
    try:
        return json.loads(index_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []


def write_entries(items: list) -> None:
    DIR.mkdir(parents=True, exist_ok=True)
    tmp = DIR / "index.tmp"
    tmp.write_text(json.dumps(items, indent=1, ensure_ascii=False), encoding="utf-8")
    tmp.replace(index_path())


def sync_library() -> None:
    """Every character also shows in the LoRA library as category Character (Glia seed lora_library_order), so Dreamforge's agent
    can be told "draw <name> ...". The library entry only points at lora.safetensors; name, triggers and strength come from here on
    every call, "agent" (off at first) is the user's switch in the LoRAs tab."""
    for e in entries():
        f = folder(e["id"]) / "lora.safetensors"
        if not f.is_file():
            continue
        cover = folder(e["id"]) / e["cover"] if e.get("cover") else None
        s = float(e.get("strength", 1))
        lora_library.link(f"mansion-{e['id']}", "krea2", f,
                          {"name": e["name"], "keywords": ", ".join(e.get("triggers") or []), "url": e.get("source", ""),
                           "info": "Mansion character. Use her trigger words in the prompt. Managed in the Mansion tab.",
                           "when": f"A specific person: use it whenever the wish names {e['name']} or means her; her trigger words go into the prompt.",
                           "strength_min": round(max(0.1, s - 0.2), 2), "strength_max": round(s, 2)}, cover)


def get(cid: str) -> dict:
    e = next((e for e in entries() if e["id"] == cid), None)
    if not e:
        raise ValueError("This character is gone.")
    return e


def folder(cid: str) -> Path:
    return DIR / cid


def models() -> list:
    """The two Krea 2 checkpoints with the params the Use page shows (reference-picture params left out: t2i only)."""
    out = []
    for mid in MODELS:
        m = im.get(mid)
        out.append({"id": m["id"], "label": m["label"], "sizes": m["sizes"],
                    "params": {k: v for k, v in m["params"].items() if not v.get("needs_input")}})
    return out


def clean_triggers(v) -> list:
    items = v if isinstance(v, list) else str(v or "").split(",")
    out = []
    for t in items:
        t = str(t).strip().strip(".,;").strip()[:60]  # "blunt bangs." from a model card: the dot is not part of the trigger
        if t and t not in out:
            out.append(t)
    return out[:12]


def clean_props(req: dict, old: dict | None = None) -> dict:
    old = old or {}
    p = {k: str(req.get(k, old.get(k, "")) or "").strip()[:n] for k, n in TEXT.items()}
    if not p["name"]:
        raise ValueError("Give the character a name.")
    p["source"] = str(req.get("source", old.get("source", "")) or "").strip()[:500]  # where the LoRA came from (Civitai, Hugging Face …)
    if p["source"] and not p["source"].lower().startswith(("http://", "https://")):
        raise ValueError("The source must be a link (http:// or https://).")
    p["triggers"] = clean_triggers(req.get("triggers", old.get("triggers", [])))
    try:
        p["strength"] = round(min(1.5, max(0.1, float(req.get("strength", old.get("strength", 1))))), 2)
    except (TypeError, ValueError):
        raise ValueError("Strength must be a number.")
    model = str(req.get("model", old.get("model", MODELS[0])))
    p["model"] = model if model in MODELS else MODELS[0]
    return p


def store_cover(d: Path, data_url) -> str | None:
    """A cover picture as a data URL → cover.<ext>; None when none was given."""
    if not isinstance(data_url, str) or "," not in data_url:
        return None
    head, b64 = data_url.split(",", 1)
    ext = lora_library.PICTURES.get(head)
    if not ext:
        raise ValueError("The cover must be a PNG, JPEG or WebP picture.")
    for old in d.glob("cover.*"):
        old.unlink()
    (d / f"cover.{ext}").write_bytes(base64.b64decode(b64))
    return f"cover.{ext}"


def cover_from_gallery(d: Path, file) -> str:
    """A picture of the character's own gallery → cover.png (a copy: deleting it from the gallery keeps the cover)."""
    name = Path(str(file)).name
    src = d / "gallery" / name
    if not name.endswith(".png") or not src.is_file():
        raise ValueError("This picture is gone from the gallery.")
    for old in d.glob("cover.*"):
        old.unlink()
    shutil.copyfile(src, d / "cover.png")
    return "cover.png"


def probe(req: dict) -> dict:
    """After the upload: is it a Krea 2 LoRA? The form opens only when it is."""
    path = lora_library.upload_file(str(req.get("upload_id", "")))
    family = lora_library.detect_family([k for k in lora_library.read_header(path) if k != "__metadata__"])
    return {"family": family, "ok": family == "krea2", "bytes": path.stat().st_size}


def add(req: dict) -> dict:
    """Import: the uploaded file + the form. Refused unless the header reads as Krea 2 and the fictional box is ticked."""
    if not req.get("fictional"):
        raise ValueError("Mansion takes fictional characters only: tick the box to confirm.")
    path = lora_library.upload_file(str(req.get("upload_id", "")))
    family = lora_library.detect_family([k for k in lora_library.read_header(path) if k != "__metadata__"])
    if family != "krea2":
        raise ValueError(f"This is not a Krea 2 LoRA ({lora_library.FAMILIES.get(family, 'unknown kind')}). Mansion takes Krea 2 character LoRAs only.")
    props = clean_props(req)
    with LOCK:
        items = entries()
        cid = lora_library.slug(props["name"], {e["id"] for e in items})
        d = folder(cid)
        (d / "gallery").mkdir(parents=True, exist_ok=True)
        shutil.move(str(path), d / "lora.safetensors")
        entry = {"id": cid, **props, "file": str(req.get("filename") or "lora.safetensors")[:200],
                 "cover": store_cover(d, req.get("cover")), "created": time.strftime("%Y-%m-%dT%H:%M:%S")}
        items.insert(0, entry)
        write_entries(items)
    sync_library()
    return {"character": entry}


def update(req: dict) -> dict:
    cid = str(req.get("id", ""))
    with LOCK:
        items = entries()
        n = next((i for i, e in enumerate(items) if e["id"] == cid), None)
        if n is None:
            raise ValueError("This character is gone.")
        items[n] = {**items[n], **clean_props(req, items[n])}
        if req.get("cover"):
            items[n]["cover"] = store_cover(folder(cid), req["cover"])
        elif req.get("cover_from"):
            items[n]["cover"] = cover_from_gallery(folder(cid), req["cover_from"])
        write_entries(items)
        out = items[n]
    sync_library()
    return {"character": out}


def delete(req: dict) -> dict:
    """The character goes with its LoRA file and its gallery."""
    cid = str(req.get("id", ""))
    with LOCK:
        items = entries()
        if not any(e["id"] == cid for e in items):
            raise ValueError("This character is gone.")
        write_entries([e for e in items if e["id"] != cid])
        d = folder(cid)
        if d.parent == DIR and d.is_dir():
            shutil.rmtree(d)
    lora_library.unlink_key(f"mansion-{cid}")
    return {"ok": True}


def gallery(cid: str) -> list:
    g = folder(cid) / "gallery"
    out = []
    for j in sorted(g.glob("*.json"), reverse=True):
        try:
            meta = json.loads(j.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if (g / meta.get("file", "")).is_file():
            out.append(meta)
    return out


def state() -> dict:
    chars = entries()
    for c in chars:
        g = gallery(c["id"])
        c["count"], c["latest"] = len(g), g[0]["file"] if g else None
        c["lora_id"] = lib_id(c["id"])
        c["adopted"] = [m["from_file"] for m in g if m.get("from_file")]
    return {"characters": chars, "models": models(), "default_model": MODELS[0]}


def character(cid: str) -> dict:
    return {"character": get(cid), "gallery": gallery(cid)}


def full_prompt(triggers: list, prompt: str) -> str:
    """Triggers go in front unless the prompt already names them."""
    missing = [t for t in triggers if t.strip(".,;").lower() not in prompt.lower()]  # older entries may still end in a dot
    return ", ".join(missing + [prompt.strip()]) if missing else prompt.strip()


EXTRA = 3  # extra LoRA slots (3: Puls sends body + explicit + act) on top of the character's own, like Studio's: picked from the LoRA library, Krea 2 only


def extra_loras(slots) -> list:
    """The Use page's extra slots → [{id, name, strength}] for the filled ones; a wrong family, a missing file or a
    LoRA in two slots is refused (the render would otherwise run without what was picked)."""
    out = []
    for s in (slots if isinstance(slots, list) else [])[:EXTRA]:
        s = s if isinstance(s, dict) else {}
        lid = str(s.get("id", "")).strip()
        if not lid:
            continue
        e = lora_library.get(lid)
        if not e:
            raise ValueError("An extra LoRA is gone from the library: pick it again.")
        if e["family"] != "krea2":
            raise ValueError(f"{e['name']} is not a Krea 2 LoRA.")
        if not lora_library.file_path(e).is_file():
            raise ValueError(f"The file of {e['name']} is missing: upload it again in Settings.")
        if any(x["id"] == lid for x in out):
            raise ValueError(f"{e['name']} sits in two slots.")
        lo, hi = lora_library.strength_bounds(e)  # a slider LoRA its ±20, any other 0…2
        try:
            strength = round(min(hi, max(lo, float(s.get("strength", 1.0)))), 2)
        except (TypeError, ValueError):
            strength = 1.0
        out.append({"id": e["id"], "name": e["name"], "strength": strength})
    return out


def snapshot(req: dict) -> dict:
    """Everything a render uses, frozen when Render is pressed; the sidecar keeps it."""
    c = get(str(req.get("id", "")))
    model = str(req.get("model") or c.get("model") or MODELS[0])
    if model not in MODELS:
        raise ValueError("Unknown model.")
    m = im.get(model)
    prompt = str(req.get("prompt", "")).strip()
    if not prompt:
        raise ValueError("Write a prompt first.")
    size = str(req.get("size") or m["sizes"][0])
    if size not in m["sizes"]:
        size = m["sizes"][0]
    params = {}
    given = req.get("params") or {}
    for k, spec in m["params"].items():
        if spec.get("needs_input"):
            continue
        v = spec["default"] if spec.get("fixed") or k not in given else given[k]
        if "choices" in spec and v not in spec["choices"] and str(v) not in map(str, spec["choices"]):
            v = spec["default"]
        if "min" in spec:
            try:
                v = min(spec["max"], max(spec["min"], float(v)))
                v = int(v) if float(spec["default"]).is_integer() and "step" not in spec else v
            except (TypeError, ValueError):
                v = spec["default"]
        params[k] = v
    try:
        seed = int(req["seed"]) if str(req.get("seed", "")).strip() else random.randrange(1, SEED_MAX)
    except ValueError:
        raise ValueError("The seed must be a number.")
    try:
        strength = round(min(1.5, max(0.1, float(req.get("strength", c["strength"])))), 2)
    except (TypeError, ValueError):
        strength = c["strength"]
    return {"character": c["id"], "model": {"id": m["id"], "label": m["label"]}, "size": size, "params": params,
            "prompt": prompt, "full_prompt": full_prompt(c["triggers"], prompt), "negative": str(req.get("negative", "")).strip(),
            "seed": seed % SEED_MAX, "strength": strength, "loras": extra_loras(req.get("loras")),
            "total_steps": int(params.get("steps", 8)) + (3 if params.get("second_pass") == "on" else 0)}


def worker_job(snap: dict) -> dict:
    """The warm worker job (engine/wsl/warm_worker.py, kind "image", family krea2): t2i with the character's LoRA."""
    m = im.get(snap["model"]["id"])
    w, h = im.wh(snap["size"])
    lora = (folder(snap["character"]) / "lora.safetensors").resolve()
    if not lora.is_file():
        raise ValueError("The LoRA file is missing: delete the character and import it again.")
    loras = [{"path": str(lora), "strength": snap["strength"]}]
    for x in snap.get("loras") or []:  # the extra slots, checked again: the library may have changed since Render
        e = lora_library.get(x["id"])
        if not e or not lora_library.file_path(e).is_file():
            raise ValueError(f"The extra LoRA {x['name']} is gone: pick it again.")
        loras.append({"path": str(lora_library.file_path(e).resolve()), "strength": x["strength"]})
    params = {"prompt": snap["full_prompt"], "negative": snap["negative"], "width": w, "height": h, "seed": snap["seed"],
              "loras": loras, **snap["params"], "images": [],
              "checkpoint": m["checkpoint"]}
    return {"kind": "image", "family": "krea2", "count": 1, "params": params}


def add_result(snap: dict, file: Path, seed=None, seconds=None) -> dict:
    """The finished picture moves into the character's gallery with its sidecar (json last)."""
    g = folder(snap["character"]) / "gallery"
    g.mkdir(parents=True, exist_ok=True)
    seed = snap["seed"] if seed is None else seed
    stem, k = f"{time.strftime('%Y%m%d_%H%M%S')}_{seed}", 1
    while (g / f"{stem}.png").exists():
        k += 1
        stem = f"{time.strftime('%Y%m%d_%H%M%S')}_{seed}_{k}"
    if file.suffix.lower() == ".png":
        shutil.move(str(file), g / f"{stem}.png")
    else:
        from PIL import Image
        Image.open(file).save(g / f"{stem}.png"); file.unlink(missing_ok=True)
    meta = {**{k: v for k, v in snap.items() if k != "total_steps"}, "seed": seed, "file": f"{stem}.png",
            "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "render_seconds": seconds}
    tmp = g / f"{stem}.tmp"
    tmp.write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    tmp.replace(g / f"{stem}.json")
    return meta


def remove_picture(req: dict) -> dict:
    g = folder(get(str(req.get("id", "")))["id"]) / "gallery"
    name = Path(str(req.get("file", ""))).name
    if not name.endswith(".png") or not (g / name).is_file():
        raise ValueError("This picture is gone.")
    (g / name).unlink()
    (g / name).with_suffix(".json").unlink(missing_ok=True)
    return {"gallery": gallery(g.parent.name)}


def lib_id(cid: str) -> str:
    """The id of a character's LoRA-library entry (what a Dreamforge sidecar's `loras` carries; the entry's link_key is mansion-<cid>)."""
    e = next((x for x in lora_library.entries() if x.get("link_key") == f"mansion-{cid}"), None)
    return e["id"] if e else ""


def adopt(req: dict) -> dict:
    """Add to Mansion (Glia seed mansion_add): copy a Dreamforge picture made with a character's LoRA into her gallery.
    The sidecar is shaped like a Mansion render's so the page shows it and "reuse settings" works; `from_file` dedupes."""
    c = get(str(req.get("character", "")))
    name = Path(str(req.get("image", ""))).name
    stem = Path(name).stem
    src, side = morpheus.OUTPUT / name, morpheus.OUTPUT / (stem.removesuffix("_raw") + ".json")  # sidecar <name>.json, pictures <name>.png / <name>_raw.png
    if not name.lower().endswith(".png") or not src.is_file() or not side.is_file():
        raise ValueError("This picture is gone.")
    try:
        h = json.loads(side.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise ValueError("This picture has no details.")
    pick = next((p for p in h.get("loras") or [] if p.get("id") == lib_id(c["id"])), None)
    if not pick:
        raise ValueError(f"This picture was not made with {c['name']}'s LoRA.")
    g = folder(c["id"]) / "gallery"
    with LOCK:
        if any(m.get("from_file") == name for m in gallery(c["id"])):
            return {"added": False, "adopted": adopted(c["id"])}
        key = str(h.get("model", "")).replace("-", "_")
        mid = key if key in MODELS else MODELS[0]
        g.mkdir(parents=True, exist_ok=True)
        seed = h.get("seed") if isinstance(h.get("seed"), int) else 0
        stem, k = f"{time.strftime('%Y%m%d_%H%M%S')}_{seed}", 1
        while (g / f"{stem}.png").exists():
            k += 1
            stem = f"{time.strftime('%Y%m%d_%H%M%S')}_{seed}_{k}"
        shutil.copyfile(src, g / f"{stem}.png")
        prompt = str(h.get("prompt", ""))
        meta = {"character": c["id"], "model": {"id": mid, "label": im.get(mid)["label"]},
                "size": f"{h.get('width')}x{h.get('height')}", "params": {}, "prompt": prompt, "full_prompt": prompt,
                "negative": "", "seed": seed, "strength": pick.get("strength", c.get("strength", 1)), "loras": [],
                "file": f"{stem}.png", "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "render_seconds": h.get("seconds"),
                "source": "dreamforge", "from_file": name}
        tmp = g / f"{stem}.tmp"
        tmp.write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
        tmp.replace(g / f"{stem}.json")
    return {"added": True, "adopted": adopted(c["id"])}


def adopted(cid: str) -> list:
    return [m["from_file"] for m in gallery(cid) if m.get("from_file")]


def file_path(rel: str) -> Path:
    """/mansion-file/<id>/<cover | gallery/x.png>: only pictures inside the store."""
    p = (DIR / rel).resolve()
    if DIR.resolve() not in p.parents or p.suffix.lower() not in (".png", ".jpg", ".webp"):
        raise ValueError("No such picture.")
    return p


ACTIONS = {"probe": probe, "add": add, "update": update, "delete": delete, "remove_picture": remove_picture, "adopt": adopt}
