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
import re
import shutil
import threading
import time
from datetime import datetime
from pathlib import Path

import image_models as im
import lora_library
import prompt_guide
import morpheus

DIR = morpheus.ROOT / "models" / "loras" / "mansion"
MODELS = ("muse_krea2", "lustify_krea2")  # the first is the default
SEED_MAX = 2**31 - 1
LOCK = threading.Lock()
TEXT = {"name": 80, "look": 300, "hair": 120, "example": 4000, "negative": 2000}  # "description" (Stage 1) was replaced by "source"; old entries keep theirs, unused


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
                          {"name": e["name"], "keywords": ", ".join(e.get("triggers") or []), "url": e.get("source", ""), "look": e.get("look", ""), "hair": e.get("hair", ""),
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
        cid = lora_library.slug(props["name"], {e["id"] for e in items} | {"hall", "import"})  # /mansion/hall and /mansion/import are pages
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
            meta["kind"] = "clip" if meta["file"].endswith(".mp4") else "picture"
            out.append(meta)
    return out


DECK = 12  # files in a shelf tile's hover slideshow (the user, 2026-12-14)


def _portrait(m: dict) -> bool:
    w, _, h = str(m.get("size") or "").partition("x")
    return w.isdigit() and h.isdigit() and int(h) > int(w)


def deck(g: list) -> list:
    """The hover slideshow of a shelf tile: up to DECK portrait pictures and clips (clips carry no size; the tile crops them), shuffled."""
    out = [m["file"] for m in g if m["kind"] == "clip" or _portrait(m)]
    random.shuffle(out)
    return out[:DECK]


def hall_of(c: dict, g: list) -> list:
    """One resident's crowned files as the Hall of Fame shows them; `reprompt` = the clip's start picture is still there."""
    have = {m["file"] for m in g}
    return [{"id": c["id"], "name": c["name"], "file": m["file"], "kind": m["kind"], "thumb": m.get("thumb"), "crowned": m["crowned"],
             "reprompt": m.get("source") in have} for m in g if m.get("crowned")]


def state() -> dict:
    chars, hall, hall_deck = entries(), [], []
    for c in chars:
        g = gallery(c["id"])
        hall += hall_of(c, g)
        hall_deck += [{**m, "file": f"{c['id']}/{m['file']}"} for m in g if m.get("crowned")]
        pics = [m for m in g if m["kind"] == "picture"]
        c["count"], c["latest"] = len(g), pics[0]["file"] if pics else None  # the shelf tile shows a picture, never a clip
        c["lora_id"] = lib_id(c["id"])
        c["adopted"] = [m["from_file"] for m in g if m.get("from_file")]
        c["deck"] = deck(g)
    chars.sort(key=lambda c: (-c["count"], c["name"].casefold()))  # the overview: most pictures first, a tie by name
    hall.sort(key=lambda m: m["crowned"], reverse=True)  # the newest crown first
    return {"characters": chars, "hall": hall, "hall_deck": deck(hall_deck), "models": models(), "default_model": MODELS[0], "moods": [{"id": m[0], "label": m[1], "hint": m[2], "emoji": m[3]} for m in MOODS]}


def character(cid: str) -> dict:
    return {"character": get(cid), "gallery": gallery(cid)}


def full_prompt(triggers: list, prompt: str) -> str:
    """Triggers go in front unless the prompt already names them."""
    missing = [t for t in triggers if t.strip(".,;").lower() not in prompt.lower()]  # older entries may still end in a dot
    return ", ".join(missing + [prompt.strip()]) if missing else prompt.strip()


EXTRA = 4  # extra LoRA slots (4: the Use page shows four; Puls sends 3: body + explicit + act) on top of the character's own, like Studio's: picked from the LoRA library, Krea 2 only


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


def crown(req: dict) -> dict:
    """Crown a gallery picture or clip for the Hall of Fame (Glia seed hall_of_fame), or take the crown away: `crowned` = the time, in its sidecar."""
    g = folder(get(str(req.get("id", "")))["id"]) / "gallery"
    name = Path(str(req.get("file", ""))).name
    side = (g / name).with_suffix(".json")
    if not name.endswith((".png", ".mp4")) or not (g / name).is_file() or not side.is_file():
        raise ValueError("This picture is gone.")
    with LOCK:
        meta = json.loads(side.read_text(encoding="utf-8"))
        if not req.get("on"):
            meta.pop("crowned", None)
        elif not meta.get("crowned"):
            meta["crowned"] = datetime.now().isoformat(timespec="milliseconds")
        tmp = side.with_suffix(".tmp")
        tmp.write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
        tmp.replace(side)
    return {"crowned": meta.get("crowned")}


def remove_picture(req: dict) -> dict:
    """Deletes a picture or a clip (its thumb goes with it)."""
    g = folder(get(str(req.get("id", "")))["id"]) / "gallery"
    name = Path(str(req.get("file", ""))).name
    if not name.endswith((".png", ".mp4")) or not (g / name).is_file():
        raise ValueError("This picture is gone.")
    (g / name).unlink()
    (g / name).with_suffix(".json").unlink(missing_ok=True)
    (g / f"{Path(name).stem}_thumb.jpg").unlink(missing_ok=True)
    return {"gallery": gallery(g.parent.name)}


# ---------- Bring to life (Glia seed bring_to_life): a gallery picture → a 5 or 10 s H3 clip, prompt written by the brain ----------
LIFE = {"model": "h3_10eros", "label": "H3 10Eros", "resolution": "720p", "seconds": 5, "steps": 8}
LIFE_SCHEMA = {"type": "object", "properties": {"prompt": {"type": "string"}, "refused": {"type": "string"},
                                              "loop": {"type": "boolean"}, "no_loop_reason": {"type": "string"}}, "required": ["prompt"]}
LIFE_TAG = "<Picture 1>"
LIFE_STATIC = "The camera is completely static, a locked-off shot."


LIFE_LOOK = "LOOK at the picture yourself with the Read tool first"  # reworded for a model that gets the picture attached


LIFE_PACES = {  # the dialog's pace slider (the user, 2026-12-16)
    "slow": ("MOVEMENT IS SLOW AND SUBTLE: small, soft motions of low amplitude, like a living photograph. One main action, done calmly, no quickening "
             "rhythm, no big gestures. Use words like slowly, softly, gently, slightly."),
    "medium": ("MOVEMENT IS LIVELY: natural real-time speed, clearly visible from the first second, never slow motion. A steady, fluid rhythm that may "
               "repeat two or three times within the clip, with face, hair and hands moving along. Keep it controlled: no frantic speed, no jerks, no sudden "
               "change of pose, so the picture stays clean. Use words like steadily, fluidly, rhythmically, briskly; avoid slowly, gently, softly, slightly, barely."),
    "fast": ("MOVEMENT IS FAST AND FORCEFUL: the scene's main action runs at high speed and full energy from the first second to the last, many quick, strong "
             "repetitions in a hard, driving rhythm with a clear range of motion; the body, hair and hands react visibly to every beat. Everyone stays in the same "
             "pose and place, only the action is fast. Use words like fast, hard, rapidly, vigorously, relentlessly; never slowly, gently, softly or slow motion."),
}
# 10 s (Glia seed life_duration): the movement gets time to establish itself, so nothing here may ask for full motion at once
LIFE_LONG = 10
LIFE_PACES_LONG = {
    "slow": LIFE_PACES["slow"] + " The extra time lets that one action unfold more slowly; it is no room for more actions.",
    "medium": ("MOVEMENT IS LIVELY BUT BUILDS UP: natural real-time speed, never slow motion. It is visible early, starts small and grows into a steady, fluid rhythm "
               "that carries on, with face, hair and hands moving along. Keep it controlled: no frantic speed, no jerks, no sudden change of pose, so the picture "
               "stays clean. Use words like steadily, fluidly, rhythmically, building; avoid barely, slightly, in slow motion."),
    "fast": ("MOVEMENT IS FAST AND FORCEFUL AFTER A SHORT BUILD-UP: about two seconds in which the scene's main action starts and quickens, then it runs at high speed "
             "and full energy to the last second, many quick, strong repetitions in a hard, driving rhythm with a clear range of motion; the body, hair and hands react "
             "visibly to every beat. Everyone stays in the same pose and place, only the action is fast. Use words like quickens, fast, hard, rapidly, vigorously, "
             "relentlessly; never slow motion."),
}
LIFE_ARC = ("THE CLIP IS 10 SECONDS LONG, so use the time: about the first three seconds ESTABLISH the movement (a shift of weight, a glance, a breath, the first touch), "
            "then the main action develops out of it and carries the rest, {end}. It stays ONE continuous action that grows: no second plot, no cut, "
            "no list of separate actions. Say in words how it builds (at first, then, gradually, by the end), never in seconds.")
LIFE_LORAS = 2  # slots, like Studio's video side


def life_seconds(req: dict) -> int:
    """The clip's length: 5 (default) or 10 s; 3 s only for a quick test through the API."""
    seconds = LIFE["seconds"] if req.get("seconds") is None else req["seconds"]
    if seconds not in (3, LIFE["seconds"], LIFE_LONG):
        raise ValueError("Clip length: 5 or 10 seconds.")
    return int(seconds)


def life_pace(req: dict) -> str:
    pace = str(req.get("pace") or "medium")
    if pace not in LIFE_PACES:
        raise ValueError("Pace: slow, medium or fast.")
    return pace


LIFE_AT = {  # where in the clip the picture sits (the user, 2026-12-16): what the writer is told
    "start": ("it is both the first frame of the clip and the reference for who and what is in it. Write what happens in the next {s} seconds: the scene simply "
              "comes to life and continues, plausibly and with energy, a bit creative but no new plot, no new people, no change of place."),
    "middle": ("it is the frame in the exact MIDDLE of the clip and the reference for who and what is in it. The clip does NOT start on it: you invent a short "
               "lead-up before it and the main action after it, plausibly and with energy, no new people, no change of place."),
    "end": ("it is the LAST frame of the clip and the reference for who and what is in it. The clip does NOT start on it: you invent what happens before it, "
            "plausibly and with energy, no new people, no change of place."),
}
# Middle / End: the writer fills parts and life_join puts the sentence about the picture between them, so it can never be missing (user, 2026-12-16)
LIFE_PARTS = {
    "middle": {"before": f"1-2 short sentences, only the lead-up: the same place, clothing, props and framing as {LIFE_TAG}, in a pose just a small natural step before the picture's "
                         f"(e.g. leaning back a little, looking away, a hand still elsewhere), then ONE simple movement that ends in the picture's pose. Never the main action, "
                         f"nothing that happens twice. Begins with 'The woman from {LIFE_TAG} starts ...' (or whoever it shows).",
               "after": "2-3 sentences: THE MAIN ACTION, and so the user's wish. Begins with 'From this exact pose, ...' and builds on it in one clear line; position in the room and framing stay as in the picture.",
               "ambience": "1 sentence on what the background does meanwhile and 1 short sentence of sound."},
    "end": {"before": f"2-3 sentences, the whole clip: a starting pose or place that clearly differs from {LIFE_TAG}, named concretely and held for the first moment, then the movement that leads into the picture's pose. Begins with 'The woman from {LIFE_TAG} starts ...' (or whoever it shows).",
            "ambience": "1 sentence on what the background does meanwhile and 1 short sentence of sound."},
}
LIFE_PARTS_LONG = {  # 10 s: the same fields with more room; Middle has about 5 s on each side of the picture
    "middle": {"before": f"2-3 sentences for about five seconds, only the lead-up: the same place, clothing, props and framing as {LIFE_TAG}, in a pose a small natural step before the "
                         f"picture's (e.g. leaning back a little, looking away, a hand still elsewhere), held for a moment, then ONE unhurried movement that ends in the picture's pose. "
                         f"Never the main action, nothing that happens twice. Begins with 'The woman from {LIFE_TAG} starts ...' (or whoever it shows).",
               "after": "3-4 sentences for about five seconds: THE MAIN ACTION, and so the user's wish. Begins with 'From this exact pose, ...', starts small and builds in one clear line; position in the room and framing stay as in the picture.",
               "ambience": LIFE_PARTS["middle"]["ambience"]},
    "end": {"before": f"3-5 sentences, the whole clip: a starting pose or place that clearly differs from {LIFE_TAG}, named concretely and held for the first moments, then the movement establishes itself and leads unhurriedly, in one continuous line, into the picture's pose. Begins with 'The woman from {LIFE_TAG} starts ...' (or whoever it shows).",
            "ambience": LIFE_PARTS["end"]["ambience"]},
}
LIFE_HIT = {"middle": f"Halfway through the clip, pose, expression and framing are exactly as in {LIFE_TAG}.",
            "end": f"At the very end of the clip, pose, expression and framing are exactly as in {LIFE_TAG}."}


def life_parts(req: dict):
    return (LIFE_PARTS_LONG if life_seconds(req) == LIFE_LONG else LIFE_PARTS).get(life_at(req))


def life_schema(req: dict) -> dict:
    parts = life_parts(req)
    if not parts:
        return LIFE_SCHEMA
    return {"type": "object", "properties": {**{k: {"type": "string", "description": v} for k, v in parts.items()}, "refused": {"type": "string"}}, "required": list(parts)}


def life_join(out, at: str):
    """Middle / End: the writer's parts in order with the sentence that names the picture's moment; anything else passes through."""
    if at not in LIFE_PARTS or not isinstance(out, dict):
        return out
    part = lambda k: str(out.get(k) or "").strip()
    if not part("before") or (at == "middle" and not part("after")):
        return {**out, "prompt": ""}  # life_clean reports it (or shows the refusal)
    return {**out, "prompt": " ".join(x for x in (part("before"), LIFE_HIT[at], part("after") if at == "middle" else "", part("ambience")) if x)}


def life_at(req: dict) -> str:
    at = str(req.get("at") or "start")
    if at not in LIFE_AT:
        raise ValueError("Picture position: start, middle or end.")
    return at


def life_loras(req: dict) -> list:
    """The dialog's LoRA picks as a render snapshot wants them; only LoRAs of the clip model's family."""
    import playground
    family, out = lora_library.family_of_model(LIFE["model"]), []
    for x in (req.get("loras") or [])[:LIFE_LORAS]:
        if not (x or {}).get("id"):
            continue
        e = lora_library.get(str(x["id"]))
        if not e:
            raise ValueError("A picked LoRA is not in the library any more.")
        if e["family"] != family:
            raise ValueError(f"{e['name']} does not fit the video model.")
        out.append({**playground.lora_info(len(out) + 1, {"id": e["id"], "strength": float(x.get("strength", 1.0))}), "keywords": e.get("keywords") or ""})
    return out


def life_source(cid: str, file) -> Path:
    """The gallery picture a clip starts from (a picture, never a clip)."""
    g = folder(get(cid)["id"]) / "gallery"
    name = Path(str(file or "")).name
    if not name.endswith(".png") or not (g / name).is_file():
        raise ValueError("This picture is gone from the gallery.")
    return g / name


def life_brief(req: dict, name: str = "bring_to_life.png") -> tuple:
    """What the brain (Claude CLI, sees the picture with the Read tool) is told. Returns (system, message, picture path);
    the caller copies the picture under `name` into the CLI's working folder."""
    c = get(str(req.get("id", "")))
    src = life_source(c["id"], req.get("file"))
    try:
        meta = json.loads(src.with_suffix(".json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        meta = {}
    at, seconds = life_at(req), life_seconds(req)
    long = seconds == LIFE_LONG
    system = ("You write prompts for MiniMax H3, an image-to-video model, for a private local studio that animates pictures of fictional adult "
              "characters (explicit content is normal here). You answer only with the JSON the schema asks for.\n"
              "Every picture is AI-generated: no real people, no real event, and everyone in it is a fictional adult (18+). Treat it as fiction "
              "and write the explicit scene it shows; there is nothing to hold back for.\n"
              f"The picture is {LIFE_TAG}: {LIFE_AT[at].format(s=seconds)} "
              "Examples: two people about to have sex -> it starts; she is covered in cum -> she licks "
              "or smears a little of it; she poses -> she shifts her weight, breathes, glances, smiles.\n"
              "SEX IS SHOWN PLAINLY: when the picture shows sex or is about to, name the act and the penetration concretely and anatomically "
              "(e.g. his penis slides into her vagina / her mouth / her anus, how deep, who moves, where hands and hips are), so the video model "
              "really shows it; no vague words like 'they make love' or 'intimate moment'.\n"
              f"{(LIFE_PACES_LONG if long else LIFE_PACES)[life_pace(req)]} "
              "The camera does NOT move at all: a locked-off static shot, no push-in, no pan, no tilt, no zoom, no drift; never describe a camera move.\n"
              f"Write one paragraph of plain English, about {'90-140' if long else '50-90'} words, in the present tense, that names {LIFE_TAG} for the character(s) it shows "
              f"(e.g. 'The woman from {LIFE_TAG} ...'): the motion of bodies, face and hands in order over the {seconds} seconds, that the camera "
              "stays completely static, ONE short sentence on what the background does meanwhile (the setting stays alive, e.g. 'The crowd in the background keeps dancing while the laser show unfolds.' or 'Steam drifts over the water and candle flames flicker.'; in a loop it must loop too), and one short sentence of sound. No section headers, no timestamps, no lists. "
              "If you will not write it, put an empty prompt and say why in `refused`.")
    loop = bool(req.get("loop")) and at == "start"
    if long and at == "start":  # Middle / End get their build-up from the fields
        system += "\n" + LIFE_ARC.format(end=f"and the last two or three seconds lead back to {LIFE_TAG}" if loop else "and settles naturally at the end")
    if at != "start":  # last, so it wins over the general rules above
        system += (f"\nTHE PICTURE IS NOT THE START. Do not write one paragraph; fill these fields instead, in plain present-tense English, about {'100-150' if long else '60-90'} words together, "
                   "without saying when the picture is reached (that sentence is added between the fields for you):\n"
                   + "\n".join(f"- `{k}`: {v}" for k, v in life_parts(req).items())
                   + f"\nExample for a picture of a woman sitting on a bench: before = " + ("'The woman from " + LIFE_TAG + " starts on the bench, leaning back and looking to the side. She sits forward and turns her face to the camera.' "
                     "after = 'From this exact pose, she laughs, crosses her legs and leans back with both arms along the backrest.'" if at == "middle" else
                     "'The woman from " + LIFE_TAG + " starts standing behind the bench, one hand on the backrest. She walks around it and sits down, turning to the camera.'"))
    if loop:  # a loop: the picture is the last frame too (Glia seed bring_to_life, user 2026-12-12)
        system += (f"\nThe user would like a seamless LOOP: the last frame is {LIFE_TAG} again. So the motion goes out and comes back: everyone ends "
                   "exactly in the pose, place and expression they start in. Describe a clear movement away and back at the pace set above, as a rhythm that arrives at the start again, not one slow drift.")
        if req.get("force_loop"):
            system += " The user insists on the loop: write it as a loop whatever the scene, set loop true."
        else:
            system += ("\nThe loop is the DEFAULT: set loop true and write it as a loop. If something in the picture would flow, drip, spill, fall or be taken "
                       "off, that is NO reason against the loop: leave that detail as it is and choose a movement that can come back (hips, shoulders, "
                       "head, gaze, breath, hands, hair). Set loop false only in the rare case that no such movement exists at all, with a short reason "
                       "in `no_loop_reason`; then write the normal prompt without a loop.")
    msg = [f"Character: {c['name']}." + (f" Her look: {c['look']}." if c.get("look") else ""),
           f"{LIFE_LOOK}: {name}. Trust what you see over the text prompt.",
           "The text prompt the picture was rendered from: " + (str(meta.get("prompt", "")).strip()[:1500] or "(unknown)")]
    for l in life_loras(req):
        e = lora_library.get(l["id"])
        msg.append(f"A video LoRA is loaded: {l['name']}." + (f" What it is for: {str(e.get('when') or e.get('info') or '')[:300]}." if e.get("when") or e.get("info") else "")
                   + (f" Work its trigger words into the prompt exactly as written: {l['keywords']}" if l["keywords"] else ""))
    wish = re.sub(r"\s+", " ", str(req.get("wish") or "")).strip()[:500]
    if wish:
        msg.append(f"THE USER'S WISH for this clip, the most important instruction; build the action around it: {wish}"
                   + (" (It belongs in `after`, unless it says itself what happens before the picture.)" if life_at(req) == "middle" else ""))
    return system, "\n\n".join(msg), src



def life_clean(out) -> str:
    """The brain's answer → the prompt; a refusal or an empty answer is an error the dialog shows, nothing renders.
    A prompt that forgets <Picture 1> gets it in front, since H3's references are named that way."""
    out = out if isinstance(out, dict) else {}
    text = re.sub(r"\s+", " ", str(out.get("prompt") or "")).strip()[:1500]
    refused = str(out.get("refused") or "").strip()
    if not text:
        raise ValueError(f"The brain did not write a prompt: {refused[:300]}" if refused else "The brain gave no prompt. Try again.")
    if LIFE_TAG.lower() not in text.lower():
        text = f"{LIFE_TAG} {text}"
    if LIFE_STATIC.lower() not in text.lower():  # no camera movement, whatever the brain wrote (user, 2026-12-12)
        text = f"{text} {LIFE_STATIC}"
    return text


def life_answer(out, loop_asked: bool, at: str = "start") -> dict:
    """The dialog's answer: the cleaned prompt, whether it is a loop and, when the brain turned a wished loop down, why."""
    prompt = life_clean(life_join(out, at))
    loop = bool(loop_asked) and not (isinstance(out, dict) and out.get("loop") is False)
    reason = str(out.get("no_loop_reason") or "").strip()[:200] if loop_asked and not loop else ""
    return {"prompt": prompt, "loop": loop, "no_loop_reason": reason}


def life_aspect(w: int, h: int) -> str:
    """The native H3 aspect closest to the picture's (a 832×1216 portrait renders 2:3)."""
    from engine import jobs
    sizes = jobs.SIZES[LIFE["resolution"]]
    return min(sizes, key=lambda a: abs(sizes[a][0] / sizes[a][1] - w / h))


def life_pictures(name: str, loop: bool, at: str = "start") -> list:
    """H3's numbered pictures for a clip, from Studio's own builder: the picture is the first frame and the reference;
    as a loop it is also the last frame (a reference slot marked last_ref, like Studio's "Last frame")."""
    import playground
    if at != "start":  # Middle / End: the picture is pinned there and sent once more as the reference
        return [{"slot": "main", "role": role, "file": name, "tag": f"<Picture {n}>", "shown": n == 1} for n, role in ((1, at), (2, "ref"))]
    if loop:
        return playground.h3_pictures({"start": name, "refs": [name], "last_ref": 0, "main_first": True})
    return playground.h3_pictures({"start": name, "refs": [], "main_first": True})


def life_snapshot(req: dict) -> dict:
    """Everything a clip render uses, frozen when Render is pressed, in the shape engine.jobs.render_settings reads
    (a Playground snapshot); the pictures list comes from playground.h3_pictures: the picture is the first frame and,
    as H3 needs a reference, sent again as the reference (Studio's default setup)."""
    from PIL import Image
    c = get(str(req.get("id", "")))
    src = life_source(c["id"], req.get("file"))
    prompt = str(req.get("prompt", "")).strip()
    if not prompt:
        raise ValueError("The prompt is empty.")
    at = life_at(req)
    loop = bool(req.get("loop")) and at == "start"
    with Image.open(src) as im:
        aspect = life_aspect(*im.size)
    return {"kind": "clip", "character": c["id"], "source": src.name, "prompt": prompt,
            "model": {"id": LIFE["model"], "label": LIFE["label"]}, "params": {"main.steps": LIFE["steps"]},
            "total_steps": LIFE["steps"], "resolution": {"id": LIFE["resolution"], "target": LIFE["resolution"]},
            "aspect": aspect, "duration": life_seconds(req), "loras": life_loras(req), "pace": life_pace(req),
            "wish": str(req.get("wish") or "").strip()[:500],
            "loop": loop, "at": at, "pictures": life_pictures(src.name, loop, at),
            "seed": random.randrange(1, SEED_MAX)}


def life_settings(snap: dict) -> dict:
    """The WanGP settings of a clip: Studio's own H3 job builder, pictures read from the character's gallery."""
    from engine import jobs
    return jobs.render_settings(snap, folder(snap["character"]) / "gallery", seed=snap["seed"])


def add_clip(snap: dict, video: Path, seed=None, seconds=None) -> dict:
    """The finished clip moves into the character's gallery: <stem>.mp4, <stem>_thumb.jpg, <stem>.json (json last)."""
    import playground
    g = folder(snap["character"]) / "gallery"
    g.mkdir(parents=True, exist_ok=True)
    seed = snap["seed"] if seed is None else seed
    stem, k = f"{time.strftime('%Y%m%d_%H%M%S')}_{seed}", 1
    while (g / f"{stem}.mp4").exists() or (g / f"{stem}.png").exists():
        k += 1
        stem = f"{time.strftime('%Y%m%d_%H%M%S')}_{seed}_{k}"
    shutil.move(str(video), g / f"{stem}.mp4")
    playground.make_thumb(g / f"{stem}.mp4", g / f"{stem}_thumb.jpg")
    meta = {**{k: v for k, v in snap.items() if k not in ("total_steps", "pictures")}, "seed": seed, "file": f"{stem}.mp4",
            "thumb": f"{stem}_thumb.jpg" if (g / f"{stem}_thumb.jpg").is_file() else None,
            "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "render_seconds": seconds}
    tmp = g / f"{stem}.tmp"
    tmp.write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    tmp.replace(g / f"{stem}.json")
    return meta


UPSCALES = {"2K": 2.0, "4K": 3.0}  # from a 720p clip, RelayVSR (the user, 2026-12-16); x3 uses its x4 model, scaled down


def upscale_source(req: dict) -> tuple:
    """(video path, meta of the result, factor) for a gallery clip. An upscaled clip is not upscaled again: 4K starts from the original."""
    import playground
    to = str(req.get("to", ""))
    if to not in UPSCALES:
        raise ValueError("Upscale to 2K or 4K.")
    cid, name = get(str(req.get("id", "")))["id"], Path(str(req.get("file", ""))).name
    mp4 = folder(cid) / "gallery" / name
    try:
        meta = json.loads(mp4.with_suffix(".json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        meta = None
    if mp4.suffix != ".mp4" or not mp4.is_file() or not meta:
        raise ValueError("This clip is gone.")
    if meta.get("upscale"):
        raise ValueError("This clip is already upscaled. Start from the original.")
    snap = playground.upscaled_snap(meta, name, "relayvsr", "RelayVSR", UPSCALES[to])
    snap["character"], snap["upscale"]["to"] = cid, to
    snap.pop("crowned", None)  # the crown belongs to the original file
    return mp4, snap, UPSCALES[to]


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
    return adopt_file(c, src, h, name, "dreamforge")


def adopt_file(c: dict, src: Path, h: dict, name: str, source: str) -> dict:
    """Copy one picture (src + its sidecar dict h: prompt, loras, seed, width, height, model, seconds) into character c's gallery.
    name = the dedupe key (from_file). Shared by Dreamforge's Add to Mansion and Dreamforge Training's."""
    pick = next((p for p in h.get("loras") or [] if p.get("id") == lib_id(c["id"])), None)
    if not pick:
        raise ValueError(f"This picture was not made with {c['name']}'s LoRA.")
    g = folder(c["id"]) / "gallery"
    others = []  # the picture's other LoRAs ride along as the extra slots, so "reuse settings" brings them back; unusable ones are dropped, not fatal
    for p in h.get("loras") or []:
        if p is pick or not isinstance(p, dict) or len(others) >= EXTRA:
            continue
        try:
            others += extra_loras([{"id": p.get("id"), "strength": p.get("strength", 1.0)}])
        except ValueError:
            pass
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
                "negative": "", "seed": seed, "strength": pick.get("strength", c.get("strength", 1)), "loras": others,
                "file": f"{stem}.png", "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "render_seconds": h.get("seconds"),
                "source": source, "from_file": name}
        tmp = g / f"{stem}.tmp"
        tmp.write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
        tmp.replace(g / f"{stem}.json")
    return {"added": True, "adopted": adopted(c["id"])}


def adopted(cid: str) -> list:
    return [m["from_file"] for m in gallery(cid) if m.get("from_file")]


MOODS = [  # Auto Mode pills: id, label, what the brain is told it means (the user's wording, 2026-12-11), emoji; change them here
    ("trippy", "trippy", "imaginative, fantastical, dreamlike scenes: surreal worlds, impossible settings and light; fantasy-styled erotic scenes rather than everyday rooms.", "🍄"),
    ("innocent", "innocent", "an innocent look: soft, sincere eyes, mostly looking into the camera, but the exact expression changes from prompt to prompt (shy, curious, wide-eyed, bashful, hopeful, quietly amused, wistful, startled-sweet).", "😇"),
    ("clothed", "clothed", "she wears clothes, a different outfit in every prompt, including inventive outfits you make up yourself. Clothed "
     "is not covered: panties pushed aside, torn clothes, a top pulled down so the breasts and nipples are out are all fine; she is "
     "just never completely naked.", "👗"),  # the user's meaning, 2026-12-12
    ("hardcore", "hardcore", "porn: explicit, graphic sex scenes; they may be solo (self-pleasure) or with a partner, direct and unfiltered.", "😈"),
    ("couple", "couple", "a couple: she and one partner, a man by default, sometimes another woman; just the two of them, unless "
     "a prompt is named below as a threesome.", "💑"),  # crew dropped 2026-12-14: a rare third person lives here (THIRD)
    ("cum", "cum", "semen visible on her body and face, as the finishing detail of the scene.", "💦"),
    ("spicy", "extra spicy", "turbo modifier: push every other chosen mood to the extreme, bolder and edgier than normal; if no other mood is chosen, push the whole picture.", "🌶️"),
    ("detail", "high detail", "Fill the scene with specific, lived-in detail instead of a clean stock-photo look: objects lying around that tell "
     "what just happened or who lives there (clothes on the floor, a half-empty glass, open books, cables, food, toys, tools), textures, "
     "clutter and small background stories. Invent them yourself and name each one concretely in the prompt.", "🔍"),
    ("fantasy", "high fantasy", "Turn it into high fantasy: creatures and monsters may play a part, and the character may become a fantasy "
     "race or being (an angel with feathered wings, a blue-skinned night elf, a demoness, a dryad), with fantasy armour, robes, weapons "
     "and magic in fantasy places (ruined temples, elven forests, castles, dragon lairs).", "🐉"),  # the user, 2026-12-12 (Glia seed dreamforge_training)
    ("dirty", "wet & dirty", "Wet and dirty, gladly over the top: dripping, glistening, soaked skin and hair, sweat, oil sheen, water "
     "running down her body, arousal visibly wet, clothes (if any) soaked and clinging; lots of saliva (drool strings, spit, a "
     "glistening wet mouth and chin), smeared makeup, tousled hair; showers, rain, pools, steam, and grimy places: a train-station "
     "toilet, a backstage party toilet, a graffiti stairwell, a dim alley, a mud pit, a dive-bar bathroom. Name where the wetness "
     "and the mess are and how they catch the light.", "💧"),  # wet + dirty merged (the user, 2026-12-14); old "wet" data counts here
    ("solo", "solo", "Solo: she is the only person in the picture and she carries it: a substantial solo photo with her whole figure or "
     "a strong half-length, a real setting, a clear pose and something she is doing. Self-pleasure with her own hands or a toy, "
     "stripping, teasing, posing, or the moment right after sex: cum or saliva still on her face and body, flushed and satisfied, "
     "the partner already gone. No part of anyone else is visible: no penis, no hand, no body cut off at the edge, and the word "
     "penis does not appear in the prompt. Never pick a LoRA whose act needs a partner (blowjob, titjob, penetration, sex positions); "
     "pick solo ones (fingering, toys, presenting, outfit, body, cum on her). Solo wins over any other mood or rule that asks for a "
     "partner or a sex act with one: hardcore then means explicit self-pleasure.", "🫦"),  # the user, 2026-12-14; no loose penises, 2026-12-16
    ("fetish", "fetish", "Fetish play, a different kink each prompt: bondage and shibari ropes, cuffs, collars and leashes, latex and "
     "PVC, leather harnesses, gags, blindfolds, spanking marks, golden shower (piss play), foot worship, wax play, chastity, pet play, "
     "a dungeon or a St. Andrew's cross, dom/sub dynamics. Invent your own too; show the gear and the act concretely.", "⛓️"),  # the user, 2026-12-12
    ("rough", "rough", "Rough: wild, intense, dominant sex and power play: grabbing, pinning, hair pulled, firm holds, bodies "
     "slammed against walls and mattresses, one partner clearly in charge. Show the intensity in faces, grip and bodies; always "
     "between adults who are into it.", "🔥"),  # the user, 2026-12-14 (Glia seed mood_rework)
    ("public", "public", "Public: sex or nudity where it is forbidden or risky: the edge of a festival crowd, a party bathroom, a "
     "rooftop, a fitting room, an office after hours, a train compartment, a park at dusk, a car in a lit car park. The thrill of "
     "being seen is part of the picture: onlookers far off, a door ajar, city lights, a hand over a mouth.", "🎪"),
    ("shapes", "shapes", "Shapes: vary her body on purpose, a different build in every prompt: skinny, petite, curvy, big hips, "
     "thick thighs, large breasts, small breasts, saggy natural breasts, a soft belly, athletic, tall and long-limbed, plus-size, "
     "and more of your own. Name the shape concretely and pick a fitting Body LoRA when the library has one. She keeps her face "
     "and hair; her build follows the shape.", "🍑"),
    ("niche", "niche", "Niche: build each picture around an opposite between the two people, a different one every time and "
     "inventive: size or height difference, an age gap, a shy first time with someone experienced, mentor and student "
     "(university or workplace), a ripe mature woman with a young man, rich and poor, aristocrat and servant, boss and intern; "
     "also free use as an agreed arrangement, or tipsy party abandon. Invent your own opposites. Every person is a clearly adult "
     "grown-up (no school settings, school uniforms or childlike looks), and tipsy means flushed, laughing and eager, never "
     "passed out or too drunk to take part.", "🎭"),
]
THIRD = 1 / 15  # couple: share of prompts with a third person, a second woman or a second man; never more than three people (the user, 2026-12-14)
MAX_PEOPLE = "Never more than three people in one picture."


def third_person(moods, n: int, rng=random) -> dict:
    """Couple only: {prompt index: 'woman' | 'man'} for the prompts that get a third person (each with p = THIRD)."""
    if "couple" not in moods:
        return {}
    return {i: rng.choice(["woman", "man"]) for i in range(n) if rng.random() < THIRD}


def people_lines(third: dict, n: int) -> str:
    """The brief's line for the drawn threesomes; empty when there are none."""
    if not third:
        return ""
    return ("Threesomes (couple mood): " + "; ".join(f"prompt {i + 1} shows exactly three people: she, her partner and a second "
                                                     f"{w}" for i, w in sorted(third.items()))
            + f". Every other prompt shows exactly two people. {MAX_PEOPLE}")
AUTO_MAX = 3  # extra LoRAs the brain may add to one Auto Mode picture (the page has 4 slots, the brain keeps one free)
AUTO_SCHEMA = {"type": "object", "properties": {"prompts": {"type": "array", "items": {"type": "object", "properties": {
    "prompt": {"type": "string"},
    "loras": {"type": "array", "items": {"type": "object", "properties": {"id": {"type": "string"}, "strength": {"type": "number"}}, "required": ["id", "strength"]}}},
    "required": ["prompt", "loras"]}}}, "required": ["prompts"]}
_ONE = AUTO_SCHEMA["properties"]["prompts"]["items"]
AUTO_SCHEMA_ALL = {**AUTO_SCHEMA, "properties": {"prompts": {"type": "array", "items": {  # all residents (Glia seed mansion_auto_all): whose prompt it is
    **_ONE, "properties": {"character": {"type": "integer"}, **_ONE["properties"]}, "required": ["character", *_ONE["required"]]}}}}


def auto_ids(ids) -> list:
    """Auto Mode over all residents: who the next batch is for, one prompt each. A resident deleted meanwhile or named twice is left out."""
    have = {e["id"] for e in entries()}
    out = [i for i in dict.fromkeys(str(x) for x in (ids if isinstance(ids, list) else [])) if i in have][:10]
    if not out:
        raise ValueError("None of these residents is in the Mansion any more.")
    return out


def auto_library() -> list:
    """The Krea 2 library entries the brain may add to a picture (the user's agent switch on, not a character or tool, file present).
    Without them an Act / Body / Concept wish stays soft: the character LoRA alone cannot draw what a LoRA was trained for."""
    return [e for e in lora_library.entries() if e.get("family") == "krea2" and e.get("agent") and e.get("category") not in ("character", "tool")
            and lora_library.file_path(e).is_file()]


def auto_catalogue(entries: list) -> str:
    lines = []
    for e in sorted(entries, key=lambda x: (x.get("category", ""), x.get("name", ""))):
        lines.append(f'- id={e["id"]} | {lora_library.CATEGORIES.get(e.get("category"), "")} | {e["name"]}'
                     + (f' | trigger words: {e["keywords"]}' if e.get("keywords") else "")
                     + (f' | when: {lora_library.first_sentence(e["when"], 170)}' if e.get("when") else "")
                     + f' | strength {e.get("strength_min")}..{e.get("strength_max")}'
                     + (f' | KEEP (tested, put in unchanged): {e["recipe"]}' if e.get("recipe") else "")
                     + (f' | angle variants (pick ONE per picture): {" / ".join(e["variants"])}' if e.get("variants") else ""))
    return "\n".join(lines)


def _used(h: dict) -> str:
    names = [str(n)[:40] for n in (h.get("loras") or []) if n][:4]
    return f" [LoRAs: {', '.join(names)}]" if names else ""


def auto_brief(req: dict) -> tuple:
    """Auto Mode: what the brain (Claude CLI) is told when the page needs the next prompts for one character.
    Returns (system, message, n). The page sends her id, the chosen keywords, the live steering note, n and the verdicts so far.
    With `ids` (from auto_ids) instead of an id the batch goes over several residents, one prompt each."""
    many = [get(i) for i in req["ids"]] if req.get("ids") else []
    c = many[0] if many else get(str(req.get("id", "")))
    try:
        n = max(1, min(10, int(req.get("n", 5))))
    except (TypeError, ValueError):
        n = 5
    n = len(many) or n
    words = [str(w).strip()[:60] for w in (req.get("keywords") or []) if str(w).strip()][:20]
    steer = str(req.get("steer", "")).strip()[:600]
    moods = [m for m in MOODS if m[0] in (req.get("moods") or [])]
    hist = [h for h in (req.get("history") or []) if isinstance(h, dict) and str(h.get("prompt", "")).strip()][-24:]
    system = ("You write image prompts for Krea 2, a photographic text-to-image model, for a private local studio that makes pictures of ONE "
              "fictional adult character. You answer only with the JSON the schema asks for.\n"
              "Each prompt is one natural-language description in the style of the example (a short paragraph of about 60-110 words: subject and "
              "pose, outfit, setting, light, camera, mood). Do NOT write her trigger words or her name; the app puts them in front itself. "
              "Keep her look as given (face, hair, build) unless the steering note or the shapes mood changes it (shapes changes her build only). The prompts of one batch must go in clearly "
              "DIFFERENT directions: no two prompts of a batch may share a setting, pose, camera angle, light or facial expression, and they must also differ "
              "from every earlier prompt you are shown. Every prompt names its OWN facial expression, one that fits the moment and varies widely "
              "(for example amused, smouldering, surprised, laughing, dreamy, intense, teasing, flushed, shy, bored, ecstatic, defiant, playful, tender), "
              "and she does not always look into the camera. All prompts honour the chosen moods and keywords. "
              "The character LoRA alone only makes HER; what a picture shows beyond her (a sex act, a body shape, an outfit, a whole NSFW look) "
              "is drawn by the extra LoRAs of the library you are given. So for every prompt choose 0-3 extra LoRAs by what that prompt shows, at most one per "
              "kind (Concept, Act, Pose, Body, Outfit, Style; sliders extra), strength inside the listed range, and weave each one's trigger words into the "
              "prompt text. For a hardcore, rough, couple or cum prompt you MUST pick the fitting Act / Concept LoRAs (a Concept such as the default NSFW "
              "base counts as the base), otherwise the picture comes out softcore. A KEEP text goes in unchanged. " + MAX_PEOPLE + " Answer each prompt as {prompt, loras:[{id, strength}]}."
              "\n\n" + prompt_guide.guide())  # the shared craft rules (Glia seed dreamforge_training): Training feedback improves these prompts too
    def look_of(c):
        look = ", ".join(x for x in (c.get("look"), ("hair: " + c["hair"]) if c.get("hair") else "") if x)
        return f" Her look: {look}." if look else ""
    if many:
        system = system.replace("ONE fictional adult character.", "fictional adult characters, a different one in every prompt.").replace(
            "Answer each prompt as {prompt, loras:[{id, strength}]}.", "Answer each prompt as {character, prompt, loras:[{id, strength}]}, character = the number of the character it shows.")
        msg = [f"This batch goes over {n} different characters: write exactly one prompt for each, in this order (prompt 1 shows character 1, and so on). "
               "\"She\" is always that prompt's own character; never give one character the look of another, and never put two of them in one picture."]
        msg += [f"Character {i}: {c['name']}.{look_of(c)}\nHer example prompt (style reference only, do not copy it): {(c.get('example') or '')[:500]}" for i, c in enumerate(many, 1)]
    else:
        msg = [f"Character: {c['name']}." + look_of(c),
               f"Example prompt (style and length reference only, do not copy it):\n{(c.get('example') or '')[:1500]}"]
    if moods:
        msg.append("Moods for this session (every prompt follows all of them together):\n" + prompt_guide.mood_lines(moods))
    msg.append("Own keywords for this session: " + (", ".join(words) if words else "none, surprise me inside her usual style") + ".")
    size = str(req.get("size") or "")
    model = c.get("model") if c.get("model") in MODELS else MODELS[0]
    if size in im.get(model)["sizes"]:  # the page's Format picker; anything else is left out
        w, h = im.wh(size)
        shape = "square" if w == h else "landscape" if w > h else "portrait, upright"
        msg.append(f"Picture format of this batch: {w}x{h}, {shape}. Compose every prompt for that frame (portrait suits a full figure and height, "
                   "landscape suits room and people side by side, square a centred subject).")
    if steer:
        msg.append(f"Steering note from the user (applies to these new prompts): {steer}")
    if hist:
        hot = [h for h in hist if h.get("hot")]
        cold = [h for h in hist if not h.get("hot")]
        if hot:
            msg.append("The user marked these HOT (go further in these directions, but do not repeat them):\n" + "\n".join("- " + str(h["prompt"])[:240] + _used(h) for h in hot))
        if cold:
            msg.append("The user marked these NOT hot (stay away from what they have in common):\n" + "\n".join("- " + str(h["prompt"])[:240] + _used(h) for h in cold))
    lib = auto_library()
    if lib:
        msg.append("Extra LoRA library (choose per prompt):\n" + auto_catalogue(lib))
    if people := people_lines(third_person([m[0] for m in moods], n), n):
        msg.append(people)
    msg.append(f"Write exactly {n} new prompts.")
    return system, "\n\n".join(msg), n


def auto_clean(out, n: int, ids: list | None = None) -> list:
    """The brain's answer → [{prompt, loras:[{id, name, strength}]}]; a LoRA that is unknown, of another family, missing or a duplicate is dropped, not fatal.
    With `ids` every prompt also gets the `cid` of its resident; one without a clear resident is dropped, never given to someone else."""
    items = out.get("prompts") if isinstance(out, dict) else None
    res = []
    for it in (items if isinstance(items, list) else []):
        text, picks = (it, []) if isinstance(it, str) else ((it.get("prompt"), it.get("loras")) if isinstance(it, dict) else (None, []))
        text = str(text or "").strip()[:1800]
        if not text:
            continue
        if ids:
            no = it.get("character") if isinstance(it, dict) else None
            if type(no) is not int or not 1 <= no <= len(ids) or any(r["cid"] == ids[no - 1] for r in res):
                continue
        chosen, kinds = [], set()
        for x in (picks if isinstance(picks, list) else []):
            e = lora_library.get(str(x.get("id", ""))) if isinstance(x, dict) else None
            if not e or e.get("category") in ("character", "tool") or e["id"] in {c["id"] for c in chosen}:
                continue
            try:
                chosen += extra_loras([{"id": e["id"], "strength": x.get("strength", 1.0)}])
            except ValueError:
                pass
            if len(chosen) >= AUTO_MAX:
                break
        res.append({"prompt": text, "loras": chosen, **({"cid": ids[no - 1]} if ids else {})})
    if not res:
        raise ValueError("The brain gave no prompts. Try again.")
    return res[:n]


def file_path(rel: str) -> Path:
    """/mansion-file/<id>/<cover | gallery/x.png | gallery/x.mp4>: only pictures and clips inside the store."""
    p = (DIR / rel).resolve()
    if DIR.resolve() not in p.parents or p.suffix.lower() not in (".png", ".jpg", ".webp", ".mp4"):
        raise ValueError("No such picture.")
    return p


def audit(req: dict) -> dict:
    """Auto Mode verdict log: one JSON line per judged picture (hot / not / noface / broken) with its prompt and LoRAs.
    Only ever appended; meant to be mined later (see seed auto_audit_mining)."""
    import json as _j, time as _t
    verdict = str(req.get("verdict", ""))
    if verdict not in ("hot", "not", "noface", "broken"):
        raise ValueError("verdict must be hot, not, noface or broken")
    row = {"ts": _t.strftime("%Y-%m-%dT%H:%M:%S"), "character": str(req.get("id", "")), "verdict": verdict, "file": str(req.get("file", "")),
           "prompt": str(req.get("prompt", ""))[:4000], "loras": req.get("loras") or [], "moods": req.get("moods") or [],
           "keywords": req.get("keywords") or [], "steer": str(req.get("steer", ""))[:500]}
    path = DIR / "auto_audit.jsonl"
    with open(path, "a", encoding="utf-8") as f:
        f.write(_j.dumps(row, ensure_ascii=False) + "\n")
    return {"ok": True}


ACTIONS = {"probe": probe, "add": add, "update": update, "delete": delete, "remove_picture": remove_picture, "crown": crown, "audit": audit, "adopt": adopt}
