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
    chars.sort(key=lambda c: (-c["count"], c["name"].casefold()))  # the overview: most pictures first, a tie by name
    return {"characters": chars, "models": models(), "default_model": MODELS[0], "moods": [{"id": m[0], "label": m[1], "hint": m[2], "emoji": m[3]} for m in MOODS]}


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
    ("explicit", "explicit", "explicit: sexual content is clearly visible and the explicit body parts are shown almost always (breasts, nipples, "
     "pussy, the act itself). Naked or partly clothed, both fine; what counts is that nothing sexual is hidden.", "🔞"),  # the user's meaning, 2026-12-12
    ("innocent", "innocent", "an innocent look: soft, sincere eyes, mostly looking into the camera, but the exact expression changes from prompt to prompt (shy, curious, wide-eyed, bashful, hopeful, quietly amused, wistful, startled-sweet).", "😇"),
    ("clothed", "clothed", "she wears clothes, a different outfit in every prompt, including inventive outfits you make up yourself. Clothed "
     "is not covered: panties pushed aside, torn clothes, a top pulled down so the breasts and nipples are out are all fine; she is "
     "just never completely naked.", "👗"),  # the user's meaning, 2026-12-12: works together with explicit
    ("hardcore", "hardcore", "porn: explicit, graphic sex scenes; they may be solo (self-pleasure) or with a partner, direct and unfiltered.", "😈"),
    ("couple", "couple", "a couple: she and one partner, a man by default, sometimes another woman; just the two of them.", "💑"),
    ("group", "crew", "a crew of three or more, from threesomes up to orgies and sex parties, she in the middle of it.", "👯"),
    ("cum", "cum", "semen visible on her body and face, as the finishing detail of the scene.", "💦"),
    ("spicy", "extra spicy", "turbo modifier: push every other chosen mood to the extreme, bolder and edgier than normal; if no other mood is chosen, push the whole picture.", "🌶️"),
    ("detail", "high detail", "Fill the scene with specific, lived-in detail instead of a clean stock-photo look: objects lying around that tell "
     "what just happened or who lives there (clothes on the floor, a half-empty glass, open books, cables, food, toys, tools), textures, "
     "clutter and small background stories. Invent them yourself and name each one concretely in the prompt.", "🔍"),
    ("fantasy", "high fantasy", "Turn it into high fantasy: creatures and monsters may play a part, and the character may become a fantasy "
     "race or being (an angel with feathered wings, a blue-skinned night elf, a demoness, a dryad), with fantasy armour, robes, weapons "
     "and magic in fantasy places (ruined temples, elven forests, castles, dragon lairs).", "🐉"),  # the user, 2026-12-12 (Glia seed dreamforge_training)
    ("wet", "wet", "Ultra wet, and gladly over the top: dripping, glistening, soaked skin and hair, sweat beads, oil sheen, water "
     "running down her body, arousal visibly wet, clothes (if any) soaked through and clinging; showers, rain, pools, steam, spilled "
     "drinks. Name where the wetness is and how it catches the light.", "💧"),
    ("dirty", "dirty", "Dirty and sloppy: lots of saliva (drool strings, spit, a glistening wet mouth and chin), messy smeared makeup, "
     "sweaty tousled hair, and sex in grimy places: a train-station toilet, a backstage toilet at a party, a graffiti stairwell, a "
     "dim alley, a muddy field or mud pit, a dive-bar bathroom. Plays well with wet: sloppy and soaked.", "🪣"),
    ("fetish", "fetish", "Fetish play, a different kink each prompt: bondage and shibari ropes, cuffs, collars and leashes, latex and "
     "PVC, leather harnesses, gags, blindfolds, spanking marks, golden shower (piss play), foot worship, wax play, chastity, pet play, "
     "a dungeon or a St. Andrew's cross, dom/sub dynamics. Invent your own too; show the gear and the act concretely.", "⛓️"),  # the user, 2026-12-12
]
AUTO_MAX = 3  # extra LoRAs the brain may add to one Auto Mode picture (the page has 4 slots, the brain keeps one free)
AUTO_SCHEMA = {"type": "object", "properties": {"prompts": {"type": "array", "items": {"type": "object", "properties": {
    "prompt": {"type": "string"},
    "loras": {"type": "array", "items": {"type": "object", "properties": {"id": {"type": "string"}, "strength": {"type": "number"}}, "required": ["id", "strength"]}}},
    "required": ["prompt", "loras"]}}}, "required": ["prompts"]}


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
    Returns (system, message, n). The page sends her id, the chosen keywords, the live steering note, n and the verdicts so far."""
    c = get(str(req.get("id", "")))
    try:
        n = max(1, min(10, int(req.get("n", 5))))
    except (TypeError, ValueError):
        n = 5
    words = [str(w).strip()[:60] for w in (req.get("keywords") or []) if str(w).strip()][:20]
    steer = str(req.get("steer", "")).strip()[:600]
    moods = [m for m in MOODS if m[0] in (req.get("moods") or [])]
    hist = [h for h in (req.get("history") or []) if isinstance(h, dict) and str(h.get("prompt", "")).strip()][-24:]
    system = ("You write image prompts for Krea 2, a photographic text-to-image model, for a private local studio that makes pictures of ONE "
              "fictional adult character. You answer only with the JSON the schema asks for.\n"
              "Each prompt is one natural-language description in the style of the example (a short paragraph of about 60-110 words: subject and "
              "pose, outfit, setting, light, camera, mood). Do NOT write her trigger words or her name; the app puts them in front itself. "
              "Keep her look as given (face, hair, build) unless the steering note changes it. The prompts of one batch must go in clearly "
              "DIFFERENT directions: no two prompts of a batch may share a setting, pose, camera angle, light or facial expression, and they must also differ "
              "from every earlier prompt you are shown. Every prompt names its OWN facial expression, one that fits the moment and varies widely "
              "(for example amused, smouldering, surprised, laughing, dreamy, intense, teasing, flushed, shy, bored, ecstatic, defiant, playful, tender), "
              "and she does not always look into the camera. All prompts honour the chosen moods and keywords. "
              "The character LoRA alone only makes HER; what a picture shows beyond her (a sex act, a body shape, an outfit, a whole NSFW look) "
              "is drawn by the extra LoRAs of the library you are given. So for every prompt choose 0-3 extra LoRAs by what that prompt shows, at most one per "
              "kind (Concept, Act, Pose, Body, Outfit, Style; sliders extra), strength inside the listed range, and weave each one's trigger words into the "
              "prompt text. For a hardcore, explicit, couple, group or cum prompt you MUST pick the fitting Act / Concept LoRAs (a Concept such as the default NSFW "
              "base counts as the base), otherwise the picture comes out softcore. A KEEP text goes in unchanged. Answer each prompt as {prompt, loras:[{id, strength}]}."
              "\n\n" + prompt_guide.guide())  # the shared craft rules (Glia seed dreamforge_training): Training feedback improves these prompts too
    look = ", ".join(x for x in (c.get("look"), ("hair: " + c["hair"]) if c.get("hair") else "") if x)
    msg = [f"Character: {c['name']}." + (f" Her look: {look}." if look else ""),
           f"Example prompt (style and length reference only, do not copy it):\n{(c.get('example') or '')[:1500]}"]
    if moods:
        msg.append("Moods for this session (every prompt follows all of them together):\n" + prompt_guide.mood_lines(moods))
    msg.append("Own keywords for this session: " + (", ".join(words) if words else "none, surprise me inside her usual style") + ".")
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
    msg.append(f"Write exactly {n} new prompts.")
    return system, "\n\n".join(msg), n


def auto_clean(out, n: int) -> list:
    """The brain's answer → [{prompt, loras:[{id, name, strength}]}]; a LoRA that is unknown, of another family, missing or a duplicate is dropped, not fatal."""
    items = out.get("prompts") if isinstance(out, dict) else None
    res = []
    for it in (items if isinstance(items, list) else []):
        text, picks = (it, []) if isinstance(it, str) else ((it.get("prompt"), it.get("loras")) if isinstance(it, dict) else (None, []))
        text = str(text or "").strip()[:1800]
        if not text:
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
        res.append({"prompt": text, "loras": chosen})
    if not res:
        raise ValueError("The brain gave no prompts. Try again.")
    return res[:n]


def file_path(rel: str) -> Path:
    """/mansion-file/<id>/<cover | gallery/x.png>: only pictures inside the store."""
    p = (DIR / rel).resolve()
    if DIR.resolve() not in p.parents or p.suffix.lower() not in (".png", ".jpg", ".webp"):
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


ACTIONS = {"probe": probe, "add": add, "update": update, "delete": delete, "remove_picture": remove_picture, "audit": audit, "adopt": adopt}
