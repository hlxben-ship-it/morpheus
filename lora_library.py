"""Video LoRA library: one folder per model family under models/loras/video/, one index (library.json) beside them.

LoRAs are downloaded by hand and uploaded on the Settings tab (raw bytes through /api/upload, then add() with the
upload id). The family is read from the safetensors header (detect_family); when the header does not say, the user
picks it. The Playground's two LoRA slots hold library ids, not paths (Glia seed video_lora_library).
WSL reads the files over /mnt/c: LoRAs are small enough that ext4 is not needed (unlike the checkpoints).
"""
import base64
import hashlib
import json
import re
import shutil
import struct
import tempfile
import threading
import time
from pathlib import Path

import morpheus

DIR = morpheus.ROOT / "models" / "loras" / "video"
UPLOADS = Path(tempfile.gettempdir()) / "morpheus-uploads"  # where server.py's /api/upload stores raw bytes
FAMILIES = {"minimax_h3": "MiniMax H3",
            # Image Playground (Glia seed image_playground G6): one library, a family per image model kind
            "sdxl": "SDXL", "qwen_edit": "Qwen-Image-Edit", "h3_image": "H3-Image", "krea2": "Krea 2"}
# Categories (Glia seed lora_library_order): what a LoRA is for. Required on every entry.
CATEGORIES = {"concept": "Concept", "act": "Act", "pose": "Pose", "body": "Body", "outfit": "Outfit", "style": "Style", "slider": "Slider",
              "character": "Character", "tool": "Tool"}
HEADER_MAX = 64 << 20
PICTURES = {"data:image/png;base64": "png", "data:image/jpeg;base64": "jpg", "data:image/webp;base64": "webp"}
LOCK = threading.Lock()

# Header fingerprints, pinned from real files (2026-11-15): the H3 HyperFlow
# checkpoint names blocks.N.{attn.q_proj,mlp.fc1,adaln_proj}, so an H3 LoRA carries those module names.
H3 = re.compile(r"(^|[._])blocks[._]\d+[._](attn[._](q|k|v|out)_proj|mlp[._]fc[12]|adaln_proj)([._]|$)")
# kohya SDXL LoRAs name lora_unet_* / lora_te1_* / lora_te2_*; diffusers-style ones the UNet's down/up/mid blocks
SDXL = re.compile(r"^lora_unet_(input_blocks|output_blocks|middle_block|down_blocks|up_blocks|mid_block)_|^lora_te[12]_text_model|(^|[._])(down_blocks|up_blocks|mid_block)[._]\d")
# Qwen-Image(-Edit) DiT: transformer_blocks.N.{img_mod,txt_mod,img_mlp,txt_mlp,attn.add_q_proj,...}
# Krea 2 (ComfyUI / ai-toolkit names): blocks.N.attn.wq|wk|wv|wo|gate, txtfusion.*; diffusers-style (ModelScope X MuseAI): transformer.text_fusion.layerwise_blocks.N.*
KREA2 = re.compile(r"(^|[._])(txtfusion[._]|text_fusion[._]|blocks[._]\d+[._]attn[._](w[qkvo]|gate)[._])")
QWEN = re.compile(r"(^|[._])transformer_blocks[._]\d+[._](img_mod|txt_mod|img_mlp|txt_mlp|attn[._]add_[qkv]_proj)")


def index_path() -> Path:
    return DIR / "library.json"


def entries() -> list:
    try:
        data = json.loads(index_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return data.get("loras", []) if isinstance(data, dict) else []


def write_entries(items: list) -> None:
    DIR.mkdir(parents=True, exist_ok=True)
    tmp = index_path().with_suffix(".tmp")
    tmp.write_text(json.dumps({"format": 1, "loras": items}, indent=1, ensure_ascii=False), encoding="utf-8")
    tmp.replace(index_path())


def get(lora_id: str) -> dict | None:
    return next((e for e in entries() if e["id"] == lora_id), None)


def file_path(entry: dict) -> Path:
    if entry.get("linked"):  # a file another part of Morpheus owns (Yumeko's character LoRAs): used in place, never moved or deleted
        return Path(entry["linked"])
    return DIR / entry["family"] / entry["file"]


def link(key: str, family: str, path: Path, props: dict, picture: Path | None = None) -> dict:
    """Add or refresh an entry that points at a file elsewhere (key = its owner's id, e.g. "yumeko-<job>").
    Name, keywords and strengths come from the owner on every call; the picture is copied once."""
    with LOCK:
        items = entries()
        e = next((x for x in items if x.get("link_key") == key), None)
        if not e:
            e = {"id": slug(props["name"], {x["id"] for x in items}), "family": family, "file": "", "picture": None,
                 "link_key": key, "family_source": "owner", "category": "character", "agent": False, "added": time.strftime("%Y-%m-%dT%H:%M:%S"), "url": "", "info": ""}
            items.append(e)
        e.update({k: v for k, v in props.items() if k in ("name", "keywords", "info", "when", "url", "strength_min", "strength_max", "look", "hair")})
        if props.get("prompt") and not e.get("prompt"):  # a suggestion once; what the user writes in Settings stays
            e["prompt"] = props["prompt"]
        e["family"], e["linked"] = family, str(path)
        if picture and picture.is_file() and not e.get("picture"):
            (DIR / family).mkdir(parents=True, exist_ok=True)
            name = f"{e['id']}_{int(time.time())}{picture.suffix.lower()}"
            shutil.copyfile(picture, DIR / family / name)
            e["picture"] = name
        write_entries(items)
    return e


def unlink_key(key: str) -> None:
    """The owner dropped its file: the entry goes (the file was never ours)."""
    e = next((x for x in entries() if x.get("link_key") == key), None)
    if e:
        delete({"id": e["id"], "confirm": True})


def family_of_model(model_id: str) -> str | None:
    """The LoRA family a Playground model takes: by the WanGP model type it renders with."""
    from engine import jobs
    kind = jobs.MODELS.get(model_id, "")
    return next((f for f in FAMILIES if kind.startswith(f)), None)


def read_header(path: Path) -> dict:
    with open(path, "rb") as f:
        size = path.stat().st_size
        raw = f.read(8)
        if len(raw) < 8:
            raise ValueError("Not a safetensors file (too short).")
        n = struct.unpack("<Q", raw)[0]
        if n > HEADER_MAX or n + 8 > size:
            raise ValueError("Not a safetensors file (the header length does not fit).")
        try:
            header = json.loads(f.read(n))
        except ValueError:
            raise ValueError("Not a safetensors file (the header is not JSON).")
    if not isinstance(header, dict):
        raise ValueError("Not a safetensors file.")
    return header


def detect_family(keys) -> str | None:
    """minimax_h3 / sdxl / qwen_edit / krea2 from the tensor names, None when they say none or several. An H3-Image LoRA
    looks like an H3 video one (same block names): the user picks h3_image by hand."""
    hits = {f for f, rx in (("minimax_h3", H3), ("sdxl", SDXL), ("qwen_edit", QWEN), ("krea2", KREA2)) if any(rx.search(k) for k in keys)}
    return hits.pop() if len(hits) == 1 else None


def upload_file(upload_id: str) -> Path:
    path = UPLOADS / str(upload_id).strip("./\\")
    if not upload_id or not path.is_file() or path.parent != UPLOADS:
        raise ValueError("The upload is gone. Pick the file again.")
    return path


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def probe(req: dict) -> dict:
    """What the Settings form needs after the upload: the detected family and the header summary."""
    import playground
    path = upload_file(str(req.get("upload_id", "")))
    header = read_header(path)
    keys = [k for k in header if k != "__metadata__"]
    family = detect_family(keys)
    try:
        summary = playground.inspect({"path": str(path)})["summary"]
    except ValueError:
        summary = []
    return {"family": family, "bytes": path.stat().st_size, "tensors": len(keys), "summary": summary, "slider": slider_range(header)}


SLIDER_MAX = 20  # ai-toolkit sliders ship public ranges like ±15 (metadata slider_public_min / _max)


def is_slider(entry: dict | None) -> bool:
    return bool(entry) and float(entry.get("strength_min", 0)) < 0


def strength_bounds(entry: dict | None) -> tuple:
    """What a slot may set for this LoRA: a slider its ±SLIDER_MAX, any other 0…2."""
    return (-SLIDER_MAX, SLIDER_MAX) if is_slider(entry) else (0.0, 2.0)


def slider_range(header: dict):
    """The range a slider file declares (ai-toolkit / ZImageSliderTool metadata), else None."""
    md = header.get("__metadata__") or {}
    for lo_k, hi_k in (("slider_public_min", "slider_public_max"), ("slider_original_min", "slider_original_max")):
        try:
            lo, hi = float(md[lo_k]), float(md[hi_k])
        except (KeyError, TypeError, ValueError):
            continue
        if -SLIDER_MAX <= lo < 0 < hi <= SLIDER_MAX:
            return [lo, hi]
    return None


def clean_props(req: dict, old: dict | None = None) -> dict:
    old = old or {}
    name = str(req.get("name", old.get("name", ""))).strip()[:120]
    if not name:
        raise ValueError("Give the LoRA a name.")
    try:
        lo = float(req.get("strength_min", old.get("strength_min", 0.5)))
        hi = float(req.get("strength_max", old.get("strength_max", 1.0)))
    except (TypeError, ValueError):
        raise ValueError("Strength min and max must be numbers.")
    if lo < 0:  # a negative min marks a slider LoRA (less of it ← 0 → more): its slots run over its own range
        if not (-SLIDER_MAX <= lo <= hi <= SLIDER_MAX):
            raise ValueError(f"Slider range (negative min): −{SLIDER_MAX:g} ≤ min ≤ max ≤ {SLIDER_MAX:g}.")
    elif not (lo <= hi <= 2):
        raise ValueError("Strength range: 0 ≤ min ≤ max ≤ 2 (a negative min makes it a slider LoRA, up to ±20).")
    category = str(req.get("category", old.get("category", ""))).strip().lower()
    if category not in CATEGORIES:
        raise ValueError("Pick a category: " + ", ".join(CATEGORIES.values()) + ".")
    if category == "character" and not old.get("link_key"):  # character LoRAs come in through Mansion only (the user, 2026-12-10)
        raise ValueError("Character LoRAs are imported in the Mansion tab, not here.")
    url = str(req.get("url", old.get("url", ""))).strip()[:500]
    if url and not re.match(r"https?://", url):
        raise ValueError("The URL should start with http:// or https://.")
    return {"name": name, "url": url, "keywords": str(req.get("keywords", old.get("keywords", ""))).strip()[:300],
            "prompt": str(req.get("prompt", old.get("prompt", ""))).strip()[:4000],
            "prompt2": str(req.get("prompt2", old.get("prompt2", ""))).strip()[:4000],  # a second example, a different motif
            "category": category, "when": str(req.get("when", old.get("when", ""))).strip()[:300],
            "agent": bool(req.get("agent", old.get("agent", False))),
            # recipe = only the tested invariants (anatomy, limb positions), never scene / light / outfit; variants = alternative
            # angles of the same act, one per picture (Glia: a recipe must not make every picture of a LoRA look alike)
            "recipe": str(req.get("recipe", old.get("recipe", ""))).strip()[:600],
            "variants": clean_variants(req.get("variants", old.get("variants", ""))),
            "info": str(req.get("info", old.get("info", ""))).strip()[:20000],
            "strength_min": round(lo, 2), "strength_max": round(hi, 2)}


def clean_variants(v) -> list:
    """Alternative angles as a list of short strings (a list, or one string with a line per variant)."""
    items = v.splitlines() if isinstance(v, str) else (v if isinstance(v, list) else [])
    return [str(x).strip()[:300] for x in items if str(x).strip()][:5]


def slug(name: str, taken: set) -> str:
    base = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")[:40] or "lora"
    out, n = base, 1
    while out in taken:
        n += 1
        out = f"{base}_{n}"
    return out


def store_picture(entry: dict, data_url) -> None:
    """A data URL replaces the picture, "" removes it, None leaves it."""
    if data_url is None:
        return
    folder = DIR / entry["family"]
    if entry.get("picture"):
        (folder / entry["picture"]).unlink(missing_ok=True)
        entry["picture"] = None
    if data_url:
        head, _, body = str(data_url).partition(",")
        ext = PICTURES.get(head)
        if not ext or not body:
            raise ValueError("A PNG, JPEG or WebP picture, please.")
        name = f"{entry['id']}_{int(time.time())}.{ext}"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / name).write_bytes(base64.b64decode(body))
        entry["picture"] = name


def add(req: dict) -> dict:
    path = upload_file(str(req.get("upload_id", "")))
    header = read_header(path)
    detected = detect_family([k for k in header if k != "__metadata__"])
    family = str(req.get("family") or detected or "")
    if family not in FAMILIES:
        raise ValueError("The file does not say which model it is for: pick the family.")
    if detected and family != detected and not req.get("force"):
        raise ValueError(f"The header says {FAMILIES[detected]}, not {FAMILIES[family]}. Tick 'use anyway' to keep your pick.")
    props = clean_props(req)
    digest = sha256(path)
    with LOCK:
        items = entries()
        dup = next((e for e in items if e.get("sha256") == digest), None)
        if dup:
            raise ValueError(f"This file is already in the library as “{dup['name']}”.")
        entry = {"id": slug(props["name"], {e["id"] for e in items}), "family": family, **props, "file": "",
                 "original_name": str(req.get("filename", ""))[:200], "bytes": path.stat().st_size, "sha256": digest,
                 "family_source": "header" if detected == family else "user", "picture": None,
                 **({"label": str(req["label"])[:200]} if req.get("label") else {}),
                 "added": time.strftime("%Y-%m-%dT%H:%M:%S")}
        entry["file"] = entry["id"] + ".safetensors"
        (DIR / family).mkdir(parents=True, exist_ok=True)
        shutil.move(str(path), str(file_path(entry)))
        store_picture(entry, req.get("picture"))
        items.append(entry)
        write_entries(items)
    return entry


def update(req: dict) -> dict:
    with LOCK:
        items = entries()
        entry = next((e for e in items if e["id"] == req.get("id")), None)
        if not entry:
            raise ValueError("This LoRA is not in the library.")
        sug = entry.get("suggested") or {}
        if req.get("accept") and sug:  # the user took Glia's proposed name / "when": it becomes the real one
            req = {**req, **{k: sug[k] for k in ("name", "when") if sug.get(k)}}
        entry.update(clean_props(req, entry))
        if req.get("accept") or req.get("dismiss"):
            entry.pop("suggested", None)
            entry.pop("unclear", None)
        store_picture(entry, req.get("picture"))
        write_entries(items)
    return entry


def delete(req: dict) -> dict:
    """Without confirm: who uses it. With confirm: the file, picture and entry go, and the slots using it are emptied."""
    import playground
    lora_id = str(req.get("id", ""))
    entry = get(lora_id)
    if not entry:
        raise ValueError("This LoRA is not in the library.")
    used = playground.lora_users(lora_id)
    if not req.get("confirm"):
        return {"id": lora_id, "used_by": used, "confirm": True}
    with LOCK:
        items = [e for e in entries() if e["id"] != lora_id]
        if not entry.get("linked"):
            file_path(entry).unlink(missing_ok=True)
        if entry.get("picture"):
            (DIR / entry["family"] / entry["picture"]).unlink(missing_ok=True)
        write_entries(items)
    playground.clear_lora(lora_id)
    return {"ok": True, "cleared": used}


def listing() -> dict:
    migrate_categories()  # a no-op once every entry has its category
    return {"families": FAMILIES, "categories": CATEGORIES, "loras": [{**e, "path": str(file_path(e)), "missing": not file_path(e).is_file()} for e in entries()]}


def picture(lora_id: str) -> Path | None:
    entry = get(lora_id)
    if not entry or not entry.get("picture"):
        return None
    path = DIR / entry["family"] / entry["picture"]
    return path if path.is_file() else None


# ---- first sort + names that say what a LoRA is for (Glia seed lora_library_order, Grill #9 / #12) ----
PREFIXES = {"act": "act", "solo": "act", "body": "body", "slider": "slider", "look": "style"}
BY_NAME = {  # entries without a prefix, sorted by Glia 2026-12-10; the user corrects in the LoRAs tab
    "cowgirl position ref2v": "act", "squirting": "act", "fingering": "act", "minimaxh3 fingering 000002000": "act",
    "breastplayjiggle h3 v2": "act", "hmcumshot v2": "act", "messyblowjob v1 h3": "act", "onahole": "act",
    "hmpussyv2": "body", "penis": "body", "boob size increase h3 v1": "body", "futanaripenis ver2 krea2": "body",
    "real pussy": "body", "novarchi naturalbreasts": "body", "pussy anus": "body",
    "mysticxxx fl2va mmh3 v5": "concept", "mysticxxx ref2va mmh3 v5": "concept", "mysticxxx krea2 v4": "concept",
    "minimax h3 unlocked v3": "concept", "generic nsfw": "concept", "all included nsfw": "concept",
    "hmnsfw extreme realism": "concept", "snofs krea v1 6": "concept",
    "krea 2 identity edit v2": "tool", "krea 2 general edit v2": "tool", "girls anime to realism": "tool",
    "qwen lightning 4step": "tool", "multiple angles lora": "tool", "unblur upscale 20": "tool", "anything2real": "tool",
}
RENAMES = {  # proposed plain-use names (shown as "Suggested" until the user accepts)
    "mysticxxx fl2va mmh3 v5": "MysticXXX · video from first + last frame",
    "mysticxxx ref2va mmh3 v5": "MysticXXX · video from a reference picture",
    "mysticxxx krea2 v4": "MysticXXX · general NSFW base",
    "cowgirl position ref2v": "Cowgirl (video from a reference)",
    "hmnsfw extreme realism": "Extreme-realism NSFW look",
    "hmpussyv2": "Pussy detail", "penis": "Penis detail", "hmcumshot v2": "Cumshot",
    "unblur upscale 20": "Unblur + upscale (edit)",
}
UNCLEAR = {"snofs krea v1 6"}  # the label says nothing about its use: flagged "?" until its model page is read
_PREFIX = re.compile(r"^(act|solo|body|slider|look):\s*(.+)$", re.I)


def first_sentence(text: str, limit: int = 200) -> str:
    text = re.sub(r"\s+", " ", str(text or "")).strip()
    m = re.match(r"(.+?[.!?])(\s|$)", text)
    return (m.group(1) if m else text)[:limit].strip()


def migrate_categories() -> int:
    """Give every entry without a category one, once: by name prefix, else by the table above. A prefix is stripped from the
    name (the old name stays as `label`), a proposal for a plainer name / "when" goes into `suggested`. library.json is
    copied first. Returns how many entries changed."""
    items = entries()
    todo = [e for e in items if not e.get("category")]
    if not todo:
        return 0
    shutil.copyfile(index_path(), index_path().with_name(f"library.json.bak-{time.strftime('%Y%m%d-%H%M%S')}"))
    for e in todo:
        old = e["name"]
        m = _PREFIX.match(old)
        key = (m.group(2) if m else old).strip().lower()
        cat = PREFIXES[m.group(1).lower()] if m else BY_NAME.get(key) or ("character" if e.get("link_key") else None)
        if not cat:
            cat = "slider" if is_slider(e) else "concept"  # nothing known: sliders by range, else the broadest bucket (user moves it)
        e["category"] = cat
        e.setdefault("label", old)
        if m:
            e["name"] = m.group(2).strip()
        e["agent"] = bool(e.get("agent")) or (e["family"] == "krea2" and cat not in ("character", "tool")) or (
            e["family"] == "qwen_edit" and cat == "tool" and "lightning" not in (str(e.get("linked", "")) + old).lower())
        sug = {}
        if RENAMES.get(key):
            sug["name"] = RENAMES[key]
        when = first_sentence(e.get("info"))
        if when and not e.get("when"):
            sug["when"] = when
        if sug:
            e["suggested"] = sug
        if key in UNCLEAR:
            e["unclear"] = True
    write_entries(items)
    return len(todo)


# ---- Dreamforge's search before every prompt (seed lora_library_order, Grill #8) ----
AGENT_MAX = 3      # LoRAs per picture, at most one per category; sliders do not count against it
SLIDER_EXTRA = 2
STOP = set("a an and the of in on at to with for from her his she he it is are was were be this that these those into over under "
           "picture image photo make made draw show shows some very more less add give want like please".split())


def tokens(text: str) -> set:
    return {t for t in re.findall(r"[a-z0-9äöüß]+", str(text or "").lower()) if len(t) >= 3 and t not in STOP}


def names_person(entry: dict, low: str) -> bool:
    """A Character entry is offered only when the wish names her: the whole name, or its first word (4+ letters), as a word."""
    name = str(entry.get("name", "")).lower().strip()
    first = re.split(r"\W+", name)[0]
    hit = lambda w: bool(w) and re.search(r"(?<![a-z0-9äöüß])" + re.escape(w) + r"(?![a-z0-9äöüß])", low)
    return hit(name) or (len(first) >= 4 and hit(first))


def candidates(wish: str, family: str, limit: int = 6) -> list:
    """Entries the agent may use for this wish: family matches, switched on for the agent, file present. A person (Character) the
    wish names always gets a place, first; Concept LoRAs get up to 2 places (only the agent can tell whether the wish is the topic
    they cover); the rest are ranked by trigger word in the wish (strongest), then name / when / keywords, then info."""
    want, low = tokens(wish), str(wish or "").lower()
    scored, concept, people = [], [], []
    for e in entries():
        if e.get("family") != family or not e.get("agent") or not file_path(e).is_file():
            continue
        if e.get("category") == "character":
            if names_person(e, low):
                people.append(e)
            continue  # 36 characters must never crowd the list when nobody is named
        trig = [k.strip().lower() for k in re.split(r"[,;\n]", e.get("keywords", "")) if len(k.strip()) >= 3]
        score = sum(10 for k in trig if k in low)
        score += 2 * len(want & (tokens(e["name"]) | tokens(e.get("when")) | tokens(e.get("keywords"))))
        score += len(want & tokens(e.get("info")))
        (concept if e.get("category") == "concept" else scored).append((score, e["name"], e))
    scored.sort(key=lambda x: (-x[0], x[1]))
    concept.sort(key=lambda x: (-x[0], x[1]))
    people = people[:2]
    room = max(limit - len(people) - min(len(concept), 2), 1)
    return people + [e for s_, _, e in scored if s_ > 0][:room] + [e for _, _, e in concept[:2]]


def pick_valid(picks, family: str, limit: int = AGENT_MAX) -> list:
    """What the agent asked for, made safe: known, right family, on for the agent, file there, one per category (sliders extra),
    at most limit (AGENT_MAX unless the caller says), strength inside the entry's own range. Returns [{id, name, category, path, strength}]."""
    out, seen, plain, sliders = [], set(), 0, 0
    for p in picks if isinstance(picks, list) else []:
        if isinstance(p, str):  # the chat schema carries a pick as "id:strength" (strict providers take only flat strings)
            pid, _, st = p.strip().partition(":")
            p = {"id": pid.strip(), **({"strength": st.strip()} if st.strip() else {})}
        e = get(str((p or {}).get("id", ""))) if isinstance(p, dict) else None
        if not e or e["id"] in seen or e.get("family") != family or not e.get("agent") or not file_path(e).is_file():
            continue
        slider = e.get("category") == "slider"
        if slider:
            if sliders >= SLIDER_EXTRA:
                continue
        elif plain >= limit or any(o["category"] == e.get("category") for o in out if o["category"] != "slider"):
            continue
        try:
            strength = float(p.get("strength", e.get("strength_max", 1.0)))
        except (TypeError, ValueError):
            strength = float(e.get("strength_max", 1.0))
        lo, hi = float(e.get("strength_min", 0.0)), float(e.get("strength_max", 1.0))
        out.append({"id": e["id"], "name": e["name"], "category": e.get("category", ""), "path": str(file_path(e).resolve()),
                    "strength": round(min(max(strength, lo), hi), 2)})
        seen.add(e["id"])
        sliders += slider
        plain += not slider
    return out


def look_text(e: dict) -> str:
    """A Mansion character's short description and default hair (what she looks like beyond what the LoRA carries), for the agent's line."""
    return ((f' | her look (write it into the prompt): {e["look"]}' if e.get("look") else "")
            + (f' | her default hair (use it unless the wish names another hairstyle or colour): {e["hair"]}' if e.get("hair") else ""))


def catalogue(family: str, skip: set) -> list:
    """The rest of the family's library as compact lines (id | kind | name | trigger words | when | range), so the agent can pick by
    what the user means, not only by words the wish happens to share with an entry. Same switches as candidates()."""
    lines = []
    for e in sorted(entries(), key=lambda x: (x.get("category", ""), x.get("name", ""))):
        if e.get("family") != family or not e.get("agent") or e["id"] in skip or not file_path(e).is_file():
            continue
        lines.append(f'- id={e["id"]} | {CATEGORIES.get(e.get("category"), "")} | {e["name"]}'
                     + (f' | trigger words: {first_sentence(e["keywords"], 90)}' if e.get("keywords") else "")
                     + (f' | when: {first_sentence(e["when"], 110)}' if e.get("when") else "") + look_text(e)
                     + f' | strength {e.get("strength_min")}..{e.get("strength_max")}')
    return lines


def prompt_block(wish: str, families: dict, sticky: tuple = ()) -> str:
    """The text that goes into the chat turn: per action ("generate" / "edit"), the best matches for this wish first, then the
    whole rest of the library; "" when the family has nothing. sticky: ids of Character entries the conversation is already
    about (the last picture's), offered like a named one so "she", "her again" keep her."""
    parts = []
    for action, family in families.items():
        best = candidates(wish, family)
        for cid in sticky:
            e = get(cid)
            if e and e.get("family") == family and e.get("agent") and file_path(e).is_file() and e not in best:
                best.insert(0, e)
        lines = []
        for e in best:
            lo, hi = e.get("strength_min"), e.get("strength_max")
            lines.append(f'- id={e["id"]} | {CATEGORIES.get(e.get("category"), "")} | {e["name"]}'
                         + (f' | trigger words: {e["keywords"]}' if e.get("keywords") else "")
                         + (f' | when: {e["when"]}' if e.get("when") else "") + look_text(e) + f" | strength {lo}..{hi}"
                         + (f' | KEEP (tested, always include): {e["recipe"]}' if e.get("recipe") else "")
                         + (f' | angle variants (pick ONE per picture, rotate): {" / ".join(e["variants"])}' if e.get("variants") else ""))
        rest = catalogue(family, {e["id"] for e in best})
        if lines or rest:
            parts.append(f'For action "{action}":\n' + ("Best matches for this wish:\n" + "\n".join(lines) + "\n" if lines else "")
                         + ("The rest of the library:\n" + "\n".join(rest) if rest else ""))
    if not parts:
        return ""
    return ("[Your LoRA library. Choose from the whole list by what the user MEANS, not by the words they happen to use: read the "
            "\"when\" lines and pick what makes the picture they imagine better. Several fit together: at most 3, at most one per kind "
            "(Concept = a whole topic as a base, Act, Pose, Body, Outfit, Style ...), sliders extra. For each one you use, weave its "
            "trigger words into your own prompt sentences and list it in \"loras\" with a strength inside its range. "
            "A Character entry is a specific person: whenever the wish names her or means her (also \"she\", \"her again\"), you MUST "
            "use it, write her trigger words into the prompt and do not invent her looks (hair, face, age): the LoRA carries "
            "them. If her entry has a look text, put that description into the prompt as written; if it has default hair, give her "
            "that hairstyle and colour unless the wish names another. A KEEP text is tested wording that stops anatomy from breaking: put it in unchanged, and vary everything around it "
            "(room, light, outfit, hair, camera distance, mood) so pictures of the same LoRA do not all look alike. "
            "Use none when nothing clearly fits.]\n" + "\n".join(parts))


ACTIONS = {"probe": probe, "add": add, "update": update, "delete": delete}
