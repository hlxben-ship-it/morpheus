"""Hyperlike (🚀): the user's "perfect prompt" button in Dreamforge Training and Mansion Auto Mode. Each press appends the
picture's full recipe (prompt, LoRAs, seed, size, model, moods) to one running file, models/hyperlike.jsonl, and copies the picture
to models/hyperlike/<id>.png (the row's "id" and "image" name it), for a later
"pick one of my perfect prompts" (Glia seed perfect_prompts). Append-only; a picture is logged once."""
from __future__ import annotations

import json
import random
import shutil
import threading
import time
from pathlib import Path

import mansion
import training

FILE = Path(__file__).with_name("models") / "hyperlike.jsonl"
PICS = FILE.with_suffix("")  # models/hyperlike/<id>.png: a copy of each hyperliked picture, named by the row's id
LOCK = threading.Lock()


def rows() -> list:
    try:
        return [json.loads(l) for l in FILE.read_text(encoding="utf-8").splitlines() if l.strip()]
    except OSError:
        return []


def _from_training(req: dict) -> dict:
    r = training.load(str(req.get("id", "")))
    try:
        it = r["items"][int(req.get("i"))]
    except (TypeError, ValueError, IndexError):
        raise ValueError("No such picture.")
    if not it.get("file"):
        raise ValueError("This picture is not rendered.")
    return {"key": f"training/{it['file']}", "prompt": it["prompt"], "character": it.get("character") or "", "loras": it.get("loras") or [],
            "seed": it.get("seed"), "width": it.get("width", 1024), "height": it.get("height", 1024), "format": it.get("format", "square"), "model": training.dreamforge.KEYS["generate"], "moods": r.get("moods") or [],
            "round": r["id"], "_src": training.pic_path(it["file"])}


def _from_mansion(req: dict) -> dict:
    cid, file = str(req.get("id", "")), str(req.get("file", ""))
    meta = next((m for m in mansion.gallery(cid) if m.get("file") == file), None)
    if not meta:
        raise ValueError("This picture is not in the gallery any more.")
    keep = ("prompt", "loras", "seed", "width", "height", "model", "steps", "cfg", "sampler", "scheduler", "strength")
    out = {k: meta[k] for k in keep if k in meta}
    return {"key": f"mansion/{cid}/{file}", "character": cid, "moods": req.get("moods") or [], "keywords": req.get("keywords") or [],
            **out, "_src": mansion.folder(cid) / "gallery" / file}


def add(req: dict) -> dict:
    """POST /api/hyperlike {source: training, id, i} or {source: mansion, id, file, moods, keywords}."""
    src = req.get("source")
    row = _from_training(req) if src == "training" else _from_mansion(req) if src == "mansion" else None
    if row is None:
        raise ValueError("Unknown source.")
    with LOCK:
        have = rows()
        if any(x.get("key") == row["key"] for x in have):
            return {"added": False, "count": len(have)}
        src_pic = row.pop("_src")
        hid = time.strftime("%Y%m%d-%H%M%S") + f"-{random.randrange(16**4):04x}"
        PICS.mkdir(parents=True, exist_ok=True)
        image = ""
        if Path(src_pic).is_file():
            shutil.copyfile(src_pic, PICS / f"{hid}{Path(src_pic).suffix or '.png'}")
            image = f"hyperlike/{hid}{Path(src_pic).suffix or '.png'}"
        row = {"id": hid, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "source": src, "image": image, **row}
        FILE.parent.mkdir(parents=True, exist_ok=True)
        with FILE.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        return {"added": True, "id": hid, "image": image, "count": len(have) + 1}
