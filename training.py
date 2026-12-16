"""Dreamforge Training (Glia seed dreamforge_training): rounds of ~10 random pictures from moods alone, rated 0-10 with chips and
a comment, then a coach (a second, headless Claude) proposes edits to the shared prompt guide (prompt_guide.md, read by the
Dreamforge chat and Mansion Auto Mode), names LoRA suspects for tune_lora and queues probe prompts for the next round.

Everything lives in models/training/ (local, holds explicit prompts): rounds/<rid>.json, pics/<rid>/<i>.png, log.jsonl
(one line per rated picture, written when the round goes to the coach) and state.json (probes, overused motifs, decisions).
The brain, the render and the coach call are passed in, so tests run without GPU or Claude.
"""
from __future__ import annotations

import json
import random
import re
import shutil
import threading
import time
from pathlib import Path

import dreamforge
import lora_library
import mansion
import prompt_guide

DIR = Path(__file__).with_name("models") / "training"
ROUND_SIZE = 10
NO_CHARACTER = 0.2  # share of every round with no character LoRA (the user, 2026-12-12)


def no_character(n: int) -> int:
    return max(1, round(n * NO_CHARACTER)) if n >= 3 else 0
LOCK = threading.Lock()
COACHING: set = set()  # round ids a coach thread is working on; a round left "coaching" by a restart is not in it
RUNNING: set = set()  # round ids whose writer/render thread is alive; a round left "rendering" by a restart is not in it

# the rating chips, single source (id, label); "samey" also exists once per round
CHIPS = [("face_lost", "Face lost"), ("face_wrong", "Bad face"), ("expression", "Expression"), ("eyes", "Bad eyes"), ("hands", "Hands"),
         ("limbs", "Legs / limbs"), ("anatomy", "Anatomy"), ("ignored", "Prompt ignored"), ("composition", "Bad composition"),
         ("samey", "Uncreative"), ("idea", "Great idea"), ("look", "Great look")]  # labels are short for the 3-column grid; ids are what the log keeps
CHIP_IDS = {c[0] for c in CHIPS}

MOODS = mansion.MOODS  # one list for Mansion Auto Mode and Training, incl. High detail / High fantasy (2026-12-12)

BRAIN_SCHEMA = {"type": "object", "properties": {"prompts": {"type": "array", "items": {"type": "object", "properties": {
    "prompt": {"type": "string"}, "character": {"type": "string"}, "probe": {"type": "string"},
    "loras": {"type": "array", "items": {"type": "object", "properties": {"id": {"type": "string"}, "strength": {"type": "number"}},
                                         "required": ["id", "strength"]}}},
    "required": ["prompt", "character", "loras", "probe"]}}, "note": {"type": "string"}}, "required": ["prompts", "note"]}

COACH_SCHEMA = {"type": "object", "properties": {
    "summary": {"type": "string"},
    "confidence": {"type": "string", "enum": ["low", "medium", "high"]},
    "edits": {"type": "array", "items": {"type": "object", "properties": {
        "find": {"type": "string"}, "replace": {"type": "string"}, "why": {"type": "string"}}, "required": ["find", "replace", "why"]}},
    "lora_suspects": {"type": "array", "items": {"type": "object", "properties": {
        "id": {"type": "string"}, "problem": {"type": "string"}, "evidence": {"type": "string"}}, "required": ["id", "problem", "evidence"]}},
    "probes": {"type": "array", "items": {"type": "object", "properties": {
        "hypothesis": {"type": "string"}, "instruction": {"type": "string"}, "mood": {"type": "string"}},
        "required": ["hypothesis", "instruction", "mood"]}},
    "overused": {"type": "array", "items": {"type": "string"}},
    "creativity": {"type": "string"}},
    "required": ["summary", "confidence", "edits", "lora_suspects", "probes", "overused", "creativity"]}


# ---------- storage ----------

def _rpath(rid: str) -> Path:
    if not rid or not all(ch.isalnum() or ch == "-" for ch in rid):
        raise ValueError("No such round.")
    return DIR / "rounds" / f"{rid}.json"


def load(rid: str) -> dict:
    p = _rpath(rid)
    if not p.is_file():
        raise ValueError("No such round.")
    r = json.loads(p.read_text(encoding="utf-8"))
    if r["status"] in ("writing", "rendering") and rid not in RUNNING:  # cut off by a server restart: rate what is there
        r["status"] = "rate" if any(it.get("file") for it in r["items"]) else "error"
        r["error"] = r["error"] or "Interrupted (server restart)."
    if r["status"] == "coaching" and rid not in COACHING:  # nobody is at it: a restart cut the coach off
        r["error"] = r["error"] or "The coach was interrupted (server restart). Your ratings are safe: ask Morpheus again."
    for it in r["items"]:
        it["mansion_char"] = mansion_char(it)
    return r


def _save(r: dict) -> None:
    p = _rpath(r["id"])
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(p)


def state() -> dict:
    try:
        s = json.loads((DIR / "state.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        s = {}
    return {"probes": s.get("probes") or [], "overused": s.get("overused") or [], "decisions": s.get("decisions") or []}


def _save_state(s: dict) -> None:
    DIR.mkdir(parents=True, exist_ok=True)
    (DIR / "state.json").write_text(json.dumps(s, ensure_ascii=False, indent=1), encoding="utf-8")


def log_rows() -> list:
    try:
        lines = (DIR / "log.jsonl").read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    out = []
    for ln in lines:
        try:
            out.append(json.loads(ln))
        except ValueError:
            pass
    return out


def rounds() -> list:
    out = []
    for p in sorted((DIR / "rounds").glob("*.json"), reverse=True) if (DIR / "rounds").is_dir() else []:
        try:
            r = load(p.stem)
        except ValueError:
            continue
        scores = [it["score"] for it in r["items"] if isinstance(it.get("score"), int)]
        out.append({"id": r["id"], "created": r["created"], "status": r["status"], "failed": bool(r["error"]), "moods": r["moods"], "style": r.get("style"), "version": r["version"],
                    "n": len(r["items"]), "avg": round(sum(scores) / len(scores), 1) if scores else None})
    return out


def version_scores() -> list:
    """Average score per guide version: did the brain get better?"""
    by = {}
    for row in log_rows():
        if isinstance(row.get("score"), int):
            by.setdefault(row.get("version", 1), []).append(row["score"])
    return [{"version": v, "n": len(s), "avg": round(sum(s) / len(s), 2)} for v, s in sorted(by.items())]


RETIRED = {"explicit": "(retired) explicit", "group": "(retired) crew"}  # mood ids dropped 2026-12-14; old log rows keep them


def mood_scores() -> list:
    """Average score per mood and guide version: did an edit help THIS mood? (A round counts for every mood it had; none = "none".)"""
    by = {}
    for row in log_rows():
        if isinstance(row.get("score"), int):
            for m in dict.fromkeys(ALIASES.get(m, m) for m in row.get("moods") or ["none"]):
                by.setdefault(m, {}).setdefault(row.get("version", 1), []).append(row["score"])
    label = {m[0]: f"{m[3]} {m[1]}" for m in MOODS} | {"none": "no mood"} | RETIRED
    return [{"mood": m, "label": label.get(m, m), "n": sum(len(x) for x in v.values()),
             "avg": round(sum(sum(x) for x in v.values()) / sum(len(x) for x in v.values()), 1),
             "versions": [{"version": k, "n": len(x), "avg": round(sum(x) / len(x), 1)} for k, x in sorted(v.items())]}
            for m, v in sorted(by.items(), key=lambda kv: -sum(len(x) for x in kv[1].values()))]


FORMATS = {"square": (1024, 1024), "portrait": (1024, 1536), "wide": (1344, 768)}  # random per picture (the user, 2026-12-12); portrait = Mansion's
FORMAT_LABEL = {"square": "square 1:1", "portrait": "portrait 2:3, upright", "wide": "wide 16:9, landscape"}


def formats(n: int) -> list:
    """n formats, evenly spread over the three and shuffled."""
    keys = list(FORMATS)
    out = [keys[i % 3] for i in range(n)]
    random.shuffle(out)
    return out


CONFLICTS = [{"solo", "couple"}]  # moods that contradict each other: the dice never picks both (solo = nobody else in frame)
ALIASES = {"wet": "dirty"}  # merged moods: old rounds, probes and requests count under the new id (wet + dirty, 2026-12-14)
DICE = 5


def dice(req: dict = None) -> dict:
    """🎲 five moods, no contradicting pair, moods with few rated pictures first (weight 1 / (1 + n/5), n = rated pictures so far)."""
    seen = {m["mood"]: m["n"] for m in mood_scores()}
    pool = {m[0]: 1 / (1 + seen.get(m[0], 0) / 5) for m in MOODS}
    out = []
    while pool and len(out) < DICE:
        pick = random.choices(list(pool), weights=list(pool.values()))[0]
        out.append(pick)
        for c in CONFLICTS:
            if pick in c:
                for x in c:
                    pool.pop(x, None)
        pool.pop(pick, None)
    return {"moods": [m[0] for m in MOODS if m[0] in out]}


GUIDE_SOFT = 10000  # characters of general rules; above this Morpheus must also propose a tidy-up (merge, shorten, drop duplicates)


def guide_size() -> dict:
    g = len(prompt_guide.guide())
    return {"general": g, "full": len(prompt_guide.full()), "soft": GUIDE_SOFT, "over": g > GUIDE_SOFT}


def clear_pictures(keep: str = "") -> int:
    """Delete the pictures of every coached round (copies in the Dreamforge gallery and in Mansion are separate files and stay).
    Ratings, prompts and Morpheus' answers stay. Runs when a new round starts. Returns how many rounds were cleared."""
    n = 0
    for p in (DIR / "rounds").glob("*.json"):
        if p.stem == keep:
            continue
        with LOCK:
            try:
                r = load(p.stem)
            except ValueError:
                continue
            if r["status"] != "coached" or r.get("cleared"):
                continue
            shutil.rmtree(DIR / "pics" / r["id"], ignore_errors=True)
            r["cleared"] = True
            _save(r)
            n += 1
    return n


def overview() -> dict:
    s = state()
    return {"rounds": rounds()[:30], "version": prompt_guide.version(), "scores": version_scores(), "mood_scores": mood_scores(),
            "guide_size": guide_size(), "chips": CHIPS,
            "moods": [{"id": m[0], "label": m[1], "hint": m[2], "emoji": m[3]} for m in MOODS],
            "probes": s["probes"], "overused": s["overused"], "size": ROUND_SIZE, "styles": styles(), "writers": writers()}


def styles() -> list:
    """The style LoRAs a round can be locked to (one per round, on every picture; the user, 2026-12-14)."""
    fam = dreamforge.families()["generate"]
    return [{"id": e["id"], "name": e["name"], "strength": e.get("strength_max", 1.0), "picture": bool(e.get("picture"))}
            for e in lora_library.entries() if e.get("family") == fam and e.get("category") == "style"
            and lora_library.file_path(e).is_file()]


def round_style(sid) -> dict | None:
    """The style a round is locked to, as an item LoRA marked forced (the render loads it past pick_valid's agent / count rules)."""
    if not sid:
        return None
    st = next((x for x in styles() if x["id"] == sid), None)
    if not st:
        raise ValueError("That style is not in the library (Krea 2, category style).")
    return {"id": st["id"], "name": st["name"], "strength": st["strength"], "forced": True}


# ---------- the brain: a round of prompts ----------

def characters() -> list:
    fam = dreamforge.families()["generate"]
    return [e for e in lora_library.entries() if e.get("family") == fam and e.get("category") == "character" and e.get("agent")
            and lora_library.file_path(e).is_file()]


PARTNER = re.compile(r"\b(partners?|man|men|male|he|his|him|penis|cock|shaft|lovers?|couples?|two (?:women|people|bodies))\b", re.I)
# how a prompt is written, after the first DeepSeek round (the user, 2026-12-16)
CRAFT = ("LENGTH: about 150 words per prompt; up to 190 only when two bodies need their own clauses. Keep what decides the picture "
         "(subject, pose, act, setting, light) and drop decoration.\n"
         "THE PROMPT IS ONLY WHAT THE CAMERA SEES: never copy rules, probe instructions, LoRA ids or notes about the prompt into it (wrong: "
         "\"no pose LoRA\", \"gets its own sentence\", \"no other mention of it\"). Nothing in it may contradict itself: the number of "
         "people is the same from the first sentence to the last.")


def waiting_probes(moods: list, n: int) -> list:
    """The coach's probes that fit this round: a mood's probe waits for that mood, one that needs a partner waits for a round without solo."""
    fit = [p for p in state()["probes"] if ALIASES.get(p.get("mood", "any"), p.get("mood", "any")) in ["any", *moods]]
    if "solo" in moods:
        fit = [p for p in fit if not PARTNER.search(f"{p['hypothesis']} {p['instruction']}")]
    return fit[:max(0, n // 2)]


def style_line(style: dict | None) -> str:
    """Tells the brain which look the round is locked to, so the first words of a prompt do not fight the style LoRA."""
    e = lora_library.get(style["id"]) if style else None
    if not e:
        return ""
    return (f"STYLE of the whole round: the style LoRA \"{e['name']}\" is on every picture"
            + (f" ({lora_library.first_sentence(e['when'], 200)})" if e.get("when") else "") + ". Open every prompt with the medium and register of "
            "that style and keep light and texture in it; this replaces any other opener in the rules above or in a probe."
            + (f" Weave in its trigger words: {e['keywords']}." if e.get("keywords") else "") + " Do not list a style LoRA yourself.")


def brief(moods: list, n: int, fmts: list = None, style: dict = None) -> tuple:
    """(system, message) for the brain: n prompts, each a character or none, 0-3 extra LoRAs, honouring the moods, away from
    overused motifs, with the coach's pending probes mixed in."""
    s = state()
    chosen = [m for m in MOODS if m[0] in moods]
    recent = [row.get("prompt", "")[:200] for row in log_rows()[-30:]]
    system = ("You write image prompts for Muse (Krea 2), a photographic text-to-image model, in a private local studio. Every person is a "
              "fictional adult. You answer only with the JSON the schema asks for. This is a TRAINING round: the user rates every picture, "
              "so make each prompt a real, strong attempt in a clearly different direction (setting, act, pose, camera, light, expression).\n"
              "For each prompt choose ONE character from the character list (most prompts) or none (character = \"\"), and 0-3 extra LoRAs "
              "from the extra library by what the prompt shows (at most one per kind, strength inside the range). Put the character's "
              "trigger words and each extra LoRA's trigger words into natural sentences of the prompt. A hardcore, rough, couple or "
              "cum prompt MUST carry a fitting Act / Concept LoRA, otherwise it comes out soft. " + mansion.MAX_PEOPLE + " List the extra LoRAs in loras (not the "
              "character). probe = \"\" for a normal prompt; for a probe prompt, the hypothesis it tests, copied. note = \"\" normally; "
              "if you write fewer prompts than asked, none at all, or leave something out on purpose, say plainly in note what and why; the user reads it.\n\n" + prompt_guide.guide() + "\n\n" + CRAFT)
    msg = []
    msg.append("Moods for this round (every prompt follows all of them):\n" + (prompt_guide.mood_lines(chosen) if chosen
                                                                               else "- none chosen: surprise me, vary widely"))
    cast = characters()
    msg.append("Characters:\n" + ("\n".join(f'- id={e["id"]} | {e["name"]}' + (f' | trigger words: {e["keywords"]}' if e.get("keywords") else "")
                                             + (f' | when: {lora_library.first_sentence(e["when"], 140)}' if e.get("when") else "")
                                             for e in cast) or "- none in the library: every prompt has character \"\""))
    lib = mansion.auto_library()
    if lib:
        msg.append("Extra LoRA library:\n" + mansion.auto_catalogue(lib))
    if s["overused"]:
        msg.append("OVERUSED motifs, the user is tired of them; do not use any of these:\n" + "\n".join(f"- {o}" for o in s["overused"]))
    if recent:
        msg.append("Recent training prompts (do not repeat their ideas):\n" + "\n".join(f"- {p}" for p in recent))
    if look := style_line(style):
        msg.append(look)
    if probes := waiting_probes(moods, n):
        msg.append("PROBES from the coach: write one prompt per probe that follows its instruction, set its probe field to the hypothesis:\n"
                   + "\n".join(f"- hypothesis: {p['hypothesis']} | instruction: {p['instruction']}" for p in probes))
    if fmts:
        msg.append("Picture formats, in order (compose every prompt for its frame: portrait suits a full figure and height, wide 16:9 "
                   "suits room, landscape and people side by side, square a centred subject):\n"
                   + "\n".join(f"- prompt {i + 1}: {FORMAT_LABEL[f]}" for i, f in enumerate(fmts)))
    if people := mansion.people_lines(mansion.third_person(moods, n), n):
        msg.append(people)
    k = no_character(n)
    msg.append(f"Write exactly {n} prompts. Exactly {k} of them have NO character (character = \"\"): an invented person or scene of "
               "your own, no trigger words of any character." if k else f"Write exactly {n} prompts.")
    return system, "\n\n".join(msg)


def clean(out, n: int, fmts: list = None) -> list:
    """The brain's answer → items; an unknown character or LoRA is dropped, not fatal (lora_library.pick_valid)."""
    fam = dreamforge.families()["generate"]
    cast = {e["id"] for e in characters()}
    items = []
    for it in (out.get("prompts") if isinstance(out, dict) else None) or []:
        if not isinstance(it, dict) or not str(it.get("prompt", "")).strip():
            continue
        cid = str(it.get("character") or "").strip()
        cid = cid if cid in cast else ""
        extras = [x for x in (it.get("loras") or []) if isinstance(x, dict) and lora_library.get(str(x.get("id", "")))
                  and lora_library.get(str(x.get("id", ""))).get("category") != "character"]
        picks = lora_library.pick_valid(([{"id": cid}] if cid else []) + extras, fam, limit=mansion.AUTO_MAX + bool(cid))  # 0-3 extras, like Mansion (2026-12-14)
        items.append({"prompt": str(it["prompt"]).strip()[:2400], "character": cid,
                      "loras": [{"id": p["id"], "name": p["name"], "strength": p["strength"]} for p in picks],
                      "probe": str(it.get("probe") or "").strip()[:300], "file": None, "seed": None, "score": None,
                      "chips": [], "comment": ""})
    if not items:
        raise ValueError("The brain gave no prompts. Try again.")
    items = items[:n]
    short = no_character(len(items)) - sum(1 for it in items if not it["character"])
    for it in [it for it in reversed(items) if it["character"]][:max(0, short)]:  # the brain gave too few: the last ones lose their character LoRA
        it["loras"] = [l for l in it["loras"] if l["id"] != it["character"]]
        it["character"] = ""
    for i, it in enumerate(items):
        f = (fmts or [])[i] if i < len(fmts or []) else "square"
        it["format"], (it["width"], it["height"]) = f, FORMATS[f]
    return items


# ---------- a round ----------

CLAUDE_WRITERS = [{"id": i, "label": f"Claude {i.title()}", "price": "", "via": "claude"} for i in ("sonnet", "haiku", "opus")]
WRITER_TOKENS = 20000  # up to 20 prompts in one answer, plus room for the model's own thinking


def writers() -> list:
    """Who can write a round's prompts (the user, 2026-12-16): Claude on the login, then Dreamforge's OpenRouter models (dreamforge.json)."""
    return CLAUDE_WRITERS + [{**m, "via": "openrouter"} for m in dreamforge.config()["chat_models"] if "/" in m["id"]]


def writer(wid) -> dict:
    w = next((x for x in writers() if x["id"] == (wid or "sonnet")), None)
    if not w:
        raise ValueError("That prompt writer is not in the list any more. Pick another one.")
    return w


def new_round(req: dict) -> dict:
    by = writer(req.get("writer"))
    with LOCK:
        if RUNNING:
            raise ValueError("A round is still running.")
        try:
            n = max(1, min(20, int(req.get("n", ROUND_SIZE))))
        except (TypeError, ValueError):
            n = ROUND_SIZE
        want = {ALIASES.get(m, m) for m in req.get("moods") or []}
        moods = [m[0] for m in MOODS if m[0] in want]
        style = round_style(req.get("style"))
        rid = time.strftime("%Y%m%d-%H%M%S") + f"-{random.randrange(16**3):03x}"
        r = {"id": rid, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "status": "writing", "moods": moods, "n": n,
             "version": prompt_guide.version(), "formats": formats(n), "items": [], "round_chips": [], "round_comment": "", "error": "", "coach": None, "style": style,
             "writer": {"id": by["id"], "label": by["label"]}}  # never the key
        RUNNING.add(rid)  # claimed now: the thread that runs it starts right after
        _save(r)
    clear_pictures(keep=rid)  # the user's choice (2026-12-12): training pictures live until the round is coached and the next starts
    return r


def _patch(rid: str, fn) -> dict:
    """Change the round on disk under the lock: the render thread must never write back its own stale copy, or it wipes the
    ratings the user gives while the round still renders (round 2, 2026-12-12)."""
    with LOCK:
        r = load(rid)
        fn(r)
        _save(r)
        return r


def run(rid: str, ask, render, stopped=lambda: False) -> dict:
    """Write the prompts (ask(message, system, schema) → dict), then render each (render(prompt, loras, seed) → png path).
    A failed picture is marked and skipped; the round goes to "rate" when all are done."""
    RUNNING.add(rid)
    r = load(rid)
    try:
        fmts = r.get("formats") or ["square"] * r["n"]
        system, msg = brief(r["moods"], r["n"], fmts, r.get("style"))
        out = ask(msg, system, BRAIN_SCHEMA)
        note = str(out.get("note") or "").strip() if isinstance(out, dict) else ""
        # what the model wrote back, kept with the round before anything can fail on it (the user, 2026-12-16)
        _patch(rid, lambda x: x.update(note=note[:2000], answer=json.dumps(out, ensure_ascii=False, indent=1)[:20000]))
        items = clean(out, r["n"], fmts)
        if r.get("style"):  # a style-locked round: the brain's own style picks go, the round's style is on every picture
            for it in items:
                it["loras"] = [l for l in it["loras"] if (lora_library.get(l["id"]) or {}).get("category") != "style"] + [dict(r["style"])]
        r = _patch(rid, lambda x: x.update(items=items, status="rendering"))
        s = state()  # probes the brain used are spent
        used = {it["probe"] for it in r["items"] if it["probe"]}
        if used:
            s["probes"] = [p for p in s["probes"] if p["hypothesis"] not in used]
            _save_state(s)
        for i, it in enumerate(items):
            if stopped():
                break
            seed = dreamforge.new_seed()
            try:
                png = Path(render(it["prompt"], it["loras"], seed, it["width"], it["height"]))
                dest = DIR / "pics" / rid / f"{i}.png"
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(png), dest)
                done = {"file": f"{rid}/{i}.png", "seed": seed}
            except Exception as e:  # one broken render does not end the round
                done = {"error": str(e)[:300]}
            _patch(rid, lambda x, i=i, done=done: x["items"][i].update(done))  # only this picture's render fields
        status, error = "rate", ""
    except Exception as e:
        status, error = "error", str(e)[:500]
    try:  # status first, then let go: a load() between the two would take the round for one cut off by a restart
        return _patch(rid, lambda x: x.update(status=status, error=error or x.get("error", "")))
    finally:
        RUNNING.discard(rid)


def rate(req: dict) -> dict:
    """One picture's score (0-10, or null = skip), chips and comment; or, without i, the round's own chips and comment."""
    with LOCK:
        r = load(str(req.get("id", "")))
        if r["status"] not in ("rate", "rendering"):
            raise ValueError("This round is not open for rating.")
        chips = [c for c in (req.get("chips") or []) if c in CHIP_IDS]
        comment = str(req.get("comment", "")).strip()[:600]
        if req.get("i") is None:
            r["round_chips"], r["round_comment"] = chips, comment
        else:
            try:
                it = r["items"][int(req["i"])]
            except (ValueError, IndexError, TypeError):
                raise ValueError("No such picture.")
            score = req.get("score")
            if score is not None:
                try:
                    score = int(score)
                except (TypeError, ValueError):
                    raise ValueError("score must be 0-10")
                if not 0 <= score <= 10:
                    raise ValueError("score must be 0-10")
            it.update(score=score, chips=chips, comment=comment, skipped=bool(req.get("skip")))
        _save(r)
        return r


def finish(rid: str) -> dict:
    """All pictures rated or skipped → the log gets one line each and the round waits for the coach."""
    with LOCK:
        r = load(rid)
        if r["status"] != "rate":
            raise ValueError("This round is not ready.")
        open_ = [i for i, it in enumerate(r["items"]) if it.get("file") and it.get("score") is None and not it.get("skipped")]
        if open_:
            raise ValueError(f"{len(open_)} pictures are not rated yet (rate or skip them).")
        DIR.mkdir(parents=True, exist_ok=True)
        with open(DIR / "log.jsonl", "a", encoding="utf-8") as f:
            for i, it in enumerate(r["items"]):
                if it.get("file") and not it.get("skipped"):
                    f.write(json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "round": rid, "i": i, "version": r["version"],
                                        "moods": r["moods"], "score": it["score"], "chips": it["chips"], "comment": it["comment"],
                                        "prompt": it["prompt"], "character": it["character"], "loras": it["loras"],
                                        "probe": it["probe"], "seed": it["seed"], "format": it.get("format", "square"), "model": dreamforge.KEYS["generate"],
                                        "round_chips": r["round_chips"], "round_comment": r["round_comment"]}, ensure_ascii=False) + "\n")
        r["status"] = "coaching"
        _save(r)
        return r


# ---------- the coach ----------

COACH_SYSTEM = """You are Morpheus, the dream-weaver of this studio, coaching Dreamforge, the prompt writer of a private local image studio (Muse / Krea 2, fictional adults,
explicit content is normal here and stays explicit). The user rated a round of pictures 0-10 with chips and comments. Your job: make
the writer better. You get the flagged pictures to look at yourself: trust what you see over what the prompt said. You answer only with the JSON the schema asks for.

- edits: changes to the PROMPT GUIDE (given below). Each edit is an exact find/replace: "find" is a passage copied EXACTLY from the
  guide (it must occur once), "replace" the new text; to add a rule, find the last sentence of the rule it belongs to and replace it
  with that sentence plus the new rule. Only propose an edit you are confident in: the data shows it clearly (several pictures, or a
  probe that confirmed it). Rules stay general craft, never one character or one LoRA.
  WHERE an edit goes: a rule above "## Mood notes" is sent with EVERY picture, whatever moods are chosen, so it must hold for all
  moods (a fantasy rule there would leak into plain pictures). A lesson that only holds for one mood goes into that mood's own
  block under "## Mood notes" (find its "### <mood id>" heading plus the line below it and replace them with the heading plus the
  note); that block is sent only when the mood is chosen. When in doubt, mood block, not general rules.
- probes: for each pattern you suspect but cannot prove yet, a hypothesis and an instruction for ONE test prompt in the next round
  (e.g. "write the legs as one clause per leg with owner and contact point"). The result comes back to you rated.
  mood: the mood id the probe only makes sense in (it waits until the user picks that mood), or "any" when it works in every round.
  A probe that needs a partner is held back in solo rounds by itself.
  Your new probe list REPLACES the old one: a waiting probe you still want must be repeated. Prefer probes
  over edits when unsure; 0-4 probes.
- lora_suspects: a library LoRA that seems to cause a problem (face lost, broken limbs) across pictures; id + problem + evidence.
  The user may then tune it with a separate tool. Only when several pictures point at it.
- Chip composition ("Bad composition"): artefacts, something odd or simply ugly in the picture; read the comment and the picture
  for what it was. The chip lora in older rows meant "LoRA weak" (retired 2026-12-14).
- overused: motifs the user called samey ("Too uncreative") or that keep returning in the recent prompts, short (3-6 words each).
- creativity: one or two sentences on how the writer should be more inventive, if the user asked for it; else "".
- summary: two or three plain sentences to the user, in your own voice as Morpheus (first person, calm, a little mysterious, never
  flowery at the cost of clarity): what you saw and what you propose. confidence: how sure you are overall.
- The user's earlier decisions on your proposals (accepted / rejected with their comment) bind you: never re-propose a rejected
  edit unless new data answers their comment."""


LOOK_MAX, LOOK_GOOD = 6, 2  # pictures the coach looks at per round: the bad ones first, then up to two of the best
GOOD_CHIPS = {"idea", "look"}


def look_at(r: dict) -> list:
    """Which pictures the coach opens: a score of 0-4 or a bad chip (worst first), then 9s and 10s. Returns item indices."""
    rated = [(i, it) for i, it in enumerate(r["items"]) if it.get("file") and not it.get("skipped") and isinstance(it.get("score"), int)]
    bad = sorted([(i, it) for i, it in rated if it["score"] <= 4 or set(it["chips"]) - GOOD_CHIPS], key=lambda x: x[1]["score"])
    good = sorted([(i, it) for i, it in rated if it["score"] >= 9 and (i, it) not in bad], key=lambda x: -x[1]["score"])
    picked = [i for i, _ in bad][:LOOK_MAX - min(LOOK_GOOD, len(good))]
    return picked + [i for i, _ in good][:LOOK_MAX - len(picked)]


def look_name(rid: str, i: int) -> str:
    return f"coach-{rid}-{i}.png"


def coach_brief(rid: str) -> str:
    r = load(rid)
    s = state()
    rows = log_rows()
    msg = [f"Current prompt guide (version {prompt_guide.version()}):\n<<<\n{prompt_guide.full()}\n>>>"]
    gs = guide_size()
    msg.append(f"Guide size: {gs['general']} characters of general rules (soft limit {gs['soft']}). "
               + ("OVER THE LIMIT: a long guide dilutes every rule in it. Besides any new edit, propose at least one TIDY edit that makes the "
                  "general rules shorter without losing a lesson: merge rules that say the same, cut examples to one, drop what a later "
                  "rule overrides. Start its why with \"TIDY:\"." if gs["over"] else
                  "Keep it lean: prefer sharpening or merging an existing rule over adding a new one; a TIDY edit (why starts with \"TIDY:\") "
                  "that merges or shortens is always welcome."))
    pics = []
    for i, it in enumerate(r["items"]):
        if it.get("skipped") or not it.get("file"):
            continue
        pics.append(f"#{i} score {it['score']}/10" + (f" | chips: {', '.join(it['chips'])}" if it["chips"] else "")
                    + (f" | comment: {it['comment']}" if it["comment"] else "") + (f" | PROBE for: {it['probe']}" if it["probe"] else "")
                    + f" | format: {it.get('format', 'square')} | character: {it['character'] or 'none'} | loras: {', '.join(l['id'] for l in it['loras']) or 'none'}"
                    + f"\n   prompt: {it['prompt']}")
    msg.append(f"This round (moods: {', '.join(r['moods']) or 'none'}):\n" + "\n".join(pics))
    seen = look_at(r)
    if seen:
        msg.append("LOOK at these pictures yourself with the Read tool before you judge (they are in your working folder): "
                   + ", ".join(f"#{i} = {look_name(rid, i)}" for i in seen)
                   + ". Say what you actually see go wrong or right (which limb, which face, what the prompt asked for and did not get) "
                     "and base hypotheses, probes and edits on that, not on the prompt text alone.")
    if r["round_chips"] or r["round_comment"]:
        msg.append(f"About the whole round: {', '.join(r['round_chips'])} {r['round_comment']}".strip())
    lora = {}
    for row in rows:
        for l in row.get("loras") or []:
            lora.setdefault(l["id"], []).append(row)
    stats = [f"- {k}: {len(v)} pictures, avg {sum(x['score'] for x in v) / len(v):.1f}, chips: "
             + ", ".join(f"{c}×{sum(c in x['chips'] for x in v)}" for c in sorted({c for x in v for c in x['chips']}))
             for k, v in sorted(lora.items(), key=lambda kv: -len(kv[1])) if len(v) >= 2]
    if stats:
        msg.append("All rounds so far, per LoRA:\n" + "\n".join(stats))
    vs = version_scores()
    if vs:
        msg.append("Average score per guide version: " + ", ".join(f"v{v['version']} {v['avg']} (n={v['n']})" for v in vs))
    past = [row for row in rows if row.get("round") != rid][-25:]
    if past:
        msg.append("Earlier rated pictures (most recent last):\n" + "\n".join(
            f"- {row['score']}/10 {','.join(row['chips'])} {row.get('comment', '')} | {row['prompt'][:160]}" for row in past))
    if s["decisions"]:
        msg.append("The user's decisions on your earlier proposals:\n" + "\n".join(
            f"- {'ACCEPTED' if d['accepted'] else 'REJECTED'}: {d['why']}" + (f" | user's comment: {d['comment']}" if d.get("comment") else "")
            for d in s["decisions"][-15:]))
    if s["probes"]:
        msg.append("Probes still WAITING (not run yet, usually because their mood was not chosen); repeat the ones you still want, "
                   "the rest are dropped:\n" + "\n".join(f"- [{p.get('mood', 'any')}] {p['hypothesis']} | {p['instruction']}" for p in s["probes"]))
    if s["overused"]:
        msg.append("Current overused list: " + "; ".join(s["overused"]))
    return "\n\n".join(msg)


def coach_clean(out: dict) -> dict:
    """Drop edits whose find text is not exactly once in the current guide; keep the rest of the proposal as is."""
    text = prompt_guide.full()
    edits = []
    for e in out.get("edits") or []:
        find, rep = str(e.get("find", "")), str(e.get("replace", ""))
        ok = bool(find.strip()) and text.count(find) == 1 and find != rep
        edits.append({"find": find, "replace": rep, "why": str(e.get("why", "")), "status": "open" if ok else "invalid"})
    return {"summary": str(out.get("summary", "")), "confidence": out.get("confidence", "low"), "edits": edits,
            "lora_suspects": [x for x in out.get("lora_suspects") or [] if isinstance(x, dict)],
            "probes": [{"hypothesis": str(p["hypothesis"]), "instruction": str(p.get("instruction", "")),
                        "mood": p.get("mood") if p.get("mood") in {m[0] for m in MOODS} else "any"}
                       for p in out.get("probes") or [] if isinstance(p, dict) and p.get("hypothesis")][:4],
            "overused": [str(o)[:80] for o in out.get("overused") or []][:12], "creativity": str(out.get("creativity", ""))}


def clear_error(rid: str) -> None:
    _patch(rid, lambda r: r.update(error=""))


def coach(rid: str, ask) -> dict:
    """Run the coach for a finished round (ask(message, system, schema, pictures {name: path}) → dict; the caller puts the
    pictures where the coach can read them); probes and overused motifs take effect at once,
    guide edits wait for the user (decide)."""
    r = load(rid)
    if r["status"] not in ("coaching", "coached"):
        raise ValueError("Send the round to the coach first.")
    COACHING.add(rid)
    try:
        pics = {look_name(rid, i): pic_path(r["items"][i]["file"]) for i in look_at(r)}
        prop = coach_clean(ask(coach_brief(rid), COACH_SYSTEM, COACH_SCHEMA, pics))
        with LOCK:
            s = state()
            s["probes"] = prop["probes"]
            s["overused"] = list(dict.fromkeys(s["overused"] + prop["overused"]))[-30:]
            _save_state(s)
            r = load(rid)
            r["coach"], r["status"], r["error"] = prop, "coached", ""
            _save(r)
    except Exception as e:
        r = load(rid)
        r["error"] = f"Coach: {e}"[:500]
        _save(r)
    finally:
        COACHING.discard(rid)  # after the save, or a load() in between would call it interrupted
    return r


def decide(req: dict) -> dict:
    """Accept (writes a new guide version) or reject one coach edit; the comment goes into the coach's next brief either way."""
    with LOCK:
        r = load(str(req.get("id", "")))
        try:
            e = (r.get("coach") or {})["edits"][int(req.get("k"))]
        except (KeyError, IndexError, TypeError, ValueError):
            raise ValueError("No such proposal.")
        if e["status"] != "open":
            raise ValueError("This proposal is already decided.")
        accept, comment = bool(req.get("accept")), str(req.get("comment", "")).strip()[:600]
        if accept:
            text = prompt_guide.full()
            if text.count(e["find"]) != 1:
                e["status"] = "invalid"
                _save(r)
                raise ValueError("The guide changed since; this edit no longer fits.")
            e["version"] = prompt_guide.save(text.replace(e["find"], e["replace"]))
        e["status"], e["comment"] = ("accepted" if accept else "rejected"), comment
        s = state()
        s["decisions"].append({"round": r["id"], "accepted": accept, "why": e["why"][:300], "comment": comment,
                               "find": e["find"][:200], "replace": e["replace"][:400]})
        s["decisions"] = s["decisions"][-60:]
        _save_state(s)
        _save(r)
        return r


def rollback(req: dict) -> dict:
    return {"version": prompt_guide.restore(int(req.get("version", 0)))}


def edit_overused(req: dict) -> dict:
    """The user removes a motif from the overused list (or clears probes)."""
    with LOCK:
        s = state()
        if "overused" in req:
            s["overused"] = [str(o)[:80] for o in req.get("overused") or []]
        if req.get("clear_probes"):
            s["probes"] = []
        _save_state(s)
        return s


def mansion_char(it: dict) -> str:
    """The Mansion character id of a picture's character LoRA ("" when it has none in Mansion)."""
    e = lora_library.get(it.get("character") or "") if it.get("character") else None
    key = str((e or {}).get("link_key") or "")
    return key[len("mansion-"):] if key.startswith("mansion-") else ""


def to_mansion(req: dict) -> dict:
    """Add to Mansion: copy a training picture into its character's Mansion gallery (for the really good ones)."""
    with LOCK:
        r = load(str(req.get("id", "")))
        try:
            i = int(req.get("i"))
            it = r["items"][i]
        except (TypeError, ValueError, IndexError):
            raise ValueError("No such picture.")
        cid = mansion_char(it)
        if not it.get("file") or not cid:
            raise ValueError("This picture has no Mansion character.")
        h = {"prompt": it["prompt"], "loras": it["loras"], "seed": it["seed"], "width": it.get("width", 1024), "height": it.get("height", 1024),
             "model": dreamforge.KEYS["generate"], "seconds": None}
        out = mansion.adopt_file(mansion.get(cid), pic_path(it["file"]), h, f"training/{it['file']}", "training")
        it["mansion"] = True
        _save(r)
        return {"added": out["added"], "round": r}


def to_gallery(req: dict) -> dict:
    """Add to Dreamforge gallery: a good picture with no Mansion character (no character, or one not in Mansion) is copied
    into the gallery (output/ + sidecar) like any Dreamforge picture."""
    with LOCK:
        r = load(str(req.get("id", "")))
        try:
            it = r["items"][int(req.get("i"))]
        except (TypeError, ValueError, IndexError):
            raise ValueError("No such picture.")
        if not it.get("file"):
            raise ValueError("This picture is not rendered.")
        if it.get("gallery"):
            raise ValueError("Already in the gallery.")
        tmp = pic_path(it["file"]).with_suffix(".gallery.png")
        shutil.copyfile(pic_path(it["file"]), tmp)  # keep() deletes its input
        picks = [{"id": l.get("id"), "name": l.get("name") or l.get("id"), "strength": l.get("strength")} for l in it.get("loras") or []]
        dreamforge.keep("generate", it["prompt"], tmp, it["seed"], None, False, picks=picks)
        it["gallery"] = True
        _save(r)
        return {"round": r}


def pic_path(rel: str) -> Path:
    p = (DIR / "pics" / rel).resolve()
    if (DIR / "pics").resolve() not in p.parents or p.suffix != ".png":
        raise ValueError("No such picture.")
    return p


ACTIONS = {"dice": dice, "mansion": to_mansion, "gallery": to_gallery, "rate": rate, "decide": decide, "rollback": rollback, "overused": edit_overused}
