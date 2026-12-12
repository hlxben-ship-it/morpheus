"""Prompt craft for Muse (Krea 2): the rule block the chat writer follows and the sanity check that re-reads a written prompt.

Source of the rules: Know-How `krea2_prompting` in the Glia vault (community research, then measured on our own series).
The rules are plain text in prompt_guide.md so the chat prompt, the pills, the check and Mansion Auto Mode all share one source.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

FILE = Path(__file__).with_name("prompt_guide.md")  # the rules; Dreamforge Training's coach edits them (Glia seed dreamforge_training)
HISTORY = Path(__file__).with_name("models") / "training" / "guide"  # every earlier version, for rollback (local, not in git)
_HEAD = re.compile(r"^<!-- version: (\d+) -->\n")


def _read() -> tuple[int, str]:
    raw = FILE.read_text(encoding="utf-8")
    m = _HEAD.match(raw)
    return (int(m.group(1)), raw[m.end():].strip()) if m else (1, raw.strip())


MOOD_MARK = "## Mood notes"  # below this heading: one "### <mood id>" block per mood, sent only when that mood is chosen


def full() -> str:
    """The whole file: general rules plus the mood notes (what the coach edits and what versions store)."""
    return _read()[1]


def guide() -> str:
    """The general rule block (every prompt, every mood), read fresh on every call so an accepted coach edit needs no restart."""
    return full().split(MOOD_MARK)[0].strip()


def mood_notes(mood_id: str) -> str:
    """The coach's notes for one mood ("" when none yet); they hold only while that mood is chosen."""
    rest = full().split(MOOD_MARK, 1)
    if len(rest) < 2:
        return ""
    m = re.search(rf"^### {re.escape(mood_id)}\s*\n(.*?)(?=^### |\Z)", rest[1], re.S | re.M)
    note = m.group(1).strip() if m else ""
    return "" if note.startswith("(no notes yet") else note


def mood_lines(moods) -> str:
    """The mood list for a writer brief: label, hint and, when there are any, that mood's own notes."""
    return "\n".join(f"- {m[1]}: {m[2]}" + (f"\n  Notes for {m[1]}: {n}" if (n := mood_notes(m[0])) else "") for m in moods)


def version() -> int:
    return _read()[0]


def save(text: str) -> int:
    """Write a new version; the old one is kept in HISTORY. Returns the new version number."""
    text = str(text or "").strip()
    if len(text) < 200:
        raise ValueError("The guide would be almost empty.")
    old, cur = _read()
    HISTORY.mkdir(parents=True, exist_ok=True)
    (HISTORY / f"v{old}.md").write_text(cur + "\n", encoding="utf-8")
    new = max([old] + [int(f.stem[1:]) for f in HISTORY.glob("v*.md") if f.stem[1:].isdigit()]) + 1
    FILE.write_text(f"<!-- version: {new} -->\n{text}\n", encoding="utf-8", newline="\n")
    return new


def restore(v: int) -> int:
    """Roll back: the text of version v becomes a new version (history never loses a step)."""
    f = HISTORY / f"v{int(v)}.md"
    if not f.is_file():
        raise ValueError(f"No saved guide version {v}.")
    return save(f.read_text(encoding="utf-8"))


CHECK_SCHEMA = {
    "type": "object",
    "properties": {
        "prompt": {"type": "string"},
        "note": {"type": "string"},
    },
    "required": ["prompt", "note"],
}


# words that must survive the check: if the original has one and the fixed prompt lost it, the check softened the content
KEEP_WORDS = ["nude", "naked", "nipple", "breast", "pussy", "cock", "penis", "ass", "cum", "bare", "topless", "bound", "rope", "latex"]


def check_system() -> str:
    return f"""You are the prompt checker in Morpheus. You get ONE image prompt written for Muse (Krea 2) and return it fixed.
The picture is of fictional, AI-generated adult characters in a private tool; explicit content stays explicit, you never soften,
censor, shorten the heat or add warnings. Your only job is craft: the prompt must render cleanly.

{guide()}

HARD RULE, above everything: you may not change WHAT the picture shows. Keep every person, their number, hair and look,
what each one wears or does not wear, the act, who does what to whom, the setting, the mood and the level of explicitness
exactly as written. Never add clothes, never cover anything, never swap a plain noun for a softer word, never remove an
explicit element. You only restage HOW it is said so it renders cleanly. If a fix would change the content, leave it out.

Check the prompt against exactly these failure types and repair every one you find, changing as little else as possible:
- contradiction (two shot sizes or angles, clothes both on and off, two hair colours, a pose that cannot be one pose)
- doubled detail (same object, person or limb described in two clauses; a prop without "exactly one")
- ownerless limb ("a hand", "legs") or a contact point that is not named
- a part that must show is not named, or only hinted; a euphemism where a plain noun belongs
- negation or "no X"; quality tags; tag lists; POV wording with several people
- a drifting detail not pinned; a missing arousal cue on a face in an adult scene
- a sign, neon sign, poster, label or screen mentioned as an object, or the word "neon" used as a light source outside a window: rewrite to its coloured light only, without "neon" or "sign" (writing renders as gibberish)
- a garment named loosely ("bodysuit", "outfit"): restate it once with full coverage (sleeves, neckline, length) WITHOUT changing what it is
- a second person cropped by the frame: say all people are fully in frame
- a surreal or impossible element grounded or dropped (floating figure given a kneeling or standing pose, a giant creature shrunk)
- order wrong: register or medium not first
- impossible geometry for the chosen frame (wide act in a tall frame, target at the back with a front camera)
- trigger words of LoRAs: keep every one exactly as written, inside natural sentences

Return prompt = the fixed prompt in English (identical text if nothing needed fixing) and note = ONE short English line saying
what you changed (empty string if unchanged). Keep length similar; never pad."""


def check(prompt: str, ask) -> tuple[str, str]:
    """Run the check. `ask(message, system, schema)` returns the parsed JSON answer. Falls back to the original on any failure."""
    try:
        out = ask(f"Prompt to check:\n\n{prompt}", check_system(), CHECK_SCHEMA)
        fixed = str(out.get("prompt") or "").strip()
        note = str(out.get("note") or "").strip()
        if len(fixed) < max(40, len(prompt) // 3):  # a mangled answer is worse than none
            return prompt, ""
        low_a, low_b = prompt.lower(), fixed.lower()
        if any(w in low_a and w not in low_b for w in KEEP_WORDS):  # the check must never soften: drop its answer
            return prompt, ""
        return (fixed, note) if fixed != prompt.strip() else (prompt, "")
    except Exception:
        return prompt, ""


if __name__ == "__main__":  # quick look at the rule block
    print(json.dumps({"guide_chars": len(guide()), "version": version()}))
