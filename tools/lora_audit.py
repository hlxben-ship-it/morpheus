"""Check the library's own LoRAs against their Civitai pages and fill what is empty (Glia seed lora_library_order, the user's
night task 2026-12-10).

For every entry with a Civitai url (Character / linked entries are skipped): read the model page through the API, compare the
trigger words, the base model and the title with the entry, and copy the best example prompt into `prompt`, the description into
`info` and the trigger words into `keywords` **when those are empty**. What the user wrote is never overwritten; differences are
only reported. The example's generation data (negative prompt, steps, cfg, sampler, size) goes into the entry's `example`.
Writes a report to output/lora_examples/_audit.md. Run from C:/dev/morpheus with the project venv:
    .venv/Scripts/python.exe tools/lora_audit.py
"""
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import civitai_lora as cv  # noqa: E402
import lora_library as lib  # noqa: E402

OUT = ROOT / "output" / "lora_examples"
LORA_TAG = re.compile(r"<lora:[^>]*>", re.I)


def clean_prompt(text: str) -> str:
    return re.sub(r"\s+", " ", LORA_TAG.sub("", str(text or ""))).strip()


def best_example(info: dict, keywords: list) -> dict | None:
    """The example whose prompt names a trigger word, else the first one with a prompt."""
    with_prompt = [e for e in info["examples"] if clean_prompt(e["meta"].get("prompt"))]
    if not with_prompt:
        return None
    low = [k.lower() for k in keywords if len(k) >= 3]
    for e in with_prompt:
        if any(k in e["meta"]["prompt"].lower() for k in low):
            return e
    return with_prompt[0]


def patch_entry(entry_id: str, fields: dict) -> None:
    """Re-read the library and change only these fields of this entry: the user may be editing in the tab at the same time."""
    with lib.LOCK:
        items = lib.entries()
        e = next((x for x in items if x["id"] == entry_id), None)
        if e:
            e.update(fields)
            lib.write_entries(items)


def second_example(info: dict, keywords: list, first: str) -> str:
    """A page example whose prompt is a different motif than `first` (few shared words), preferring one that names a trigger word."""
    def words(t):
        return {w for w in re.findall(r"[a-z]{4,}", t.lower())}
    f = words(first)
    best = None
    for e in info["examples"]:
        p = clean_prompt(e["meta"].get("prompt"))
        if not p or p == first:
            continue
        w = words(p)
        overlap = len(w & f) / max(1, min(len(w), len(f)))
        if overlap >= 0.6:
            continue
        score = (any(k.lower() in p.lower() for k in keywords if k), -overlap)
        if best is None or score > best[0]:
            best = (score, p)
    return best[1] if best else ""


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    import shutil
    shutil.copyfile(lib.index_path(), lib.index_path().with_name(f"library.json.bak-audit-{time.strftime('%Y%m%d-%H%M%S')}"))
    rows, todo = [], [e for e in lib.entries() if not e.get("link_key") and e.get("category") != "character"]
    for n, e in enumerate(todo, 1):
        name, notes, filled = e["name"], [], []
        url = e.get("url") or ""
        if "civitai." not in url:
            rows.append((name, e["family"], "no Civitai link", "", ""))
            continue
        try:
            info = cv.read_model(url)
        except cv.Err as err:
            rows.append((name, e["family"], f"source unreadable: {err}", "", ""))
            time.sleep(1.5)
            continue
        time.sleep(1.5)  # one polite request at a time
        have = [k.strip() for k in re.split(r"[,;\n]", e.get("keywords", "")) if k.strip()]
        trig = [w.strip() for w in info["trigger_words"]]
        fields = {"source_checked": time.strftime("%Y-%m-%d")}
        if info["family_guess"] and info["family_guess"] != e["family"]:
            notes.append(f"base model '{info['base_model']}' suggests {info['family_guess']}, entry says {e['family']}")
        if trig and not have:
            fields["keywords"] = ", ".join(trig)[:300]
            filled.append("keywords")
        elif trig and {t.lower() for t in trig} - {h.lower() for h in have} and not any(t.lower() in e.get("keywords", "").lower() for t in trig):
            notes.append("source trigger words differ: " + ", ".join(trig))
        if not e.get("info") and info["description"]:
            fields["info"] = info["description"][:20000]
            filled.append("info")
        ex = best_example(info, have or trig)
        if ex:
            m = ex["meta"]
            prompt = clean_prompt(m.get("prompt"))
            if not e.get("prompt"):
                fields["prompt"] = prompt[:4000]
                filled.append("prompt")
            elif clean_prompt(e["prompt"]) != prompt:
                notes.append("example prompt on the page differs from the saved one (kept the saved one)")
            fields["example"] = {"prompt": prompt[:4000], "negative": clean_prompt(m.get("negativePrompt"))[:2000], "steps": m.get("steps"),
                                 "cfg": m.get("cfgScale"), "sampler": m.get("sampler"), "size": m.get("Size"), "source": info["link"]}
            if not e.get("prompt2"):
                p2 = second_example(info, have or trig, (e.get("prompt") or prompt))
                if p2:
                    fields["prompt2"] = p2[:4000]
                    filled.append("prompt2")
        elif not e.get("prompt"):
            notes.append("the page has no example prompt (generation data is not published)")
        if info["title"] and e.get("label") and info["title"].lower() not in (e["label"] + " " + e["name"]).lower():
            notes.append(f"page title: {info['title']} / {info['version']}")
        patch_entry(e["id"], fields)
        rows.append((name, e["family"], "ok", ", ".join(filled) or "nothing to fill", "; ".join(notes)))
        print(f"[{n}/{len(todo)}] {name}: {', '.join(filled) or '-'}", flush=True)
    lines = ["# LoRA source check", "", f"Run {time.strftime('%Y-%m-%d %H:%M')}. Filled only empty fields; nothing the user wrote was changed.", "",
             "| LoRA | family | source | filled | notes |", "|---|---|---|---|---|"]
    lines += [f"| {a} | {b} | {c} | {d} | {x} |" for a, b, c, d, x in rows]
    (OUT / "_audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("report:", OUT / "_audit.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
