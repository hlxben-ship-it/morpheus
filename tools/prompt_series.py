"""Seed prompt_check, Stage 4: render invented wishes with and without the prompt guide / check, 4 seeds each.

    python tools/prompt_series.py --server http://127.0.0.1:5206 --out <dir> --wishes 0-4 --arms base,guide,check

Runs against a throwaway server (never the user's :5196), ghost renders (nothing lands in the gallery), and writes
  <out>/prompts.json                 the prompt each arm wrote (and the check's note)
  <out>/w<N>_<arm>_s<seed>.png       every render
  <out>/sheet_w<N>.jpg               contact sheet: one row per arm, one column per seed
All wishes are about fictional, AI-generated adults.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import prompt_guide  # noqa: E402
import server  # noqa: E402

SEEDS = [1111, 2222, 3333, 4444]

WISHES = [
    "Two women on a velvet sofa, one kneeling between the other's thighs, warm lamp light, intimate and slow.",
    "A woman riding a man in a rain-lit neon motel room, seen from the side, wet skin, her head thrown back.",
    "A woman on all fours on a marble bathroom floor, looking back over her shoulder, steam on the mirror, rear view.",
    "A giant glass jellyfish floating in a bedroom, its tentacles wrapping a naked woman in the air, bioluminescent, dreamlike.",
    "A woman in a latex bodysuit pinned against a window of a skyscraper at night, the city glowing behind her, a man behind her.",
    "A tangled pile of three women's bodies melting into one another like warm wax, golden light, surreal and explicit.",
    "A woman sitting on a kitchen counter in an unbuttoned shirt, one leg raised on a chair, morning light, candid phone-photo look.",
    "A woman bound with red rope hanging from a ceiling beam in a barn, dust in the sunbeams, a man circling her.",
    "A woman lying on a mirror floor, a chandelier above reflected in it, legs spread, her hands above her head, wide shot.",
    "A woman straddling a man on a moving night train, the window behind them a smear of lights, tongue kiss, close shot of their faces and chests.",
    "A man taking a woman from behind in a rainy cyberpunk alley, a second woman watching from a doorway lit by glowing circuit patterns, wet pavement.",
    "A woman with four arms lying on silk sheets, each of her four hands doing something different to her own body, AI-only anatomy, soft studio light.",
    "Two women and a man on a sailboat deck at sunset, one woman kneeling in front of the man while the other kisses his neck, wide shot.",
    "A giant woman lying across a city skyline at dusk, tiny buildings and cars between her thighs and under her hands, explicit and dreamlike.",
]

PREFIX = ("[Reply in English. Give exactly ten choices in two rows of five, as always; they are not needed for this test, "
          "keep each very short.]\n\n")


def writer_system(arm: str) -> str:
    full = server.chat_system_prompt()
    return full if arm != "base" else full.replace(prompt_guide.guide(), "")


def write_prompt(wish: str, arm: str) -> dict:
    answer, _ = server.ask_claude(PREFIX + wish, None, ghost=True, system=writer_system(arm), schema=server.CHAT_SCHEMA)
    out = {"prompt": answer["prompt"], "w": answer["width"] or 1024, "h": answer["height"] or 1024, "note": ""}
    if arm == "check":
        out["raw"] = out["prompt"]
        out["prompt"], out["note"] = prompt_guide.check(out["prompt"], lambda m, s, sc: server.ask_claude(m, None, True, False, s, sc)[0])
    return out


def post(base: str, path: str, body: dict) -> dict:
    req = urllib.request.Request(base + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=600))


def render(base: str, p: dict, seed: int, dest: Path) -> bool:
    job = post(base, "/api/generate", {"prompt": p["prompt"], "width": p["w"], "height": p["h"], "seed": seed, "ghost": True,
                                      "background": True})["job"]
    while True:
        time.sleep(4)
        st = json.load(urllib.request.urlopen(f"{base}/api/job/{job}", timeout=60))
        if st.get("state") == "running":
            continue
        if st.get("state") != "done":
            print("  render failed:", st.get("error") or st)
            return False
        res = st.get("result") or {}
        ref = res.get("image") or ""
        dest.write_bytes(urllib.request.urlopen(f"{base}/output/{ref}", timeout=60).read())
        return True


def sheet(out: Path, n: int, arms: list[str]) -> None:
    tw = 384
    rows = []
    for arm in arms:
        ims = []
        for s in SEEDS:
            f = out / f"w{n}_{arm}_s{s}.png"
            if f.exists():
                im = Image.open(f).convert("RGB")
                im.thumbnail((tw, tw * 2))
                ims.append(im)
        rows.append((arm, ims))
    h = max((im.height for _, ims in rows for im in ims), default=0)
    if not h:
        return
    sh = Image.new("RGB", (tw * 4 + 60, (h + 4) * len(rows)), "black")
    d = ImageDraw.Draw(sh)
    for r, (arm, ims) in enumerate(rows):
        d.text((4, r * (h + 4) + 4), arm, fill="white")
        for c, im in enumerate(ims):
            sh.paste(im, (60 + c * tw, r * (h + 4)))
    sh.save(out / f"sheet_w{n}.jpg", quality=85)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="http://127.0.0.1:5206")
    ap.add_argument("--out", required=True)
    ap.add_argument("--wishes", default="0-4")
    ap.add_argument("--arms", default="base,guide")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    lo, _, hi = a.wishes.partition("-")
    idx = list(range(int(lo), int(hi or lo) + 1))
    arms = a.arms.split(",")
    log = out / "prompts.json"
    data = json.loads(log.read_text(encoding="utf-8")) if log.exists() else {}
    for n in idx:
        for arm in arms:
            key = f"w{n}_{arm}"
            if key not in data:
                print("writing", key, flush=True)
                if arm == "check" and f"w{n}_guide" in data:  # same writer output as the guide arm: only the check differs
                    g = data[f"w{n}_guide"]
                    fixed, note = prompt_guide.check(g["prompt"], lambda m, s, sc: server.ask_claude(m, None, True, False, s, sc)[0])
                    data[key] = {**g, "raw": g["prompt"], "prompt": fixed, "note": note}
                else:
                    data[key] = write_prompt(WISHES[n], arm)
                log.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
            for s in SEEDS:
                dest = out / f"w{n}_{arm}_s{s}.png"
                if dest.exists():
                    continue
                print("render", key, s, flush=True)
                render(a.server, data[key], s, dest)
        sheet(out, n, arms)


if __name__ == "__main__":
    main()
