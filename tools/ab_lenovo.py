"""Blind A/B: 10 random Dreamforge Training pictures (same prompt, seed, LoRAs, size), each rendered with the same seed once without and once with Lenovo UltraReal at 2.

    .venv/Scripts/python.exe tools/ab_lenovo.py [--n 10] [--out DIR]

Writes DIR/pair_NN_A.png / _B.png (A/B order shuffled per pair) and DIR/key.json (which side has Lenovo). Resumable.
"""
import argparse
import json
import random
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import lora_examples as L  # noqa: E402
import lora_library as lib  # noqa: E402

LENOVO = "amateur_phone_photo_realism"
MODEL = "muse_krea2"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--out", default=str(ROOT / "output" / "lora_tune" / "ab_lenovo"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    keyf = out / "key.json"
    if keyf.exists():
        plan = json.loads(keyf.read_text(encoding="utf-8"))
    else:
        pool = []  # every rendered Dreamforge Training picture: same prompt, seed, LoRAs and size
        for f in (ROOT / "models" / "training" / "rounds").glob("*.json"):
            r = json.loads(f.read_text(encoding="utf-8"))
            for it in r.get("items", []):
                ls = [{"id": l["id"], "strength": l["strength"]} for l in it.get("loras", []) if l["id"] != LENOVO]
                if it.get("file") and it.get("seed") and int(it["seed"]) < 2**31 and len(ls) < 4 and all(lib.get(l["id"]) for l in ls) and not L.adult_ok(it["prompt"]):
                    pool.append({"from": it["file"], "moods": r.get("moods"), "prompt": it["prompt"], "loras": ls,
                                 "seed": int(it["seed"]), "size": f"{it.get('width', 1024)}x{it.get('height', 1024)}"})
        random.shuffle(pool)
        plan = [{**p, "lenovo_side": random.choice("AB")} for p in pool[:a.n]]
        keyf.write_text(json.dumps(plan, indent=1, ensure_ascii=False), encoding="utf-8")
    pid = L.new_playground(MODEL)
    for i, p in enumerate(plan, 1):
        for side in "AB":
            dst = out / f"pair_{i:02d}_{side}.png"
            if dst.exists():
                continue
            loras = list(p["loras"])
            if side == p["lenovo_side"]:
                loras.append({"id": LENOVO, "strength": 2.0})
            try:
                shutil.copyfile(L.render(pid, MODEL, p["prompt"], loras, p["size"], seed=p["seed"]), dst)
                L.log("done", dst.name)
            except Exception as e:  # one bad picture does not end the test
                body = e.read()[:300] if hasattr(e, "read") else ""
                L.log("FAILED", dst.name, e, body)
    print(out)


if __name__ == "__main__":
    main()
