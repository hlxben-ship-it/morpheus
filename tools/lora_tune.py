"""A/B renders for one library LoRA: several prompt variants x several seeds, plus a contact sheet (skill tune_lora).

Talks to the RUNNING Morpheus server through tools/lora_examples.py (one throwaway playground, one render at a time, waits while
the server is busy or Wow.exe runs; prompts that look like they involve minors are never rendered). Resumable: a picture that
exists is skipped.

    .venv/Scripts/python.exe tools/lora_tune.py --id act_rear_admiral --variants variants.json [--seeds 101,202,303]
        [--strength 0.9] [--size 1536x1024] [--model muse_krea2] [--out DIR]

variants.json: {"label": "full prompt", ...}. Writes DIR/<label>_<seed>.png and DIR/sheet.png (a row per label, a column per seed).
Default DIR: output/lora_tune/<id>.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import lora_examples as L  # noqa: E402


def sheet(out: Path, labels: list, seeds: list) -> Path:
    from PIL import Image, ImageDraw
    W, H, T = 640, 427, 28
    img = Image.new("RGB", (W * len(seeds), (H + T) * len(labels)), (17, 17, 17))
    dr = ImageDraw.Draw(img)
    for r, lab in enumerate(labels):
        dr.text((8, r * (H + T) + 8), lab, fill=(230, 230, 230))
        for c, sd in enumerate(seeds):
            f = out / f"{lab}_{sd}.png"
            if f.exists():
                img.paste(Image.open(f).convert("RGB").resize((W, H)), (c * W, r * (H + T) + T))
    dst = out / "sheet.png"
    img.save(dst)
    return dst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", required=True)
    ap.add_argument("--variants", required=True)
    ap.add_argument("--seeds", default="101,202,303")
    ap.add_argument("--strength", type=float, default=0.9)
    ap.add_argument("--size", default="1536x1024")
    ap.add_argument("--model", default="muse_krea2")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    out = Path(a.out) if a.out else ROOT / "output" / "lora_tune" / a.id
    out.mkdir(parents=True, exist_ok=True)
    variants = json.loads(Path(a.variants).read_text(encoding="utf-8"))
    seeds = [int(x) for x in a.seeds.split(",")]
    for lab, pr in variants.items():
        why = L.adult_ok(pr)
        if why:
            sys.exit(f"{lab}: not rendered, {why}")
    pid = L.new_playground(a.model)
    for lab, pr in variants.items():
        for sd in seeds:
            dst = out / f"{lab}_{sd}.png"
            if dst.exists():
                continue
            shutil.copyfile(L.render(pid, a.model, pr, [{"id": a.id, "strength": a.strength}], a.size, seed=sd), dst)
            L.log("done", dst.name)
    print(sheet(out, list(variants), seeds))


if __name__ == "__main__":
    main()
