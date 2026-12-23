"""H3 speed night 4: Helena's start picture(s), dressed, dancing, through Morpheus' own Krea 2 path. python bench/h3night4/start_picture.py [seed ...]"""
import shutil, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
import mansion
from engine import wsl_runner
OUT = ROOT / "output/bench/h3night4"
PROMPT = ("A photorealistic full-body photo of a 22 year old woman with long loose blonde hair with darker roots, light freckles and wide blue eyes, "
          "dancing in a bright dance studio. She wears a dark green knitted sweater, high-waisted blue jeans and white sneakers. One arm is raised, "
          "her weight on one leg, mid-step, hair swinging, smiling. Wooden floor, large windows, soft daylight, brick wall in the background. "
          "Her whole body from head to shoes is in the frame.")
if __name__ == "__main__":
    size = next((s for s in mansion.im.get("muse_krea2")["sizes"] if "832" in str(s) or "3:4" in str(s)), None)
    print("sizes", mansion.im.get("muse_krea2")["sizes"], "->", size, flush=True)
    for seed in [int(x) for x in sys.argv[1:]] or [41, 42, 43]:
        snap = mansion.snapshot({"id": "helena", "prompt": PROMPT, "seed": seed, "size": size})
        t = time.time(); ev = wsl_runner.run(mansion.worker_job(snap), lambda e: None, lambda: False, keep_warm=120)
        dst = OUT / f"start_{seed}.png"; shutil.copy(ev["file"], dst); print(dst, round(time.time() - t), "s", flush=True)
    wsl_runner.release()
