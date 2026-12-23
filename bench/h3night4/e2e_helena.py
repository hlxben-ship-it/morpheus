"""From Windows: the Helena shot through Morpheus' own path (engine/wsl_runner -> warm worker), cold + warm.   .venv/Scripts/python.exe bench/h3night4/e2e_helena.py"""
import json, shutil, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from engine import wsl_runner
H = ROOT / "bench/h3tune"; clips = json.loads((H / "clips.json").read_text(encoding="utf-8")); pic = str(H / "in/helena_start.png").replace("\\", "/")
s = {"model_type": json.loads((ROOT / "bench/h3night4/model.json").read_text())["eros"], "prompt": clips["_helena"], "image_prompt_type": "S", "image_start": pic, "image_refs": [pic], "video_prompt_type": "I", "seed": 20261112, "num_inference_steps": 8,
     "sample_solver": "euler", "guidance_scale": 1.0, "guidance_phases": 1, "force_fps": 24, "multi_prompts_gen_type": "FG", "config": "distilled_4b,int8_convrot", "attention_sparsity": 1.3, **clips["helena"]}
for i in ("cold", "warm"):
    t = time.time(); ev = wsl_runner.run({"kind": "render", "settings": s}, lambda e: None, lambda: False, keep_warm=60)
    print(i, "wall", round(time.time() - t, 1), {k: ev.get(k) for k in ("event", "seconds", "vram_peak_gb", "ram_peak_gb", "file", "message")}, flush=True)
    if ev.get("file"): shutil.copy(ev["file"], ROOT / f"output/bench/h3night4/helena_worker_{i}.mp4")
wsl_runner.release()
