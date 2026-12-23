"""Variant files for speed night 4: python mkv.py name '{"json": "merged over the production stack"}' 'note'"""
import json, sys
from pathlib import Path
name, extra, note = sys.argv[1], json.loads(sys.argv[2] or "{}"), sys.argv[3]
v = {"name": name, "python": "/root/venv10/bin/python", "refset": "helena", "model": "eros", "clip": "helena", "cli": {"perc-reserved-mem-max": 0.05, "preload": 0},
     "hooks": ["hooks/gguf_triton.py", "hooks/sol_kernel.py", "hooks/sol_route.py", "hooks/int8_backend.py"], "int8_kernels": "triton", "repeat": 1, "ref": "hb_base", "note": note}
add = extra.pop("add_hooks", []); v.update(extra); v["hooks"] = v["hooks"] + [f"hooks/{h}.py" for h in add]
if name == "hb_base": v.pop("ref")
(Path(__file__).parents[1] / "h3tune/variants" / f"{name}.json").write_text(json.dumps(v, indent=1), encoding="utf-8"); print(name)
