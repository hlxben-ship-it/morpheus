"""One example picture per library LoRA, made with its example prompt (Glia seed lora_library_order, the user's night task 2026-12-10).

Talks to the RUNNING Morpheus server (the Image Playground API), never to the GPU directly: one throwaway playground, one render
at a time, results copied to output/lora_examples/<LoRA name>.png (a slider LoRA: <name>_1..4.png at four strengths). Characters
(Mansion / Yumeko) are left out, video LoRAs (MiniMax H3) cannot make a still. Resumable: a picture that exists is skipped.
Waits while the server is busy or Wow.exe is running. Prompts that look like they involve minors are never rendered.

    .venv/Scripts/python.exe tools/lora_examples.py [--only "name part"] [--phase krea2|qwen|h3]
"""
import argparse
import base64
import io
import json
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import lora_library as lib  # noqa: E402

BASE = "http://127.0.0.1:5196"
OUT = ROOT / "output" / "lora_examples"
PLAY = ROOT / "output" / "playground"
SEED = 20261210
ILLEGAL = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
MINOR = re.compile(r"\b(child|children|kid|kids|minor|minors|underage|under-age|teen|teens|teenage|teenager|loli|lolita|shota|preteen|pre-teen|"
                   r"schoolgirl|school girl|schoolboy|school uniform|classroom|little girl|young girl|childlike|baby face|babyface|"
                   r"jailbait|middle school|high school|junior high)\b", re.I)
AGE = re.compile(r"\b(\d{1,2})[\s-]*(?:year|yr)s?[\s-]*old\b", re.I)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def call(path: str, body=None, timeout=120):
    req = urllib.request.Request(BASE + path, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"} if body is not None else {})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def wow_running() -> bool:
    try:
        return "wow.exe" in subprocess.run(["tasklist"], capture_output=True, text=True).stdout.lower()
    except OSError:
        return False


def wait_free() -> None:
    """Block while the user uses the GPU: a job on the server, or the game."""
    waited = 0
    while True:
        try:
            st = call("/api/status", timeout=20)
            if not st.get("busy") and not st.get("jobs") and not wow_running():
                return
            why = "game running" if wow_running() else "server busy"
        except Exception as e:  # server restarting
            why = f"server not reachable ({type(e).__name__})"
        if waited % 300 == 0:
            log("waiting:", why)
        time.sleep(20)
        waited += 20


def adult_ok(prompt: str) -> str | None:
    """None when fine, else the reason to skip."""
    m = MINOR.search(prompt)
    if m:
        return f"prompt mentions '{m.group(0)}'"
    for a in AGE.findall(prompt):
        if int(a) < 18:
            return f"prompt names age {a}"
    return None


def safe_name(name: str) -> str:
    return ILLEGAL.sub("", name).strip(" .")[:110] or "lora"


def prompt_for(e: dict) -> tuple:
    """(prompt, where it came from)."""
    if e.get("prompt"):
        return e["prompt"], "example prompt"
    ex = (e.get("example") or {}).get("prompt")
    if ex:
        return ex, "example prompt (page)"
    kw = e.get("keywords", "").strip()
    when = (e.get("when") or (e.get("suggested") or {}).get("when") or lib.first_sentence(e.get("info"))).strip()
    if when or kw:
        return f"{kw + '. ' if kw else ''}A photorealistic picture of an adult woman. {when}".strip(), "SYNTHESIZED from when + trigger (no example prompt)"
    return "", "none"


SCENES = ["in a sunlit hotel room by a window, dark hair, soft daylight", "on a wooden terrace at golden hour, blonde hair, warm evening light",
          "in a dim bedroom lit by a small bedside lamp, red hair", "in a bright modern kitchen in the morning, brown hair, natural light",
          "in a living room on a grey sofa, black hair, cool window light", "in a bathroom with white tiles, wet hair, soft diffuse light"]


def prompt2_for(e: dict) -> tuple:
    """The second motif: the saved second prompt, else one built from trigger + when with a clearly different scene."""
    if e.get("prompt2"):
        return e["prompt2"], "second example prompt"
    kw = e.get("keywords", "").strip()
    when = (e.get("when") or (e.get("suggested") or {}).get("when") or "").strip()
    if when or kw:
        scene = SCENES[sum(map(ord, e["id"])) % len(SCENES)]
        return (f"{kw + '. ' if kw else ''}Photo of an adult woman {scene}, shot from a different angle than usual, natural skin. {when}".strip(),
                "SYNTHESIZED second motif (no second example prompt)")
    return "", "none"


def slider_points(e: dict) -> list:
    lo, hi = float(e["strength_min"]), float(e["strength_max"])
    return [round(lo + (hi - lo) * i / 3, 1) for i in range(4)]


def new_playground(model: str) -> str:
    """A bare image playground, written to disk here (the server reads it from there); it is not a Studio tile and never shows
    in the Studio list. Settings go through the server's own save, so every rule there applies."""
    import image_playground
    pid = image_playground.new({})["id"]
    call("/api/image_playground/save", {"id": pid, "model": model})
    return pid


def render(pid: str, model: str, prompt: str, loras: list, size: str, seed: int = SEED, inputs: dict | None = None, extra: dict | None = None) -> Path:
    """One render on the playground; returns the picture's path (inside the playground folder)."""
    slots = (loras + [{"id": "", "strength": 1.0}] * 4)[:4]
    body = {"id": pid, "model": model, "prompt": prompt, "seed": seed, "size": size, "count": 1, "loras": slots}
    if extra:
        body["params"] = extra
    call("/api/image_playground/save", body)
    for slot, data in (inputs or {}).items():
        call("/api/image_playground/input", {"id": pid, "slot": slot, "data": data})
    wait_free()
    job = call("/api/image_playground/render", {"id": pid, "background": True})["job"]
    t0 = time.time()
    while True:
        time.sleep(4)
        try:
            j = call(f"/api/job/{job}", timeout=30)
        except Exception:
            if time.time() - t0 > 1800:
                raise RuntimeError("the server stopped answering")
            continue
        if j.get("state") == "done":
            return PLAY / pid / j["result"]["images"][0]["image"]
        if j.get("state") == "error":
            raise RuntimeError(j.get("error") or "render error")
        if time.time() - t0 > 1500:
            raise RuntimeError("render took longer than 25 minutes")


def data_url(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()


def size_for(e: dict, model_sizes: list, default: str) -> str:
    s = str(((e.get("example") or {}).get("size")) or "")
    m = re.match(r"(\d+)x(\d+)", s)
    if m and int(m.group(1)) > int(m.group(2)) * 1.2:
        wide = [x for x in model_sizes if int(x.split("x")[0]) > int(x.split("x")[1]) * 1.2]
        if wide:
            return wide[0]
    return default


class Run:
    def __init__(self):
        OUT.mkdir(parents=True, exist_ok=True)
        self.rows = []
        self.names = {}

    def filename(self, e: dict, family_dups: set) -> str:
        base = safe_name(e["name"])
        return f"{base} ({lib.FAMILIES.get(e['family'], e['family'])})" if e["name"].lower() in family_dups else base

    def record(self, e, status, files=(), prompt_src="", prompt="", note=""):
        self.rows.append({"name": e["name"], "family": e["family"], "category": e.get("category"), "status": status, "files": list(files),
                          "prompt_source": prompt_src, "prompt": prompt, "note": note})
        log(f"{e['name']}: {status} {note}")
        (OUT / "_results.json").write_text(json.dumps(self.rows, indent=1, ensure_ascii=False), encoding="utf-8")

    def one(self, e, pid, model, sizes, default_size, fixed_slots=(), inputs=None, extra=None, edit=False):
        prompt, src = (prompt2_for(e) if self.second else prompt_for(e))
        who = None
        if self.chars and prompt:  # --character: a random Mansion character (Krea 2) joins, its trigger words open the prompt
            import random
            who = random.Random(e["id"] + ("#2" if self.second else "")).choice(self.chars)
            fixed_slots = list(fixed_slots) + [{"id": who["id"], "strength": float(who["strength_max"])}]
            prompt = f"{who.get('keywords', '').strip()}. {prompt}"
            src += f" + character {who['name']}"
        if not prompt:
            return self.record(e, "skipped", note="no prompt and nothing to build one from")
        why = adult_ok(prompt)
        if why:
            return self.record(e, "skipped", prompt_src=src, prompt=prompt, note=f"not rendered: {why}")
        slider = e.get("category") == "slider"
        points = slider_points(e) if slider else [round((float(e["strength_min"]) + float(e["strength_max"])) / 2, 2)]
        base = self.names[e["id"]]
        files = []
        for i, s in enumerate(points, 1):
            dst = OUT / (f"{base}_{i}.png" if slider else f"{base}.png")
            files.append(dst.name)
            if dst.exists():
                continue
            attempt = 0
            while attempt < 3:
                attempt += 1
                try:
                    pic = render(pid, model, prompt, list(fixed_slots) + [{"id": e["id"], "strength": s}], size_for(e, sizes, default_size),
                                 inputs=inputs, extra=extra)
                    shutil.copyfile(pic, dst)
                    break
                except Exception as err:  # low memory kill, a restart: wait and try again
                    log(f"  {e['name']} attempt {attempt}: {err}")
                    if "RAM free" in str(err):  # not the render's fault: wait for memory, do not use up an attempt
                        attempt -= 1
                        time.sleep(180)
                        continue
                    time.sleep(60)
            if not dst.exists():
                return self.record(e, "failed", files[:-1] if files else [], src, prompt, "three attempts failed")
        self.record(e, "ok", files, src, prompt, ("strengths " + ", ".join(map(str, points))) if slider else f"strength {points[0]}")

    def krea2(self):
        entries = [e for e in lib.entries() if e["family"] == "krea2" and not e.get("link_key") and e.get("category") not in ("character", "tool")]
        for e in lib.entries():
            if e["family"] == "krea2" and e.get("category") == "tool":
                self.record(e, "skipped", note="edit helper: needs reference pictures (see the qwen phase notes)")
        pid = new_playground("muse_krea2")
        try:
            for e in entries:
                if self.only and self.only not in e["name"].lower():
                    continue
                self.one(e, pid, "muse_krea2", ["1024x1024", "1024x1536", "1536x1024"], "1024x1536")
        finally:
            self.cleanup(pid)

    def qwen(self):
        entries = [e for e in lib.entries() if e["family"] == "qwen_edit" and not e.get("link_key") and e.get("category") != "character"
                   and e["id"] != "qwen_lightning_4step"]
        for e in lib.entries():
            if e["id"] == "qwen_lightning_4step":
                self.record(e, "skipped", note="built-in speed LoRA (it is in every Qwen render already), no example of its own")
        # sources: one normal photo, one anime picture (made with Muse), one blurred copy of the photo
        src_dir = OUT / "_sources"
        src_dir.mkdir(exist_ok=True)
        srcs = {"photo": src_dir / "photo.png", "anime": src_dir / "anime.png", "blur": src_dir / "blur.png"}
        pid = new_playground("muse_krea2")
        try:
            if not srcs["photo"].exists():
                shutil.copyfile(render(pid, "muse_krea2", "Photo of an adult woman, about 28 years old, in a simple white summer dress, standing in a bright living room, "
                                       "full body, natural light, sharp focus.", [], "1024x1536"), srcs["photo"])
            if not srcs["anime"].exists():
                shutil.copyfile(render(pid, "muse_krea2", "Anime illustration of an adult woman with long pink hair in a white dress, standing in a living room, "
                                       "2D cel shading, clean lineart, flat colours.", [], "1024x1536"), srcs["anime"])
        finally:
            self.cleanup(pid)
        from PIL import Image, ImageFilter
        if not srcs["blur"].exists():
            im = Image.open(srcs["photo"]).convert("RGB")
            im.resize((im.width // 4, im.height // 4)).filter(ImageFilter.GaussianBlur(1.5)).resize(im.size).save(srcs["blur"])
        pid = new_playground("qwen_edit_2511")
        try:
            light = next((x for x in lib.entries() if x["id"] == "qwen_lightning_4step"), None)
            fixed = [{"id": light["id"], "strength": 1.0}] if light else []
            for e in entries:
                if self.only and self.only not in e["name"].lower():
                    continue
                low = (e["name"] + " " + e.get("info", "")).lower()
                src = "anime" if ("anime" in low or "2real" in low) else "blur" if ("unblur" in low or "upscale" in low) else "photo"
                self.one(e, pid, "qwen_edit_2511", ["1024x1024", "832x1216", "1216x832"], "832x1216", fixed_slots=fixed,
                         inputs={0: data_url(srcs[src])})
                if self.rows and self.rows[-1]["name"] == e["name"]:
                    self.rows[-1]["note"] += f" (edit of the {src} source picture)"
        finally:
            self.cleanup(pid)

    def h3(self):
        entries = [e for e in lib.entries() if e["family"] == "h3_image" and not e.get("link_key") and e.get("category") != "character"]
        pid = new_playground("h3_image")
        try:
            for e in entries:
                if self.only and self.only not in e["name"].lower():
                    continue
                self.one(e, pid, "h3_image", ["2048x2048", "2368x1760", "1760x2368"], "1760x2368")
        finally:
            self.cleanup(pid)

    def cleanup(self, pid: str):
        """The throwaway playground goes (its pictures were copied); nothing of the user's is touched."""
        try:
            call("/api/playground/delete", {"id": pid, "confirm": True})
        except Exception as e:
            log("could not delete the playground", pid, e)
        d = PLAY / pid
        if d.is_dir() and d.parent == PLAY and (d / "playground.json").is_file():
            shutil.rmtree(d, ignore_errors=True)

    def index(self):
        for e in lib.entries():
            if e["family"] == "minimax_h3":
                self.rows.append({"name": e["name"], "family": e["family"], "category": e.get("category"), "status": "skipped", "files": [],
                                  "prompt_source": "", "prompt": "", "note": "video LoRA: no still picture"})
        lines = ["# LoRA example pictures", "", f"Made {time.strftime('%Y-%m-%d %H:%M')} with the saved example prompt, fixed seed {SEED}, "
                 "one LoRA per picture. Sliders: four strengths (_1 lowest … _4 highest). Characters and video LoRAs are not included.", "",
                 "| LoRA | family | status | file(s) | prompt from | note |", "|---|---|---|---|---|---|"]
        for r in self.rows:
            lines.append(f"| {r['name']} | {lib.FAMILIES.get(r['family'], r['family'])} | {r['status']} | {', '.join(r['files'])} | {r['prompt_source']} | {r['note']} |")
        (OUT / "_index.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--character", action="store_true", help="Krea 2 only: add a random Mansion character to every picture, into output/lora_examples_character")
    ap.add_argument("--second", action="store_true", help="with --character: use the second example prompt, into output/lora_examples_character_2")
    ap.add_argument("--phase", default="all", choices=["all", "krea2", "qwen", "h3"])
    a = ap.parse_args()
    r = Run()
    r.only = a.only.lower()
    r.chars = []
    r.second = a.second
    if a.character:
        global OUT
        OUT = ROOT / "output" / ("lora_examples_character_2" if a.second else "lora_examples_character")
        OUT.mkdir(parents=True, exist_ok=True)
        r.chars = [e for e in lib.entries() if e["family"] == "krea2" and str(e.get("link_key", "")).startswith("mansion-") and e.get("keywords")]
        log("characters:", len(r.chars))
        a.phase = "krea2"
    # names first, so duplicates (the same name in two families) get the family in brackets
    own = [e for e in lib.entries() if not e.get("link_key") and e.get("category") != "character"]
    seen, dups = set(), set()
    for e in own:
        (dups if e["name"].lower() in seen else seen).add(e["name"].lower())
    r.names = {e["id"]: r.filename(e, dups) for e in own}
    for phase in ("krea2", "qwen", "h3"):
        if a.phase in ("all", phase):
            log("phase", phase)
            getattr(r, phase)()
    r.index()
    log("done:", OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
