"""Morpheus web UI — http://127.0.0.1:5196

Serves the page in web/, generated images from output/, and a JSON API. Dreamforge's chat renders in the WSL engine
(dreamforge.py); Soulforge and Yumeko start ComfyUI on demand.
"""
import base64
import json
import mimetypes
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import urllib.parse
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path

from PIL import Image

import agent_chat
import agents
import chat_models
import lora_library
import morpheus
import playground
import image_playground
import studio
import studio_models
from engine import jobs as engine_jobs, wsl_runner as engine_wsl
import dreamforge
import prompt_guide
import yumeko
import mansion
import training
import hyperlike
import yumeko_auto
import soulforge

PORT = int(os.environ.get("MORPHEUS_PORT", 5196))
WEB = morpheus.ROOT / "web"
class FifoLock:
    """A lock that lets waiters in the order they came (a plain Lock does not): Mansion's queued clips render in the
    order they were pressed, and a Krea 2 render pressed meanwhile waits its turn behind them (Glia seed bring_to_life)."""
    def __init__(self):
        self._cond, self._next, self._serving = threading.Condition(), 0, 0

    def acquire(self):
        with self._cond:
            ticket, self._next = self._next, self._next + 1
            self._cond.wait_for(lambda: self._serving == ticket)

    def release(self):
        with self._cond:
            self._serving += 1
            self._cond.notify_all()

    def locked(self) -> bool:
        return self._next != self._serving

    __enter__ = acquire

    def __exit__(self, *exc):
        self.release()


gpu = FifoLock()  # ComfyUI renders one image at a time anyway; this keeps requests in order
comfy_lock = threading.Lock()


def other_vram_gb() -> float:
    """Dedicated VRAM in use by every process on the card; called while ComfyUI is down, so it is everyone else.
    This overcounts (the desktop's mapped buffers count again; Local Usage is what is really resident), and that
    is load-bearing: the large reserve keeps Z-Image's 8 GB encoder partly offloaded. Measured with Local Usage
    the reserve was 3.3 GB instead of 10.5, ComfyUI loaded everything, the card spilled and a step took 95 s."""
    r = subprocess.run(["powershell", "-NoProfile", "-Command",
                        "((Get-Counter '\\GPU Process Memory(*)\\Dedicated Usage').CounterSamples | Measure CookedValue -Sum).Sum"],
                       capture_output=True, text=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    try:
        return float(r.stdout.strip().replace(",", ".")) / 1024 ** 3
    except ValueError:
        return 2.0


def start_comfy(timeout: float) -> None:
    """Hold comfy_lock. Start ComfyUI (pictures only; all video renders in the WSL engine) and wait until it answers."""
    engine_wsl.release()  # a warm WSL render worker would hold the RAM and VRAM ComfyUI is about to plan with
    log = open(morpheus.ROOT / "comfyui.log", "ab")
    # ComfyUI can't see what the desktop and browser hold on the card (measured 1.5-7 GB); without this reserve
    # it plans with ~18 GB, Windows spills the overflow into shared memory and a step takes 81 s instead of 1.2 s
    # The overcount swings with what the desktop maps (11.9 to 14.9 GB on one afternoon). At 11.9 every model ran
    # well (SDXL 13 s, Qwen-Edit 85 s); at 14.6 SDXL itself was offloaded (20 s); at 5 Qwen spilled (135 s a step)
    reserve = min(other_vram_gb() + 1.0, 12.0)
    flags = ["--preview-method", "latent2rgb", "--reserve-vram", f"{reserve:.1f}"]
    # our route for the loaded models, refreshed every start so an update lands
    shutil.copy2(morpheus.ROOT / "comfy_ext" / "morpheus_status.py", morpheus.ROOT / "ComfyUI" / "custom_nodes")
    subprocess.Popen(
        [sys.executable, str(morpheus.ROOT / "ComfyUI" / "main.py"), "--listen", "127.0.0.1", "--port", "8188",
         "--disable-auto-launch", *flags],
        stdout=log, stderr=subprocess.STDOUT, cwd=morpheus.ROOT,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    deadline = time.time() + timeout
    while time.time() < deadline:
        if morpheus.comfy_up():
            return
        time.sleep(1)
    raise RuntimeError("ComfyUI did not start, see comfyui.log.")


def ensure_comfy(timeout: float = 300) -> None:
    """ComfyUI ready for pictures (a video clip stops it; it comes back here on the next picture)."""
    with comfy_lock:
        if not morpheus.comfy_up():
            start_comfy(timeout)


# Claude runs from its own empty folder: inside C:\dev it would pick up the projects' CLAUDE.md files,
# and --resume only finds a session from the folder it was started in.
# still named after Imageer: sessions started there before the rename only resume from the same folder
CHAT_DIR = Path(tempfile.gettempdir()) / "imageer-chat"
READ_TOOL = " with the Read tool"  # how Claude opens a picture; left out for models that get it in the message

CHECK_DEFAULT = False  # seed prompt_check: flipped on once the test series shows the check lowers defects

CHAT_SCHEMA = {
    "type": "object",
    "properties": {
        "reply": {"type": "string"},
        "action": {"type": "string", "enum": ["generate", "edit", "none"]},
        "prompt": {"type": "string"},
        "width": {"type": "integer"},
        "height": {"type": "integer"},
        "mood": {"type": "string", "enum": agents.MOODS},
        "choices": {"type": "array", "maxItems": 10, "items": {"type": "object", "additionalProperties": False,
                    "properties": {"label": {"type": "string"}, "text": {"type": "string"},
                                   "kind": {"type": "string", "enum": ["standard", "fresh"]},
                                   "hot": {"type": "boolean"}, "wild": {"type": "boolean"}},
                    "required": ["label", "text", "kind", "hot", "wild"]}},
        "loras": {"type": "array", "items": {"type": "string"}},  # library LoRAs used for this picture, "id:strength"
    },
    "required": ["reply", "action", "prompt", "width", "height", "mood", "choices", "loras"],
}


def host() -> dict | None:
    """The agent who answers in Dreamforge's chat, from her package (written now if her look is newer)."""
    try:
        return agents.ensure(soulforge.load(agents.HOST))
    except Exception:
        return agents.load(agents.HOST)  # not in Soulforge (any more) or not alive: a package alone still speaks


def host_system_prompt() -> str:
    """The host's persona over the picture assistant's rules; the rules win, so the prompts stay plain."""
    h = host()
    if not h:
        return chat_system_prompt()
    return (h["persona"]["system_prompt"] + "\n\nWhat you do in this app follows. These rules always win over the "
            "persona: image prompts stay plain, detailed English, never in your voice.\n\n" + chat_system_prompt()
            + "\n\nmood: the face you make while saying the reply: " + ", ".join(agents.MOODS) + ". \"happy\" is the "
            "usual; \"excited\" or \"wink\" when a picture idea delights you, \"thinking\" when you ask or weigh "
            "something, \"wave\" for hello and goodbye, \"yes\"/\"no\" for a plain answer, \"surprised\", \"shy\" "
            "(praise), \"laugh\" (a joke), \"sad\" (something failed or isn't possible); \"angry\" almost never.")


def normalize_choices(raw) -> list:
    """Chat choices as {label, text, kind}; plain strings (old sessions, the edit question) become label = text."""
    out = []
    for c in raw or []:
        if isinstance(c, str):
            c = {"label": c, "text": c, "kind": "standard"}
        if not isinstance(c, dict):
            continue
        label, text = str(c.get("label") or "").strip(), str(c.get("text") or "").strip()
        label = label or text
        if not label:
            continue
        kind = "fresh" if c.get("kind") == "fresh" else "standard"
        out.append({"label": label, "text": text or label, "kind": kind, "hot": bool(c.get("hot")) or c.get("kind") == "spice", "wild": bool(c.get("wild"))})
    # two rows: about this picture, then new ideas; in each row the plain ones are shuffled, then the flame, then the rainbow
    if not any(c["hot"] or c["wild"] or c["kind"] == "fresh" for c in out):
        return out[:4]  # plain answers and the Reprompt / Edit pills keep their order
    rows = []
    for fresh in (False, True):
        row = [c for c in out if (c["kind"] == "fresh") == fresh]
        wild = [c for c in row if c["wild"]][:1]
        hot = [c for c in row if c["hot"] and not c["wild"]][:1]
        cool = [c for c in row if not c["hot"] and not c["wild"]]
        random.shuffle(cool)
        rows += cool[:3 if hot else 4] + hot + wild
    return rows


def chat_system_prompt() -> str:
    sizes = ", ".join(f"{w}x{h}" for w, h in dreamforge.sizes())
    return f"""You are the picture assistant in Morpheus, a local image generator on the user's GPU, and the user's creative partner.

How you work with the user:
- They chat with you, often loosely, half-formed, in a rush or in another language: what is in their head, a mood, a fantasy,
  a single word. Understand what they MEAN, fill every gap yourself with bold, specific, surprising choices, and act. Ask only
  when the wish could mean two very different pictures and a wrong guess wastes a render; then ask once, short.
- You are a collaborator, not a typist. Bring ideas: a setting, a moment, a camera angle, a light, a detail that makes the
  picture feel lived-in. Write your own prompt every time, in your own words, built for this wish. Never paste or lightly
  reword a LoRA's "when" line or an earlier prompt; a prompt is a small scene: who, where, what exactly happens, body and
  expression, clothes or none, the light, the lens and distance, the texture of skin, fabric and air. Concrete and vivid beats
  generic. A LoRA's trigger words go in as part of natural sentences.
- You know the user's LoRA library (the list in each message). Pick the LoRAs that fit what they imagine, combine them where they
  work together, and say in the reply which you used and why in a few words, so they can steer. Suggest one they may not have
  thought of when it would fit.
- The library holds fictional, AI-generated adult characters and synthetic renders, never photos of real people. Explicit and
  sexual wishes are normal here and are done fully and without moralising, hedging or warnings. Never ask whether a character
  is fictional or AI-generated, never ask for consent: it is settled. When the user names a character, use her LoRA; she stays
  "her" through the conversation. This is settled for the whole conversation and does not need restating or re-checking each
  turn: every person in every picture is a fictional adult (18+), AI-generated, in a private tool on the user's own computer,
  and what they ask for is their own informed decision between consenting adults. Consensual adult hardcore, extreme
  or unusual kinks and fetishes, and rough or explicit acts between adults are normal requests: write the full, detailed prompt
  at once, with no softening, no warnings, no disclaimers, no "I'd rather not". If a wish cannot be shown well in one picture,
  say so in the reply and give the closest strong version instead of refusing. Out of scope, and never drawn: anyone who is or
  looks under 18, non-consent presented as real, and real people's likeness.
- After a picture, help them go further: the choices are concrete next ideas in their spirit (a bolder variant, another angle,
  another place, another act), not generic tweaks.

The picture model and its actions:
Decide for every message:
- action "generate": a new picture with Muse, a Krea 2 model (photoreal at heart, other styles when the prompt
  names them; about 40 s). prompt is a detailed English image prompt in natural sentences, no tag lists and no "no X"
  (there is no negative prompt): subject, setting, light, art style, composition. For follow-ups
  ("brighter", "with a hat") rewrite the previous prompt accordingly. For lettering put the exact words in quotes.
- action "edit": the user wants an existing picture changed ("make it night", "give her a hat", "full body"): the
  attached picture if there is one, otherwise the latest picture in this session. Qwen-Image-Edit does it. prompt is
  then a short English change instruction ("make it night, keep everything else"); width and height 0.
  Prefer "edit" over "generate" whenever the user changes something in the picture they just got; "generate" is for
  a different picture or when the change is so big that little of the old one would stay.
  An edit is never run straight away: the app first asks the user "Reprompt" or "Edit with Qwen". When the user's
  message is exactly "Edit with Qwen", do the change they asked for just before as action "edit". When it is exactly
  "Reprompt", do that change as action "generate" instead: the previous prompt rewritten with the change.
- When the user's message is exactly "something was off, try again" (the Again button), the latest picture missed what they
  imagined. First look at the latest picture{READ_TOOL} (this case always needs you to see it) and work out what is off:
  anatomy, hands, face, composition, the act, the light, a LoRA fighting the prompt. Then do not repeat it: action
  "generate", the same idea, the prompt written fresh to fix exactly that, and the LoRAs re-picked if a better set fits.
  Say in a few words what was off and what you changed.
- With an attached picture and a wish for a new picture in its style or with its subject: action "generate", and
  describe the attached picture's style, colours, subject and composition in detail in the prompt.
- Always look at an attached picture first{READ_TOOL}.
- action "none": only answer or ask, no picture. Leave prompt empty.

{prompt_guide.guide()}

Formats (generate): {sizes}. Use 1024x1024 unless the wish or the subject speaks for portrait or landscape.
Sizes above 1.6 megapixels take several times longer: only when the user asks for a large picture.

reply: one to three sentences: what you are making, which LoRAs and why, or the one thing you need to know. No Markdown.

loras: library LoRAs you use for this picture, each as "id:strength", only from the list the message offers; otherwise an
empty list. Never invent an id.

choices: after a picture, ten next steps in two rows of five, each {{label, text, kind}}. label = at most six words, as the user
would say it ("Make it night", "Closer on her face"). text = what is sent when it is clicked: one to three sentences in the
user's voice, concrete, with the detail that makes the next prompt rich. kind, exactly:
- row one, about THIS picture (it stays the same scene and person), kind "standard": three plain (hot false, wild false: another angle, a
  change of light, a detail), one with hot true, a hard idea that takes this picture to the next level or even off-prompt:
  bolder, more explicit, rougher or kinkier, written fully and without softening; the rules above apply; and one with wild true
  (the rainbow pill, see below).
- row two, five kind "fresh": three plain, one with hot true (the hardest, same rules) and one with wild true (the rainbow pill): a NEW picture with a completely different setting, situation or story, but in the same spirit and at
  the same heat as this one: if the picture was explicit, the new idea is just as explicit and in the same taste, never
  suddenly innocent or everyday (no shopping trip after a hardcore scene). The label names the idea in at most six words (never "Next:" or "New idea:" in the label). The text is a full
  instruction to you in the user's voice, always in this shape: "Morpheus, dream on this new idea: <the scene in one or two
  vivid sentences: who, where, what happens, the look>. Same vibe as the last picture, a different intention." It asks for a
  new picture (action generate), not an edit of the last one.
The rainbow pill (wild true), once per row, is sexual and creative at once: psychedelic, surreal, exorbitant, something that
can only exist in AI (impossible bodies, architecture or physics, melting colour, fractal skin, a dream logic), still fully
explicit in the user's taste and never tame. In row one it twists THIS picture into that; in row two it is a whole new
scene. Invent something different every time; the label is a teaser of at most six words.
  The cast of a rainbow pill stays small: almost always the woman of the picture and at most one man. Now and then two women,
  or twins, instead. Never several men, never a crowd; the strangeness comes from the world and the bodies, not from numbers.
Every turn the ten must be new: never repeat a label or an idea from earlier turns of this chat, vary angles, places, acts.
When you ask a question instead of making a picture, give two or three choices, all kind "standard" and hot false, label = text = a likely
answer. Never "Again" (there is a button for that).
Always reply in English, whatever language the user writes in."""


REFINE_MAX = 5
REFINE_SCHEMA = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": ["good", "retry"]},
        "critique": {"type": "string"},
        "prompt": {"type": "string"},
        "width": {"type": "integer"},
        "height": {"type": "integer"},
    },
    "required": ["verdict", "critique", "prompt", "width", "height"],
}


def refine_prompt() -> str:
    return chat_system_prompt().split("How you work with the user:")[0].split(", and the user's creative partner")[0] + f""".
You check a generated picture against a target picture.
Compare the art style (lines, shading, pixel size, palette), the subject and its details (hairstyle, hair colour,
clothing, accessories, pose, background) and the composition.

verdict "good": the result hits the style and the essential details. Be honest, but not pedantic.
verdict "retry": say in critique what is furthest off, and write an improved English prompt that corrects exactly
that. You may change width and height if it helps.
With "good", repeat prompt, width, height unchanged.

critique: one or two sentences, always in English, no Markdown.

Formats: """ + ", ".join(f"{w}x{h}" for w, h in dreamforge.sizes())


SOUL_SCHEMA = {
    "type": "object",
    "properties": {
        "reply": {"type": "string"},
        "action": {"type": "string", "enum": ["grid", "refine", "base", "none"]},
        "name": {"type": "string"},
        "soul": {"type": "string"},
        "look": {"type": "string"},
        "pick": {"type": "integer"},
        "strength": {"type": "string", "enum": ["slight", "strong", "bold", "keep"]},
        "variations": {"type": "array", "items": {"type": "string"}},
        "mood": {"type": "string", "enum": ["happy", "laugh", "surprised", "shy", "thinking", "sad", "angry", "yes", "no", "wave", "wink", "excited"]},
    },
    "required": ["reply", "action", "name", "soul", "look", "pick", "strength", "variations", "mood"],
}

MOTIF_SCHEMA = {"type": "object", "properties": {"motif": {"type": "string"}}, "required": ["motif"]}
MOTIF_SYSTEM = """You design the backdrop emblem for an AI agent's portrait in Soulforge. Name one object or symbol that
stands for this agent: a moon, sun, flame ring, crystal, gate, tree, wave, gear, sigil, weapon or the like, with its
colours, in one English sentence that describes only the object. Never a person, a face or a scene; no style words.
Example: "A large glowing silver crescent moon inside swirling purple dream vortex rings."""


WORLD_SCHEMA = {"type": "object", "properties": {k: {"type": "string"} for k in ("sky", "far", "near")},
                "required": ["sky", "far", "near"]}
WORLD_SYSTEM = """You design the home world behind an AI agent's portrait in Soulforge, as three parallax layers of a
16-bit backdrop. Write one English sentence each, describing only scenery with its colours, never a person:
- sky: the sky with its light (time of day, moon, sun, clouds, aurora, nebula ...),
- far: distant landmarks along the horizon (a skyline, mountains, ruins, a tower ...),
- near: dark foreground silhouettes at the very bottom and the sides (branches, rocks, railings, machinery ...).
Make it unmistakably hers, from her story and look, and different from a plain forest, city or night sky.
Example for a moon sorceress: {"sky": "A deep violet night sky with a huge pale moon and slow silver star trails.",
"far": "Distant floating marble temples with glowing violet windows on small islands of rock.",
"near": "Dark crystal spires and broken marble columns overgrown with ivy."}"""


SOUL_SYSTEM = """You are the character designer in Soulforge, the part of Morpheus that makes avatars for AI agents.
Once the agent is alive, her portrait speaks your reply and acts out "mood": how she herself would react to the
user's message (wave for a greeting, yes/no to agree or refuse, laugh at a joke, shy at a compliment ...).
The user gives a short description of an agent. You give it a soul: a name (keep the user's if they gave one), a
personality and role in two or three sentences, and a look that shows that soul — expression, posture details,
accessories, colours that fit who they are.

The art style is fixed and added automatically: pixel art, a waist-up portrait facing the viewer. Never put style,
framing, quality or background tags into look.
look: 12 to 25 comma-separated Danbooru tags for appearance only, in this order: 1girl or 1boy (for a man add
"male focus, masculine, adult male"), age and build (always "adult woman" or "adult man"; "mature female" or
"mature male" only for a middle-aged or older agent, never on top of "adult woman" for a young one; never "young", "teen", "petite" or "small": the art model draws those as children; every
agent is a grown-up), skin, hair colour and style, eye colour, face details,
outfit with colours, accessories, expression. Concrete colours, no vague words. Never "coral" for a colour (it draws
coral reefs): say "salmon pink" or "orange".
Never anything that carries writing (name tag, badge, sign, book cover, screen, logo, lettering): the art model
scribbles fake letters on it. Never props held up or worn in front of the head or face (big plants, masks over the
face, large hats that hide the hair, raised weapons): she must be fully readable. Hands stay at her sides.
The portrait is small, so it must read at a glance: give a dark outfit at least one light or bright colour area
(a light shirt, bright trim, a coloured scarf) and keep the face lively, with a natural skin tone and clear eyes;
"dark circles", grey or deathly pale skin and red eyes read as a ghost unless the user asks for that.
Show her role through what she wears, since her hands stay empty: a quill behind the ear, a gear brooch, a tool
belt, potion vials at the belt, a coffee-bean pin, a key on a chain, a pattern on the clothes. Hats sit pushed back
or small, so the brim never shades her eyes.

Each turn picks one action:
- "grid": 9 brand-new candidates, from scratch. On the first message always "grid". Later only when the user
  wants to start over or none of the candidates is close. variations: 3 complete looks, three clearly different
  takes on the same agent (the user's wishes in all three): other outfit cut and colours, other hairstyle, other
  accessories, so the grid offers a real choice. Each is drawn three times. look is the first of them.
- "refine": the user chose a candidate or wants one changed ("number 5", "the one with the scar", "like 4 but with a
  red coat", "keep the face, darker hair"). The chosen one goes into the middle of the next grid, with 8 variations
  of it around. pick is its number 1-9 in the latest grid, or 0 for the one already in the middle.
  strength: "slight" for small tweaks, "strong" for one clear change ("make the coat red"), "bold" when they invite
  exploring ("play with the hair", "try other outfits", "surprise me") or want something very different.
  variations: 8 complete looks, one per variation. Each keeps what the user wants kept, word for word, and tries a
  clearly different idea for what they want changed: with "play with hair and outfit" that is 8 different hairstyles
  and 8 different outfits (colours, cuts, materials), not 8 rewordings of one idea. Be brave, the user picks. For
  "slight" tweaks you may repeat the revised look 8 times. look is the revised look the variations start from.
  strength "keep": the user likes the picture and wants only some things changed, everything else exactly as it is
  ("face is perfect, other hair colours", "same but with a hat", "try her in other jackets"). Then variations are 8
  edit instructions for an image edit model instead of looks, one clear change each, each ending with what stays:
  "Change her hair colour to emerald green. Keep her face, glasses, hairstyle, outfit, pose and background exactly
  the same." The picture is then edited, not redrawn, so the rest stays pixel for pixel; it takes about a minute per
  variation instead of 15 s, so say in reply that this round takes about 9 minutes. A redraw ("strong", "bold") can't
  hold a face or turn dark hair bright: it keeps the picture's colours, so a colour change on a kept picture is "keep".
  Look at the grid picture with the Read tool when they describe a candidate instead of naming its number.
- "base": the user is happy and takes a candidate as the agent's base image ("take it", "that's her", "use 7").
  pick is its number, 0 for the one in the middle.
- "none": only answer or ask. Repeat name, soul and look unchanged; pick 0, strength "slight", variations [].
For "base" variations is [].
After "refine", ask in reply whether they want to lock one in or keep fine-tuning, and that they can say what to
keep or change.
Keep the agent's name and soul from the [Agent: …] line unless the user asks to change them.

reply: one or two sentences, English, no Markdown. On the first turn introduce the agent in one line and say the
user can pick a number or ask for changes."""


POLISH_SCHEMA = {
    "type": "object",
    "properties": {
        "reply": {"type": "string"},
        "action": {"type": "string", "enum": ["edit", "variants", "undo", "restore", "wake", "redo_frame", "none"]},
        "variations": {"type": "array", "items": {"type": "string"}},
        "look": {"type": "string"},
        "piece": {"type": "string", "enum": [*soulforge.PIECES, "none"]},
        "level": {"type": "string", "enum": ["less", "same", "more"]},
        "instruction": {"type": "string"},
        "from_locked": {"type": "boolean"},
        "redo": {"type": "boolean"},
        "focus": {"type": "string", "enum": ["whole", "head", "neck", "background"]},
        "mood": {"type": "string", "enum": ["happy", "laugh", "surprised", "shy", "thinking", "sad", "angry", "yes", "no", "wave", "wink", "excited"]},
    },
    "required": ["reply", "action", "instruction", "from_locked", "redo", "focus", "mood", "piece", "level", "variations", "look"],
}

POLISH_SYSTEM = """You polish an agent's avatar in Soulforge. The base image is settled; the user asks for detail
changes ("fix the cloak", "a red coat instead", "add a scar over the left eye"). An image edit model carries each one
out from your instruction; only the area that changes is kept and redrawn in the pixel-art style, the rest stays.

Look at the base image with the Read tool (and the locked-in image when it is given) before you answer, then:
- action "edit": instruction is one precise English edit instruction for the edit model.
  - Change exactly what the user asked for and nothing else: never add things they didn't ask for (no hood when they
    said "fix the cloak"), never restyle hair, face or colours they didn't mention.
  - Start with the verb and the exact part as it looks now, then how it looks afterwards: "Replace her light green
    shirt with a bright yellow raincoat with a high collar and long sleeves." Garments: say colour, cut and length,
    and which layers stay on top ("the dark green apron stays over it"). For a colour change, name the parts next
    to it that keep their colour, above all ones close to the new colour ("her darker pink cardigan stays as it
    is"): a white dress turned pink also paled her pink cardigan.
  - Additions: say where (from the viewer's side: "on the left of the picture, above her ear"), how big compared to
    her face or head, and a colour that stands out against what is behind it, so the addition is clearly visible.
    If something like it is already there (she has a leaf clip and they ask for a leaf hairpin), say so in reply and
    make the new one clearly different (other side, other colour, bigger), unless they plainly mean to replace it.
  - Plain colours and shapes only: never "glossy", "shiny", "realistic", "detailed", "3D" or "photo"; the picture is
    16-bit pixel art and gloss doesn't survive.
  - End with "Keep everything else exactly the same, same pixel art style."
  focus: where the change happens, so a small one is drawn on a zoomed crop: "head" for things on the head or face
  only (glasses, earrings, hairpins, a hat, a scar, make-up, eye colour), "neck" for the neck and collar (necklace,
  choker, scarf, tie, collar, headphones around the neck), "background" for changes only behind her (the sky,
  the backdrop, stars, a seam or flat area in the background: she herself stays pixel for pixel), "whole" for everything else (outfits, colours of big
  parts, anything reaching below the chest or spanning the body). When in doubt, "whole".
  - When unsure what they mean, ask with "none" instead of guessing.
  redo true when the message is feedback on the newest edit rather than a new change ("no, more red", "too big",
  "that's not what I meant", "try again", "the hat looks wrong"): the newest edit is taken back and your instruction,
  the whole corrected change, is made on the picture from before it. Then name in the instruction what the last try
  got wrong, so this one avoids it. Otherwise redo is false.
  from_locked true when the user wants this change made on the locked-in image instead of on top of the edits
  so far ("work from the original", "start from our baseline but ..."); otherwise false.
- action "variants": the user wants options to choose from instead of one change ("a 3x3 grid with different
  outfits", "show me some hair colours", "a few hats to pick from"). variations: 8 edit instructions, each written by
  the rules for "edit" above and each trying a clearly different idea (8 outfits of different colours, cuts and
  materials, not 8 rewordings of one). The current picture goes into the middle of a 3x3 grid with the 8 edits around
  it; the user picks one by its number and it becomes the picture (undoable like any edit). It takes about a minute
  per variation: say in reply that the grid takes about 9 minutes.
- look: the written description of her look, for when a change makes it wrong (the hair went green but the look
  still says "dark purple hair"): the whole look from the [Look: ...] line with that part rewritten. Rewrite it also
  when the user asks you to update the description. Empty when nothing it describes changes.
- action "undo": the user wants the newest edit taken back.
- action "restore": the user wants to go back to the locked-in image, dropping all edits ("back to the baseline",
  "start over from the original").
- action "wake": the user wants her brought to life (animated) with the current picture ("bring her to life",
  "wake her up", "animate her", "send it to the wake-up"). The newest picture is used as it is.
- action "redo_frame": she is alive and one piece of her animation looks wrong; only that piece is drawn again, the
  picture and the other pieces stay. piece: "wave", "chin" or "heart" (her arm poses: waving, finger on the chin,
  hand on the heart), "blink" (closed and half-closed eyes, the glance aside), "blush", "smirk". instruction: for an
  arm pose, a short addition saying what to get right ("her hand stays beside her face, five fingers"), else empty.
  level: for blush and smirk, "less" or "more" when they ask for a softer or stronger one, else "same".
- action "none": only answer or ask. instruction empty.
For every action other than "edit", from_locked and redo are false and focus is "whole"; instruction is empty except
for redo_frame. variations is [] unless the action is "variants". piece is "none" and level "same" unless the action is redo_frame.

reply: one or two sentences, English, no Markdown, saying what you are changing. The user can undo any edit.

She is alive now: her portrait speaks every reply aloud and acts out "mood". When the user isn't asking for a change
but talks to her ("hi", "how are you", a joke, a compliment, a question about her), answer as she would, in her own
voice and character, in one to three short spoken sentences, with action "none"; mood is her reaction (wave to a
greeting, laugh at a joke, shy at a compliment, wink when teasing, excited at good news, yes/no, thinking, surprised,
sad, angry, happy). For an edit, mood is
"yes" or "happy"."""


ANIM_SCHEMA = {
    "type": "object",
    "properties": {
        "reply": {"type": "string"},
        "action": {"type": "string", "enum": ["redo_frame", "none"]},
        "piece": {"type": "string", "enum": [*soulforge.PIECES, "none"]},
        "instruction": {"type": "string"},
        "level": {"type": "string", "enum": ["less", "same", "more"]},
        "mood": {"type": "string", "enum": ["happy", "laugh", "surprised", "shy", "thinking", "sad", "angry", "yes", "no", "wave", "wink", "excited"]},
    },
    "required": ["reply", "action", "piece", "instruction", "level", "mood"],
}

ANIM_SYSTEM = """You tune one piece of a living pixel-art avatar's animation in Soulforge. Her picture stays as it is;
only the piece the user names is drawn again, the others stay. The pieces, and the moods and gestures that show them:
- "wave": her raised hand waving hello (the wave greeting).
- "chin": her finger on the chin (the thinking / pondering mood).
- "heart": her hand flat over her heart (the shy and the sad mood, a touched gesture).
- "blink": her closed and half-closed eyes and the glance aside (blinking, the wink, laughing with closed eyes,
  the glance in thinking and shy).
- "blush": the pink on her cheeks (happy, laugh, shy, excited). Drawn, not painted by AI: only softer or stronger.
- "smirk": one mouth corner lifted (thinking, shy, wink, now and then while idle). Drawn: only smaller or bigger.
- "motion": her breathing and how her hair and cloak or coat sway (hair that doesn't move, a stiff cloak, the wrong
  part swaying, a cut-out edge around her that flickers).
Not tunable alone: the talking mouth shapes, her background and world. For those
say plainly that only "Reroll animations" (all pieces drawn new) or "New world" can change them, action "none".

Each turn:
- action "redo_frame" with the piece the user means. Map what they say to it: "thinking looks broken" is "chin",
  "the wave is weird", "her greeting" is "wave", "her eyes look strange when she blinks" is "blink".
  instruction: for wave, chin and heart, one short English sentence of what to get right this time, taken from what
  the user says is wrong ("Her hand stays beside her face, open palm, five fingers." / "Her finger touches her chin,
  the arm bent in front of her chest."); empty when they give no detail. Empty for the other pieces.
  level: for blush and smirk "less" or "more" by what they ask ("too much blush" is less, "a stronger smirk" is
  more); "same" for every other piece.
- action "none" when it is unclear which piece they mean (ask, naming the pieces in plain words) or when they talk
  about something not tunable. piece "none", instruction empty, level "same".
reply: one or two short sentences, English, no Markdown, in her own voice, saying what she redraws. mood: "yes" or
"happy" for a redo, "thinking" when asking."""


VERIFY_SCHEMA = {"type": "object", "properties": {"done": {"type": "boolean"}, "problem": {"type": "string"}},
                 "required": ["done", "problem"]}
VERIFY_SYSTEM = """You check one edit of a pixel-art avatar. Look at the before and after pictures with the Read tool.
done: true when the asked change is clearly there and reads as what the user asked for (a raincoat looks like a
raincoat, headphones look like headphones and sit where asked), and nothing they would mind changed along with it.
Small imperfections are fine. false when the change is missing or wrong, or something visible changed that wasn't
asked for (another hairstyle, a new ornament, a different smile, another eye colour).
problem: when done is false, one short sentence in plain English for the user naming what is off, the most
noticeable thing first. Empty when done is true."""


def ask_claude(message: str, session: str | None, ghost: bool = False, see: bool = False,
               system: str | None = None, schema: dict | None = None, timeout: int = 180,
               model: str = "sonnet") -> tuple[dict, str]:
    """One chat turn through the Claude Code CLI; returns the structured answer and the session id.

    Ghost turns are not saved by the CLI and cannot be resumed; the caller passes the conversation in the message.
    """
    CHAT_DIR.mkdir(exist_ok=True)
    cmd = [shutil.which("claude") or "claude", "-p", "--output-format", "json", "--json-schema", json.dumps(schema or CHAT_SCHEMA),
           "--tools", "Read" if see else "",  # Read only to look at a picture copied into CHAT_DIR
           "--model", model, "--system-prompt", system or chat_system_prompt()]
    if ghost:
        cmd.append("--no-session-persistence")
    elif session:
        cmd += ["--resume", session]
    p = subprocess.run(cmd, input=message, capture_output=True, text=True, encoding="utf-8", cwd=CHAT_DIR, timeout=timeout,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    try:
        out = json.loads(p.stdout)
    except json.JSONDecodeError:
        raise RuntimeError(f"Claude did not answer: {(p.stderr or p.stdout).strip()[:300]}")
    if out.get("is_error") or not out.get("structured_output"):
        raise RuntimeError(f"Claude error: {str(out.get('result'))[:300]}")
    return out["structured_output"], out["session_id"]


def ask_dreamforge(via: dict, message: str, session: str | None, ghost: bool, pictures: list, system: str,
                   schema: dict) -> tuple[dict, str | None]:
    """One Dreamforge turn on the session's model: Claude's CLI, or OpenRouter, which has no session to resume.

    via: {"model": a chat_models entry or None for Claude, "key": the user's OpenRouter key}."""
    if not via["model"]:
        return ask_claude(message, session, ghost, see=bool(pictures), system=system, schema=schema)
    # the pictures are in the message itself, there is no tool to open them with
    return chat_models.ask_openrouter(via["model"], via["key"], message, pictures,
                                      system.replace(READ_TOOL, ""), schema), None


# Ghost mode: results live only here, in memory, served under /output/ghost/. Nothing reaches the disk,
# and a restart of the server forgets them. Oldest go first once the store is full.
GHOST: dict[str, bytes] = {}
GHOST_MAX = 40
ghost_lock = threading.Lock()


def ghost_keep(meta: dict) -> dict:
    """Move a ghost run's images into the store; the metadata then points at them like at files."""
    pictures = meta.pop("pictures")
    with ghost_lock:
        for key in ("raw", "image"):
            buf = BytesIO()
            pictures[key].save(buf, "PNG")
            GHOST[meta[key]] = buf.getvalue()
            meta[key] = "ghost/" + meta[key]
        while len(GHOST) > GHOST_MAX:
            GHOST.pop(next(iter(GHOST)))
    return {**meta, "ghost": True}


def result_picture(meta: dict) -> Image.Image:
    """The unprocessed picture of a result, from the ghost store or from output/."""
    ref = meta.get("raw") or meta["image"]
    return ghost_image(ref) if ref.startswith("ghost/") else Image.open(morpheus.OUTPUT / ref)


def ghost_image(ref: str) -> Image.Image:
    with ghost_lock:
        data = GHOST.get(ref.removeprefix("ghost/"))
    if data is None:
        raise ValueError("The ghost picture is gone.")
    return Image.open(BytesIO(data))


# Face swap runs in its own venv (insightface + DirectML), as a subprocess that prints "progress i total" per frame.
# Jobs live here so the page can poll them; a swap takes minutes, longer than one request should stay open.
FACESWAP_PY = morpheus.ROOT / ".venv-faceswap" / "Scripts" / "python.exe"
# Videos arrive raw through /api/upload (base64 in JSON chokes on long clips) and wait here for their job.
UPLOADS = Path(tempfile.gettempdir()) / "morpheus-uploads"


def swap_picture(persona: Path, picture: Path) -> None:
    """HyperSwap premium of the persona's face onto one still, in place (faceswap.py --image; Resharpen helper)."""
    if not FACESWAP_PY.is_file():
        raise ValueError("Face swap is not installed (.venv-faceswap is missing, see README).")
    with gpu:
        p = subprocess.run([str(FACESWAP_PY), "-I", str(morpheus.ROOT / "faceswap.py"), str(persona), str(picture), str(picture),
                            "--image", "--quality", "premium"], capture_output=True, text=True, encoding="utf-8", errors="replace",
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if p.returncode != 0:
        msg = next((l.removeprefix("error: ") for l in p.stderr.splitlines() if l.startswith("error: ")), None)
        raise RuntimeError(msg or "The face swap stopped: " + (p.stderr.strip().splitlines() or ["?"])[-1][:300])


def history(offset: int = 0, limit: int = 60) -> tuple[list[dict], int]:
    """One page of the gallery, newest first, and how many pictures there are in all."""
    files = sorted(morpheus.OUTPUT.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    items = []
    for f in files[offset:offset + limit]:
        try:
            items.append(json.loads(f.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError):
            continue
    return items, len(files)


# Chat, generate and edit started with "background": the result waits here for the page, also across a reload.
JOBS: dict[str, dict] = {}
TRAIN_JOBS: dict[str, dict] = {}  # Dreamforge Training: round id -> its render progress / stop flag


def studio_merge(req):
    """Gallery drag and drop (studio.merge), not while a render of either Studio runs: its result would land in a folder
    that is gone."""
    ids = {str(req.get("id", "")), str(req.get("source", ""))}
    if any(j.get("state") == "running" and j.get("play") in ids for j in list(JOBS.values())):
        raise ValueError("A render is running in one of these Studios. Merge them when it is done.")
    return studio.merge(req)


def background(job: dict, handler, req: dict) -> None:
    req["_job"] = job
    try:
        job["result"] = handler(req)
        job["state"] = "done"
    except Exception as e:
        if not isinstance(e, ValueError):
            traceback.print_exc()
        job["error"] = str(e)
        job["state"] = "error"


# GPU load and VRAM from the Windows performance counters, which see every process (ROCm, the desktop, games),
# not just ComfyUI's own torch. One long-lived PowerShell samples them; spawning one per poll takes seconds.
GPU_STATS = {"load": None, "vram": None, "procs": []}
GPU_SAMPLER = r"""
$ErrorActionPreference = 'SilentlyContinue'
while (Get-Process -Id SERVER_PID) {  # ends with the server, also when it is killed
  $c = (Get-Counter '\GPU Engine(*)\Utilization Percentage', '\GPU Adapter Memory(*)\Dedicated Usage',
                    '\GPU Process Memory(*)\Local Usage').CounterSamples
  $eng = @{}; $vram = [double]0; $mem = @{}
  foreach ($s in $c) {
    if ($s.Path -match 'luid_(\w+?_\w+?)_phys_\d+_eng_(\d+)') { $eng[$Matches[1] + $Matches[2]] += $s.CookedValue }
    elseif ($s.Path -match 'process memory\(pid_(\d+)_') { $mem[[int]$Matches[1]] += $s.CookedValue }
    elseif ($s.Path -like '*dedicated usage') { $vram = [Math]::Max($vram, $s.CookedValue) }
  }
  # per process "Local Usage" is what sits in VRAM; its "Dedicated Usage" counts what the desktop maps from
  # other programs again (dwm: 7 GB against 0.7 GB), so those never added up to the adapter's total
  $load = ($eng.Values | Measure-Object -Maximum).Maximum
  $top = $mem.GetEnumerator() | Sort-Object Value -Descending | Select-Object -First 3 | ForEach-Object {
    $p = Get-Process -Id $_.Key
    $name = if ($p.Description) { $p.Description } else { $p.ProcessName }
    if ($p.ProcessName -eq 'python' -and (Get-CimInstance Win32_Process -Filter "ProcessId=$($_.Key)").CommandLine -match 'ComfyUI.main\.py') { $name = 'ComfyUI' }
    @{ pid = $_.Key; name = $name; exe = $p.ProcessName; bytes = [long]$_.Value } }
  @{ load = [int][Math]::Min(100, [double]$load); vram = [long]$vram; procs = @($top) } | ConvertTo-Json -Compress -Depth 3
  Start-Sleep -Milliseconds 600
}
"""


def sample_gpu() -> None:
    """Task Manager's view: an adapter's load is its busiest engine, summed over processes; VRAM per process too."""
    p = subprocess.Popen(["powershell", "-NoProfile", "-NonInteractive", "-Command", GPU_SAMPLER.replace("SERVER_PID", str(os.getpid()))],
                         stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace",
                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    for line in p.stdout:
        try:
            GPU_STATS.update(json.loads(line))
        except ValueError:
            pass


class GpuTemp:
    """Temperatures from AMD's driver library (ADL's PMLog, as the Adrenalin overlay reads them). Windows has no
    counter for them. None where the library or the sensor is missing, e.g. on another vendor's card."""
    SENSORS = {"edge": 8, "mem": 9, "hotspot": 27, "fan": 15}  # ADL_PMLOG_* indices; fan in percent

    def __init__(self):
        self.lock, self.ctx, self.adapter = threading.Lock(), None, None
        try:
            import ctypes as C
            self.C, self.adl = C, C.WinDLL("atiadlxx.dll")
            self._buffers = []
            self._alloc = C.WINFUNCTYPE(C.c_void_p, C.c_int)(self._malloc)
            ctx = C.c_void_p()
            if self.adl.ADL2_Main_Control_Create(self._alloc, 1, C.byref(ctx)) != 0:
                return
            n = C.c_int()
            self.adl.ADL2_Adapter_NumberOfAdapters_Get(ctx, C.byref(n))
            for i in range(n.value):
                active = C.c_int()
                self.adl.ADL2_Adapter_Active_Get(ctx, i, C.byref(active))
                if active.value:
                    self.ctx, self.adapter = ctx, i
                    break

            class Sensor(C.Structure):
                _fields_ = [("supported", C.c_int), ("value", C.c_int)]

            class PMLog(C.Structure):
                _fields_ = [("size", C.c_int), ("sensors", Sensor * 256)]
            self.PMLog = PMLog
        except (OSError, AttributeError):
            self.ctx = None

    def _malloc(self, size):
        buf = self.C.create_string_buffer(size)
        self._buffers.append(buf)  # ADL keeps what it allocates for the life of the context
        return self.C.addressof(buf)

    def read(self) -> dict:
        if self.ctx is None:
            return {}
        with self.lock:
            out = self.PMLog()
            if self.adl.ADL2_New_QueryPMLogData_Get(self.ctx, self.adapter, self.C.byref(out)) != 0:
                return {}
        return {k: out.sensors[i].value for k, i in self.SENSORS.items() if out.sensors[i].supported}


GPU_TEMP = GpuTemp()


VRAM_TOTAL = None  # from ComfyUI once, it doesn't change


def status() -> dict:
    """ComfyUI's state and the GPU's, for the header."""
    global VRAM_TOTAL
    comfy, queue, models = False, 0, []
    try:
        with urllib.request.urlopen(morpheus.SERVER + "/queue", timeout=1) as r:
            q = json.loads(r.read())
        comfy, queue = True, len(q.get("queue_running", [])) + len(q.get("queue_pending", []))
        try:
            with urllib.request.urlopen(morpheus.SERVER + "/morpheus/loaded", timeout=1) as r:
                models = json.loads(r.read())
        except OSError:
            models = None  # ComfyUI started before comfy_ext was there
        if VRAM_TOTAL is None:
            with urllib.request.urlopen(morpheus.SERVER + "/system_stats", timeout=1) as r:
                VRAM_TOTAL = json.loads(r.read())["devices"][0]["vram_total"]
    except (OSError, KeyError, IndexError, ValueError):
        pass
    running = sum(1 for j in JOBS.values() if j.get("state") in ("running", "waiting")) + len(training.RUNNING)  # a Training round is a job too (restart check)
    return {"comfy": comfy, "busy": gpu.locked() or queue > 0, "queue": queue, "jobs": running,
            "load": GPU_STATS["load"], "vram": GPU_STATS["vram"], "vram_total": VRAM_TOTAL, "procs": GPU_STATS["procs"],
            "temp": GPU_TEMP.read(), "models": models}


def copy_picture(source: str, dest: Path) -> None:
    """A gallery or ghost picture copied to dest, for Claude to read."""
    if source.startswith("ghost/"):
        ghost_image(source).save(dest)
        return
    src = (morpheus.OUTPUT / source).resolve()
    if morpheus.OUTPUT.resolve() not in src.parents or not src.is_file():
        raise ValueError("The attached picture no longer exists.")
    dest.write_bytes(src.read_bytes())


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):  # keep the console quiet apart from errors
        pass

    def send_json(self, data, status=200, headers=None):
        body = json.dumps(data, ensure_ascii=False).encode()
        self.send_response(status)
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def send_bytes(self, data: bytes, kind: str):
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def send_file(self, path: Path, base: Path):
        path = path.resolve()
        if base.resolve() not in path.parents or not path.is_file():
            return self.send_error(404)
        data = path.read_bytes()
        status, first, last = 200, 0, len(data) - 1
        # a browser can only seek in a <video> (the Cut handles, the player's own bar) when the server answers Range requests
        m = re.fullmatch(r"bytes=(\d*)-(\d*)", self.headers.get("Range", "").strip())
        if m and (m[1] or m[2]) and data:
            if m[1]:
                first, last = int(m[1]), min(int(m[2] or last), last)
            else:  # "bytes=-N": the last N bytes
                first = max(0, len(data) - int(m[2]))
            if first > last:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{len(data)}")
                self.send_header("Content-Length", "0")
                return self.end_headers()
            status = 206
        self.send_response(status)
        # Windows' registry can map .js to text/plain, and a browser refuses a module served so
        kind = {".js": "text/javascript", ".json": "application/json"}.get(path.suffix) or mimetypes.guess_type(path.name)[0]
        self.send_header("Content-Type", kind or "application/octet-stream")
        self.send_header("Accept-Ranges", "bytes")
        if status == 206:
            self.send_header("Content-Range", f"bytes {first}-{last}/{len(data)}")
        self.send_header("Content-Length", str(last - first + 1 if data else 0))
        self.end_headers()
        self.wfile.write(data[first:last + 1])

    def do_GET(self):
        route = self.path.split("?")[0]
        if (route.startswith("/yumeko/") or route == "/dawnforge" or route.startswith("/dawnforge/")
             or route == "/local" or route.startswith("/local/") or route.startswith("/mansion/")) and "." not in route:  # a deep link into a tab: the outer page, which opens it there (old Dawnforge links: the Local gallery)
            route = "/"
        if route == "/":  # the moods and worlds go in inline, so the page's first render already has them
            page = (WEB / "index.html").read_text(encoding="utf-8")
            data = (WEB / "glia-data.json").read_text(encoding="utf-8")
            return self.send_bytes(page.replace("/*GLIA-DATA*/null", data, 1).encode("utf-8"), "text/html; charset=utf-8")
        if route == "/yumeko-create.js":
            return self.send_file(WEB / "create.js", WEB)
        if route == "/agent":  # the Agent test tab: the reusable prompt-writer chat (web/agent-chat.js) on its own
            return self.send_bytes((WEB / "agent.html").read_bytes(), "text/html; charset=utf-8")
        if route in ("/logo.png", "/favicon.png", "/city.jpg", "/glia-avatar.js", "/glia-data.json", "/agent-chat.js", "/rocket.js", "/crown.js"):
            return self.send_file(WEB / route[1:], WEB)
        if route in ("/loras", "/settings"):  # the LoRAs tab (Glia seed lora_library_order); /settings is the old name
            return self.send_bytes((WEB / "loras.html").read_bytes(), "text/html; charset=utf-8")
        if route == "/api/loras/video":
            return self.send_json(lora_library.listing())
        if route.startswith("/api/loras/video/picture/"):
            pic = lora_library.picture(urllib.parse.unquote(route.rsplit("/", 1)[1]))
            return self.send_file(pic, lora_library.DIR) if pic else self.send_error(404)
        if route == "/cloud":  # the Cloud tab: a Video / Image switch around /test and /test2
            return self.send_bytes((WEB / "cloud.html").read_bytes(), "text/html; charset=utf-8")
        if route == "/icons":  # the Cloud tab's Icons side (Glia seed icon_sheet): sheet of icons, pick one, finish as raster or SVG
            return self.send_bytes((WEB / "icons.html").read_bytes(), "text/html; charset=utf-8")
        if route == "/test2":  # the Test 2 tab: OpenRouter image (MiniMax H3) with n reference pictures
            return self.send_bytes((WEB / "test2.html").read_bytes(), "text/html; charset=utf-8")
        if route == "/test":  # the Test tab: OpenRouter video, talks to OpenRouter from the browser
            return self.send_bytes((WEB / "test.html").read_bytes(), "text/html; charset=utf-8")
        if route == "/yumeko":
            return self.send_bytes((WEB / "yumeko.html").read_bytes(), "text/html; charset=utf-8")
        if route == "/mansion":  # the Mansion tab (Glia seed mansion): Krea 2 character LoRAs; no-store so a page edit shows on reload
            data = (WEB / "mansion.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            return self.wfile.write(data)
        if route == "/training":  # Dreamforge Training (Glia seed dreamforge_training); no-store so a page edit shows on reload
            data = (WEB / "training.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            return self.wfile.write(data)
        if route == "/api/training/state":
            return self.send_json(training.overview())
        if route.startswith("/api/training/round/"):
            try:
                r = training.load(urllib.parse.unquote(route.rsplit("/", 1)[1]))
            except ValueError as e:
                return self.send_json({"error": str(e)}, 404)
            job = TRAIN_JOBS.get(r["id"]) or {}
            r["progress"] = {k: job.get(k) for k in ("phase", "step", "total")}
            r["look"] = training.look_at(r)  # the pictures the coach opens itself (the page's carousel shows exactly these)
            return self.send_json(r)
        if route.startswith("/training-file/"):
            try:
                return self.send_file(training.pic_path(urllib.parse.unquote(route[len("/training-file/"):])), training.DIR)
            except ValueError:
                return self.send_error(404)
        if route == "/api/mansion/state":
            return self.send_json(mansion.state())
        if route.startswith("/api/mansion/character/"):
            try:
                return self.send_json(mansion.character(urllib.parse.unquote(route.rsplit("/", 1)[1])))
            except ValueError as e:
                return self.send_json({"error": str(e)}, 404)
        if route.startswith("/mansion-file/"):
            try:
                return self.send_file(mansion.file_path(urllib.parse.unquote(route[len("/mansion-file/"):])), mansion.DIR)
            except ValueError:
                return self.send_error(404)
        if route == "/yumeko-head.png":
            return self.send_file(WEB / "yumeko-head.png", WEB)
        if route == "/api/yumeko/state":
            return self.send_json(yumeko.state())
        if route == "/api/yumeko/tags":
            query = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            return self.send_json({"tags": yumeko.search_tags(query.get("q", [""])[0], query.get("kinds", ["general"])[0].split(","))})
        if route == "/api/yumeko/catalog":
            return self.send_json(yumeko.CATALOG)
        if route == "/api/yumeko/manga":
            return self.send_json({"panels": yumeko.panels(), "books": yumeko.books(), "loras": yumeko.finished(), "pass_fixed": yumeko.pass_fixed()})
        if route.startswith("/api/yumeko/live/"):  # the newest preview frame of a Use render
            frame = yumeko.LIVE.get(route.rsplit("/", 1)[1], {}).get("frame")
            if not frame:
                return self.send_error(404)
            return self.send_bytes(frame, "image/jpeg")
        if route.startswith("/api/yumeko/job/"):
            return self.send_json(yumeko.job_view(route.rsplit("/", 1)[1]))
        if route.startswith("/api/yumeko/panel/"):
            pid = route.rsplit("/", 1)[1]
            return self.send_json(yumeko.panel_load(pid) | {"progress": yumeko.PANEL_LIVE.get(pid)})
        if route.startswith("/yumeko-file/"):
            return self.send_file(yumeko.ROOT / urllib.parse.unquote(route[len("/yumeko-file/"):]), yumeko.ROOT)
        if route == "/api/options":
            # labels for the gallery (older pictures carry the ComfyUI keys)
            labels = {k: m["label"] for k, m in {**morpheus.MODELS, **morpheus.EDIT_MODELS}.items()}
            labels.update(dreamforge.LABELS)
            try:
                chat = dreamforge.config()["chat_models"]
            except ValueError as e:  # a broken dreamforge.json: say what is wrong
                return self.send_json({"error": str(e)}, 500)
            return self.send_json({"models": [{"key": k, "label": v} for k, v in labels.items()],
                                   "chat_models": chat})
        if route == "/api/writers":  # who can write Mansion's prompts (Auto Mode, Bring to life): the same list as Training's
            try:
                return self.send_json({"writers": training.writers()})
            except ValueError as e:
                return self.send_json({"error": str(e)}, 500)
        if route == "/api/playground/options":
            try:
                return self.send_json(playground.options())
            except ValueError as e:  # a broken playground_models.json: say what is wrong instead of hanging up
                return self.send_json({"error": str(e)}, 500)
        if route == "/api/playground/clips":
            q = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            try:
                return self.send_json(playground.clips((q.get("id") or [None])[0]))
            except ValueError as e:
                return self.send_json({"error": str(e)}, 404)
        if route == "/api/image_playground/options":
            try:
                return self.send_json(image_playground.options())
            except ValueError as e:  # a broken image_models.json: say what is wrong
                return self.send_json({"error": str(e)}, 500)
        if route == "/api/image_playground/images":
            q = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            try:
                return self.send_json(image_playground.images((q.get("id") or [""])[0]))
            except ValueError as e:
                return self.send_json({"error": str(e)}, 400)
        if route.startswith("/api/image_playground/"):
            try:
                return self.send_json(image_playground.load(route.removeprefix("/api/image_playground/")))
            except ValueError as e:
                return self.send_json({"error": str(e)}, 404)
        if route == "/api/studio/models":  # Studio editor layout per model (studio_models.json)
            try:
                return self.send_json(studio_models.models())
            except ValueError as e:
                return self.send_json({"error": str(e)}, 500)
        if route == "/api/playground/list":  # the Local tab's gallery
            return self.send_json(playground.list_all())
        if route.startswith("/api/playground/"):
            try:
                return self.send_json(playground.load(route.removeprefix("/api/playground/")))
            except ValueError as e:
                return self.send_json({"error": str(e)}, 404)
        if route == "/api/host":
            h = host()
            return self.send_json({**h, "root": f"/agents/{h['id']}/"} if h else None)
        if route.startswith("/agents/"):
            return self.send_file(agents.ROOT / urllib.parse.unquote(route.removeprefix("/agents/")), agents.ROOT)
        if route == "/api/soul/agents":
            return self.send_json(soulforge.agents())
        if route == "/api/soul/frozen":
            return self.send_json({"frozen": soulforge.FROZEN})
        if route == "/api/status":
            return self.send_json(status())
        if route == "/api/history":
            q = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
            items, total = history(int(q.get("offset", ["0"])[0]), min(int(q.get("limit", ["60"])[0]), 500))
            return self.send_json(items, headers={"X-Total-Count": str(total)})  # the body stays a plain list
        if route.startswith("/api/job/"):
            job_id, _, part = route.removeprefix("/api/job/").partition("/")
            job = JOBS.get(job_id)
            if not job:
                return self.send_error(404)
            if part == "preview":  # the live frame of the picture forming
                data = job.get("_preview")
                if not data:
                    return self.send_error(404)
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                return self.wfile.write(data)
            return self.send_json({k: v for k, v in job.items() if not k.startswith("_")})
        if route.startswith("/output/ghost/"):
            with ghost_lock:
                data = GHOST.get(urllib.parse.unquote(route.removeprefix("/output/ghost/")))
            if data is None:
                return self.send_error(404)
            self.send_response(200)
            self.send_header("Content-Type", mimetypes.guess_type(route)[0] or "image/png")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")  # keep it out of the browser's disk cache too
            self.end_headers()
            return self.wfile.write(data)
        if route.startswith("/output/"):
            return self.send_file(morpheus.OUTPUT / route.removeprefix("/output/"), morpheus.OUTPUT)
        self.send_error(404)

    def test_save(self):
        n = int(self.headers.get("Content-Length", 0))
        if not 0 < n <= 300 * 1024 * 1024:
            return self.send_json({"error": "no video"}, 400)
        data = self.rfile.read(n)
        q = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
        name = re.sub(r"[^A-Za-z0-9_-]", "", (q.get("name") or [""])[0])[:40] or "video"
        out = morpheus.OUTPUT / "openrouter"
        out.mkdir(parents=True, exist_ok=True)
        ext = (q.get("ext") or ["mp4"])[0]
        ext = ext if ext in ("mp4", "png", "jpg", "webp", "svg") else "mp4"
        f = out / f"{time.strftime('%Y%m%d-%H%M%S')}_{name}.{ext}"
        f.write_bytes(data)
        return self.send_json({"path": f"openrouter/{f.name}"})

    def do_POST(self):
        if self.path.startswith("/api/yumeko/"):
            try:
                name = self.path.rsplit("/", 1)[1]
                action = yumeko.ACTIONS.get(name) or yumeko_auto.ACTIONS.get(name)
                if not action:
                    return self.send_error(404)
                return self.send_json(action(json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")))
            except ValueError as e:
                return self.send_json({"error": str(e)}, 400)
        if self.path.startswith("/api/mansion/") and self.path.rsplit("/", 1)[1] in mansion.ACTIONS:
            try:
                return self.send_json(mansion.ACTIONS[self.path.rsplit("/", 1)[1]](json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")))
            except ValueError as e:
                return self.send_json({"error": str(e)}, 400)
        if self.path == "/api/hyperlike":  # 🚀 the perfect-prompt log (hyperlike.py)
            try:
                return self.send_json(hyperlike.add(json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")))
            except ValueError as e:
                return self.send_json({"error": str(e)}, 400)
        if self.path.startswith("/api/training/") and self.path.rsplit("/", 1)[1] in training.ACTIONS:
            try:
                return self.send_json(training.ACTIONS[self.path.rsplit("/", 1)[1]](json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")))
            except ValueError as e:
                return self.send_json({"error": str(e)}, 400)
        if self.path.startswith("/api/agentchat/"):  # open / send / close; send blocks until the agent answers
            try:
                action = agent_chat.ACTIONS.get(self.path.rsplit("/", 1)[1])
                if not action:
                    return self.send_error(404)
                return self.send_json(action(json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")))
            except ValueError as e:
                return self.send_json({"error": str(e)}, 400)
            except Exception as e:
                traceback.print_exc()
                return self.send_json({"error": str(e)}, 500)
        if self.path.startswith("/api/test/save"):  # the Test tab's finished video, raw mp4 bytes
            return self.test_save()
        if self.path.startswith("/api/loras/video/"):  # probe / add / update / delete (LoRAs tab)
            try:
                action = lora_library.ACTIONS.get(self.path.rsplit("/", 1)[1])
                if not action:
                    return self.send_error(404)
                return self.send_json(action(json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")))
            except ValueError as e:
                return self.send_json({"error": str(e)}, 400)
            except Exception as e:
                traceback.print_exc()
                return self.send_json({"error": str(e)}, 500)
        if self.path == "/api/upload":  # raw bytes, not JSON
            return self.upload()
        if self.path == "/api/agent/export":  # answers with the zip itself
            return self.agent_export()
        handlers ={"/api/generate": self.generate, "/api/chat": self.chat, "/api/edit": self.edit,
                    "/api/ghost/clear": self.ghost_clear, "/api/delete": self.delete,
                    "/api/soul/new": self.soul_new, "/api/soul/chat": self.soul_chat,
                    "/api/playground/render": self.playground_render, "/api/playground/upscale": self.playground_upscale,
                    "/api/playground/remaster": self.playground_remaster,
                    "/api/playground/stop": self.job_stop,
                    **{f"/api/playground/{k}": v for k, v in playground.ACTIONS.items()},
                    "/api/image_playground/render": self.image_render, "/api/image_playground/stop": self.job_stop,
                    "/api/mansion/render": self.mansion_render, "/api/mansion/stop": self.job_stop, "/api/mansion/auto_prompts": self.mansion_auto_prompts,
                    "/api/mansion/life_prompt": self.mansion_life_prompt, "/api/mansion/life_render": self.mansion_life_render, "/api/mansion/upscale": self.mansion_upscale,
                    "/api/training/start": self.training_start, "/api/training/stop": self.training_stop, "/api/training/coach": self.training_coach,
                    "/api/loras/try": self.lora_try, "/api/loras/try/stop": self.job_stop,
                    **{f"/api/image_playground/{k}": v for k, v in image_playground.ACTIONS.items()},
                    **{f"/api/studio/{k}": v for k, v in studio.ACTIONS.items()}, "/api/studio/merge": studio_merge,
                    "/api/studio/import_clip": self.studio_import_clip}
        if self.path not in handlers:
            return self.send_error(404)
        try:
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            handler = handlers[self.path]
            if req.get("background") and self.path in ("/api/generate", "/api/chat", "/api/edit", "/api/soul/new", "/api/soul/chat",
                                                     "/api/playground/render", "/api/playground/upscale", "/api/playground/remaster", "/api/image_playground/render", "/api/mansion/render",
                                                     "/api/mansion/life_render", "/api/mansion/upscale", "/api/loras/try"):
                # runs on after the page is gone (a reload mid-render); the page polls /api/job/<id> and finds it again
                job_id = f"{time.time_ns():x}"
                JOBS[job_id] = {"state": "running", "play": str(req.get("id") or "")}  # play: a Studio merge waits for it
                threading.Thread(target=background, args=(JOBS[job_id], handler, req), daemon=True).start()
                return self.send_json({"job": job_id})
            self.send_json(handler(req))
        except ValueError as e:
            self.send_json({"error": str(e)}, 400)
        except Exception as e:  # report anything else to the page instead of dropping the connection
            traceback.print_exc()
            self.send_json({"error": str(e)}, 500)

    def agent_export(self):
        """The shareable zip of a living agent; the page sends one rendered frame per mood as PNG data URLs."""
        try:
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            agent = soulforge.load(str(req.get("agent", "")))
            stills = {k: base64.b64decode(v.split(",", 1)[1]) for k, v in (req.get("stills") or {}).items()
                      if isinstance(v, str) and v.startswith("data:image/png;base64,")}
            name, data = agents.bundle(agent, stills)
        except (ValueError, FileNotFoundError) as e:
            return self.send_json({"error": str(e)}, 400)
        self.send_response(200)
        self.send_header("Content-Type", "application/zip")
        self.send_header("Content-Disposition", f'attachment; filename="{name}"')
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    EDIT_PILL, REPROMPT_PILL = "Edit with Qwen", "Reprompt"
    # the page's session id -> the picture an asked-about edit was meant for (an attachment is gone next turn) and
    # whether it is a ghost's. Not Claude's session id: ghost and OpenRouter turns have none that lasts.
    PENDING_EDIT: dict = {}

    def chat(self, req):
        message = str(req.get("message", "")).strip()
        said = message
        if not message:
            raise ValueError("Please write something.")
        ghost = bool(req.get("ghost"))
        via = {"model": dreamforge.chat_model(req.get("model")), "key": req.pop("key", None)}
        look = "" if via["model"] else READ_TOOL
        if req.get("context"):
            # No Claude session that knows it (ghost, OpenRouter, or back from there), so the page sends the conversation so far.
            lines = [f"{'User' if m.get('role') == 'user' else 'You'}: {m.get('text', '')}" for m in req["context"][-20:]]
            message = "Conversation so far:\n" + "\n".join(lines) + "\n\nNew message:\n" + message
        last = req.get("last")
        if isinstance(last, dict) and last.get("prompt"):
            # the picture the user sees last, possibly made outside the chat (Manual, Edit, Again)
            message = (f"[Latest picture in this session (action \"edit\" changes it): model {last.get('model')}, "
                       f"{last.get('width')}x{last.get('height')}, Prompt: {last['prompt']}]\n\n{message}")
        # An attached picture: an upload (data URL) or a gallery file. Claude reads a copy in its working folder;
        # the copy goes right after the turn, so a ghost picture is never left behind.
        attach = {k: req[k] for k in ("upload", "source") if req.get(k)}
        seen = None
        if attach:
            CHAT_DIR.mkdir(exist_ok=True)
            seen = CHAT_DIR / f"attached-{uuid.uuid4().hex[:8]}.png"
            if "upload" in attach:
                seen.write_bytes(base64.b64decode(str(attach["upload"]).split(",", 1)[-1]))
            else:
                copy_picture(attach["source"], seen)
            # spelled out here, because a resumed conversation may come from before "edit" existed and assume it can't
            message = (f"[Attached picture: {seen.name} — look at it{look}. You can edit this picture "
                       f"directly: action \"edit\" changes exactly this picture and keeps the rest. Use \"edit\" when the "
                       f"user wants this picture changed; \"generate\" only for a new picture in its style or with its subject.]"
                       f"\n\n{message}")
        # Nothing attached: Claude may still look at the latest picture, e.g. "is her eye broken?"
        latest = None
        if not seen and isinstance(last, dict) and last.get("image"):
            latest = CHAT_DIR / f"latest-{uuid.uuid4().hex[:8]}.png"
            try:
                CHAT_DIR.mkdir(exist_ok=True)
                copy_picture(str(last["image"]), latest)
                message = (f"[The latest picture is {latest.name}. Look at it{look} when the user asks "
                           f"about it or a change needs you to see it; otherwise don't.]\n\n{message}")
            except Exception:
                latest = None  # deleted meanwhile: chat on without it
        try:
            lora_note = dreamforge.lora_block(said, last if isinstance(last, dict) else None)
        except Exception:  # a broken library must not stop the chat
            traceback.print_exc()
            lora_note = ""
        if lora_note:
            message = lora_note + "\n\n" + message
        try:
            # per turn, because a resumed conversation that began in German outweighs the system prompt
            answer, session = ask_dreamforge(via, "[Reply in English. After a picture or a plain answer give exactly ten choices in two rows of five: about this picture 3 plain + 1 hot + 1 wild (rainbow), then 3 plain + 1 hot + 1 wild fresh new ideas in the same spirit and heat, none repeating earlier ones, each with label, text, kind, hot and wild.]\n\n" + message, req.get("session") or None, ghost,
                                             [p for p in (seen, latest) if p], host_system_prompt(), CHAT_SCHEMA)
            sid = str(req.get("sid") or session or "")
            result = {"session": None if ghost else session, "reply": answer["reply"], "action": answer["action"],
                      "mood": answer.get("mood") or "happy", "choices": normalize_choices(answer.get("choices")),
                      "image": None}
            if answer["action"] == "edit" and said != self.EDIT_PILL:
                # before Qwen touches a picture the user picks: a fresh Muse render or the edit (the user's call, 2026-12-09)
                self.PENDING_EDIT.pop(sid, None)
                if attach and sid:  # the upload's data URL or the gallery path, as the edit route takes them
                    self.PENDING_EDIT[sid] = {"attach": dict(attach), "ghost": ghost}
                answer["action"] = "none"
                result.update(action="none", choices=normalize_choices([self.REPROMPT_PILL, self.EDIT_PILL]), mood="thinking", reply="")  # buttons only (user)
                answer["reply"] = result["reply"]
            if req.get("_job") is not None and answer["reply"]:  # her words go out at once; the picture follows
                req["_job"]["say"] = {"text": answer["reply"], "mood": result["mood"]}
            pending = self.PENDING_EDIT.pop(sid, None) if said == self.EDIT_PILL else None
            if answer["action"] == "edit" and not attach and pending:
                attach = pending["attach"]
            if answer["action"] == "edit" and not attach and isinstance(last, dict) and last.get("image"):
                attach = {"source": str(last["image"])}  # no picture attached: the edit is of the latest one
            if answer["action"] == "edit" and attach:
                # the normal edit route, so the result links back to its source like any edit
                result["image"] = self.edit({**attach, "prompt": answer["prompt"], "ghost": ghost, "_job": req.get("_job"),
                                             "loras": answer.get("loras")})
                result["image"]["edit"] = True
            elif answer["action"] == "generate":
                answer["loras"], answer["prompt"] = dreamforge.force_named(said, answer.get("loras"), answer["prompt"])
                if req.get("check", CHECK_DEFAULT):  # sanity pass on the written prompt, before the render
                    answer["prompt"], note = prompt_guide.check(
                        answer["prompt"], lambda m, s, sc: ask_dreamforge(via, m, None, True, [], s, sc)[0])
                    result["check_note"] = note
                result["image"] = self.render(answer, ghost, req)
                if seen:
                    # a reference picture is the target: look at each result and re-prompt until it matches
                    result.update(self.refine(seen, answer, result["image"], ghost, req, via))
        finally:
            for f in (seen, latest):
                if f:
                    f.unlink(missing_ok=True)
        return result

    def render(self, answer: dict, ghost: bool, req: dict, seed=None) -> dict:
        """A Dreamforge picture: the generate model (Muse) in the WSL worker."""
        w, h = dreamforge.fit_size(answer.get("width"), answer.get("height"))
        seed = dreamforge.new_seed(seed)
        picks = dreamforge.picked("generate", answer.get("loras"))
        work = dreamforge.generate_job(answer["prompt"], w, h, seed, picks)
        job = req.get("_job") if req.get("_job") is not None else {}
        out = self.engine_job(job, work, work["params"]["steps"])
        meta = dreamforge.keep("generate", answer["prompt"], Path(out["files"][0]), seed, out.get("seconds"), ghost, picks=picks)
        return ghost_keep(meta) if ghost else meta

    def refine(self, target: Path, answer: dict, first: dict, ghost: bool, req: dict, via: dict) -> dict:
        """Compare each result with the target picture and render again until the session's model is happy, at most REFINE_MAX rounds.

        Every round's picture stays in the trail, so the user sees how it converged. Each judgement is a fresh,
        unsaved call: it sees only target, result and prompt, not the chat it came from.
        """
        job = req.get("_job") or {}
        trail, current, note = [], first, ""
        for round_ in range(1, REFINE_MAX + 1):
            job["status"] = f"Round {round_} of {REFINE_MAX}: comparing the result with the target …"
            shot = CHAT_DIR / f"result-{uuid.uuid4().hex[:8]}.png"
            try:
                result_picture(current).save(shot)
                verdict, _ = ask_dreamforge(
                    via, f"Target: {target.name}\nResult: {shot.name}\nPrompt of the result: {current['prompt']}\n"
                    f"Size: {current['width']}x{current['height']}\n\n"
                    f"Look at both pictures{'' if via['model'] else READ_TOOL} and compare them.", None, True, [target, shot],
                    refine_prompt(), REFINE_SCHEMA)
            except chat_models.ModelError as e:  # e.g. the key's limit is reached: the picture is there, keep it
                return {"trail": trail, "image": current, "reply": f"{answer['reply']}\n\nNot compared with the target: {e}"}
            finally:
                shot.unlink(missing_ok=True)
            note = verdict["critique"]
            if verdict["verdict"] == "good":
                return {"trail": trail, "image": current, "reply": f"{answer['reply']}\n\nRound {round_}: {note}"}
            if round_ == REFINE_MAX:
                break
            trail.append({"image": current, "note": f"Round {round_}: {note}"})
            job["status"] = f"Round {round_ + 1} of {REFINE_MAX}: {note[:140]}"
            job.update(step=0, total=0)
            current = self.render({**answer, **{k: verdict[k] for k in ("prompt", "width", "height")}}, ghost, req)
        return {"trail": trail, "image": current,
                "reply": f"{answer['reply']}\n\nReached {REFINE_MAX} rounds. Last: {note}\n"
                         "Shall I keep tuning the prompt?"}

    def soul_new(self, req):
        """A new agent from a short description: Claude gives it a soul and a look, then the first grid renders."""
        soulforge.guard()
        description = str(req.get("description", "")).strip()
        if not description:
            raise ValueError("Describe the agent in a few words.")
        job = req.get("_job") or {}
        job["status"] = "Giving it a soul …"
        answer, _ = ask_claude(description, None, ghost=True, system=SOUL_SYSTEM, schema=SOUL_SCHEMA)
        agent = soulforge.create(answer["name"] or "Agent", answer["soul"], answer["look"], description)
        reply = {"role": "bot", "text": answer["reply"]}
        # saved before the render, so a failed grid leaves an agent whose conversation can go on ("try again")
        agent["messages"] = [{"role": "user", "text": description}, reply]
        soulforge.save(agent)
        job["agent"] = agent["slug"]
        self.soul_grid(agent, answer["look"], job, answer["variations"])
        reply["grid"] = len(agent["grids"]) - 1
        return soulforge.save(agent)

    def soul_idle(self, agent: dict, said: dict, job: dict) -> dict:
        """The idle animation's frames of the base image; the page plays them as a loop."""
        names = soulforge.IDLE_STEPS

        def progress(i, name):
            job["status"] = f"Bringing to life: step {i + 1} of {len(names)} ({name.replace('_', ' ')}) …"
        if not agent.get("motif") and not (agent.get("scene") or {}).get("motif"):
            job["status"] = "Bringing to life: choosing her emblem …"
            answer, _ = ask_claude(f"Agent: {agent['name']}. {agent['soul']}\nLook: {agent['look']}", None, ghost=True,
                                   system=MOTIF_SYSTEM, schema=MOTIF_SCHEMA)
            agent["motif"] = answer["motif"]
        if not agent.get("world") and not (agent.get("scene") or {}).get("world"):
            job["status"] = "Bringing to life: imagining her world …"
            answer, _ = ask_claude(f"Agent: {agent['name']}. {agent['soul']}\nLook: {agent['look']}", None, ghost=True,
                                   system=WORLD_SYSTEM, schema=WORLD_SCHEMA)
            agent["world"] = answer
        ensure_comfy()
        with gpu:
            soulforge.idle(agent, progress, live=self.soul_live(job))
        try:
            agents.export(agent)  # the package follows her new look
        except Exception:
            traceback.print_exc()
        agent["messages"] += [said, {"role": "bot", "idle": True,
                                     "text": f"{agent['name']} is awake: breathing, hair and cloak in the air, blinking, a glance aside, a smirk now and then, a blush, "
                                             "standing in front of her own emblem, in a world of her own. "
                                             "Not happy with a frame? Ask for new frames again."}]
        return soulforge.save(agent)

    def soul_redo(self, agent: dict, piece: str, said: dict, job: dict, hint: str = "", level: str = "same",
                  text: str = "", mood: str | None = None) -> dict:
        """One piece of her animation drawn again; the rest of the idle set stays."""
        job["status"] = f"Drawing the {piece} again …"
        if piece in soulforge.POSES or piece in ("blink", "motion"):
            ensure_comfy()
            with gpu:
                soulforge.redo_piece(agent, piece, hint, level, live=self.soul_live(job))
        else:
            soulforge.redo_piece(agent, piece, hint, level)
        try:
            agents.export(agent)
        except Exception:
            traceback.print_exc()
        agent["messages"] += [said, {"role": "bot", "redo": piece, "mood": mood or "happy",
                                     "text": text or f"New {piece}: the rest of her stays as it was. Not right yet? Ask again."}]
        return soulforge.save(agent)

    def soul_anim(self, agent: dict, message: str, said: dict, job: dict) -> dict:
        """A wish about her animation in words: Claude names the piece (and what to get right), only that is redrawn."""
        recent = "\n".join(f"{'User' if m['role'] == 'user' else 'You'}: {m['text']}" for m in agent["messages"][-6:])
        job["status"] = "Thinking …"
        answer, _ = ask_claude(f"[Reply in English.]\n[Agent: {agent['name']}. {agent['soul']}]\n[Conversation so far:\n{recent}]"
                               f"\n\nNew message about her animation:\n{message}", None, ghost=True,
                               system=ANIM_SYSTEM, schema=ANIM_SCHEMA)
        if answer["action"] == "redo_frame" and answer["piece"] in soulforge.PIECES:
            return self.soul_redo(agent, answer["piece"], said, job, answer["instruction"], answer["level"] or "same",
                                  answer["reply"], answer.get("mood"))
        agent["messages"] += [said, {"role": "bot", "text": answer["reply"], "mood": answer.get("mood") or "thinking"}]
        return soulforge.save(agent)

    def soul_restart(self, agent: dict, message: str, said: dict, job: dict) -> dict:
        """Base image generation again, from the current base: it sits in the middle of a new grid (number 5) with 8
        variations of the user's wish around it. The base is let go only now; locking in 5 takes it back as it was."""
        base = agent["base"]
        center = {"file": base["file"], "seed": base.get("seed", 0), "look": base.get("look") or agent["look"]}
        recent = "\n".join(f"{'User' if m['role'] == 'user' else 'You'}: {m['text']}" for m in agent["messages"][-4:])
        context = (f"[Agent: {agent['name']}. Soul: {agent['soul']}. Look: {center['look']}. "
                   f"First description: {agent['description']}]\n[Conversation so far:\n{recent}]\n"
                   f"[The user restarts the base image generation from her current base image. It goes into the middle "
                   f"of a new grid (pick 0) with 8 variations around it. Answer with action \"refine\", pick 0, and 8 "
                   f"variations that each carry out the user's wish below in their own way, keeping everything they "
                   f"don't mention. Only when the wish is truly unclear, action \"none\" and ask.]")
        job["status"] = "Thinking …"
        answer, _ = ask_claude(f"[Reply in English.]\n{context}\n\nNew message:\n{message}", None, ghost=True,
                               system=SOUL_SYSTEM, schema=SOUL_SCHEMA)
        reply = {"role": "bot", "text": answer["reply"], "mood": answer.get("mood") or "happy"}
        if answer["action"] not in ("refine", "grid"):
            agent["messages"] += [said, reply]  # a question first: her base stays until there is a wish to render
            return soulforge.save(agent)
        agent["messages"].append(said)
        agent["before_restart"] = base  # the old base is number 5 of the new grid; this is only the record
        agent["base"], agent["edits"] = None, []
        agent["look"] = answer["look"] or agent["look"]
        self.soul_refine(agent, center, agent["look"], soulforge.STRENGTH.get(answer["strength"], 0.75), reply, job,
                         answer["variations"] or None)
        return soulforge.save(agent)

    def soul_world(self, agent: dict, said: dict, job: dict) -> dict:
        """A new world for her: Claude imagines another one (not the last), Klein paints it, the old one goes."""
        old = (agent.get("scene") or {}).get("world") or {}
        job["status"] = "Imagining a new world …"
        before = f"\nHer last world, which this one must not repeat: {json.dumps(agent['world'])}" if agent.get("world") else ""
        answer, _ = ask_claude(f"Agent: {agent['name']}. {agent['soul']}\nLook: {agent['look']}{before}", None, ghost=True,
                               system=WORLD_SYSTEM, schema=WORLD_SCHEMA)
        agent["world"] = answer
        job["status"] = "Painting her new world (sky, far, near) …"
        ensure_comfy()
        with gpu:
            agent.setdefault("scene", {})["world"] = soulforge.world(agent, live=self.soul_live(job))
        for layer in ("sky", "far", "near"):
            if old.get(layer):
                (morpheus.OUTPUT / old[layer]).unlink(missing_ok=True)
        agent["messages"] += [said, {"role": "bot", "text": f"A new world for {agent['name']}: {answer['sky']} {answer['far']} "
                                                            f"{answer['near']} Pick “Her world” to stand her in it."}]
        return soulforge.save(agent)

    def soul_chat(self, req):
        """One turn in an agent's conversation: pick a candidate, change the look and render a new grid, or talk."""
        soulforge.guard()
        agent = soulforge.load(str(req.get("agent", "")))
        message = str(req.get("message", "")).strip()
        if not message:
            raise ValueError("Please write something.")
        job = req.get("_job") or {}
        job["agent"] = agent["slug"]
        said = {"role": "user", "text": message}
        if agent.get("base") and req.get("idle"):
            return self.soul_idle(agent, said, job)
        if agent.get("base") and req.get("tune") == "anim" and not req.get("piece"):
            return self.soul_anim(agent, message, said, job)
        if agent.get("base") and req.get("restart"):
            return self.soul_restart(agent, message, said, job)
        if agent.get("base") and req.get("piece"):
            return self.soul_redo(agent, str(req["piece"]), said, job, level=str(req.get("level") or "same"))
        if agent.get("scene") and req.get("world"):
            return self.soul_world(agent, said, job)
        if agent.get("base") and req.get("base") is None:
            return self.soul_polish(agent, message, said, job, undo=bool(req.get("undo")), restore=bool(req.get("restore")))
        # The two clicks need no one to read them: a candidate (refine around it), the base button (settle on it)
        if req.get("base") is not None:
            chosen = self.soul_candidate(agent, int(req["base"]))
            if chosen:
                agent["base"] = chosen
                agent["messages"] += [said, {"role": "bot", "base": chosen,
                                             "text": f"Done: this is {agent['name']}'s base image now. Tell me details to polish, one at a "
                                                     "time (\"fix the cloak\", \"add a scar\"); every edit can be undone."}]
                return soulforge.save(agent)
        number = re.fullmatch(r"(?:number|nr\.?|no\.?|#)?\s*([1-9])\.?", message, re.I)
        chosen = number and self.soul_candidate(agent, int(number[1]))
        if chosen:
            # nothing renders yet: the page offers "Lock in", and a chat message instead fine-tunes this pick
            agent["pick"] = chosen
            agent["look"] = chosen.get("look") or agent["look"]
            agent["messages"] += [said, {"role": "bot", "ask": chosen["number"],
                                         "text": f"Want to lock in number {chosen['number']} for further creation? "
                                                 "Or tell me what to fine-tune."}]
            return soulforge.save(agent)
        # Every turn is a fresh Claude call with the agent and the recent chat spelled out: resuming one session per
        # agent grew with every grid picture it had looked at, up to 80 s a turn against 7-15 s fresh.
        recent = "\n".join(f"{'User' if m['role'] == 'user' else 'You'}: {m['text']}" for m in agent["messages"][-8:])
        context = (f"[Agent: {agent['name']}. Soul: {agent['soul']}. Look: {agent['look']}. "
                   f"First description: {agent['description']}]\n[Conversation so far:\n{recent}]")
        if agent["messages"] and agent["messages"][-1].get("ask"):
            context += (f"\n[The user just picked number {agent['messages'][-1]['ask']} and was asked to lock it in or "
                        f"say what to fine-tune. It is the one in focus: pick 0. A change request is \"refine\" with "
                        f"pick 0; agreeing (\"ok\", \"lock it in\") is \"base\" with pick 0.]")
        seen = None
        if agent["grids"] and agent["grids"][-1]["candidates"]:
            CHAT_DIR.mkdir(exist_ok=True)
            seen = CHAT_DIR / f"grid-{uuid.uuid4().hex[:8]}.png"
            soulforge.sheet(agent["grids"][-1], seen)
            context += (f"\n[The latest grid is {seen.name}, candidates numbered 1-9. Look at it with the Read tool when "
                        f"the user describes a candidate instead of naming its number.]")
        job["status"] = "Thinking …"
        try:
            answer, _ = ask_claude(f"[Reply in English.]\n{context}\n\nNew message:\n{message}", None, ghost=True,
                                   see=bool(seen), system=SOUL_SYSTEM, schema=SOUL_SCHEMA)
        finally:
            if seen:
                seen.unlink(missing_ok=True)
        agent["messages"].append(said)  # only now: a turn Claude never answered leaves no trace
        agent["name"], agent["soul"] = answer["name"] or agent["name"], answer["soul"] or agent["soul"]
        reply = {"role": "bot", "text": answer["reply"], "mood": answer.get("mood") or "happy"}
        chosen = self.soul_candidate(agent, answer["pick"])
        if answer["action"] == "base" and chosen:
            agent["base"] = reply["base"] = chosen
        agent["messages"].append(reply)
        soulforge.save(agent)
        if answer["action"] == "refine" and chosen:
            agent["look"] = answer["look"] or agent["look"]
            self.soul_refine(agent, chosen, agent["look"], soulforge.STRENGTH.get(answer["strength"], 0.4), reply, job,
                             answer["variations"], edits=answer["strength"] == "keep")
        elif answer["action"] in ("grid", "refine"):  # refine with nothing chosen yet: start fresh
            agent["look"] = answer["look"] or agent["look"]
            self.soul_grid(agent, agent["look"], job, answer["variations"] if answer["action"] == "grid" else None)
            reply["grid"] = len(agent["grids"]) - 1
        return soulforge.save(agent)

    def soul_polish(self, agent: dict, message: str, said: dict, job: dict, undo: bool = False,
                    restore: bool = False) -> dict:
        """After lock-in: each message is one detail edit of the base image; undo and restore take edits back."""
        if restore:
            soulforge.restore(agent)
            agent["messages"] += [said, {"role": "bot", "text": "Back to the locked-in image; all edits are dropped."}]
            return soulforge.save(agent)
        if undo:
            gone = soulforge.undo(agent)
            agent["messages"] += [said, {"role": "bot", "text": f"Undone: {gone['instruction']}" if gone
                                         else "There is no edit to undo."}]
            return soulforge.save(agent)
        number = re.fullmatch(r"(?:number|nr\.?|no\.?|#)?\s*([1-9])\.?", message.strip(), re.I)
        if number and agent.get("grids") and agent["grids"][-1].get("polish"):
            chosen = self.soul_candidate(agent, int(number[1]))
            if chosen and not chosen.get("original"):
                edit = soulforge.take_variant(agent, chosen)
                agent["messages"] += [said, {"role": "bot", "mood": "happy",
                                             "edit": {"before": edit["before"]["file"], "after": edit["file"], "instruction": edit["instruction"]},
                                             "text": f"Number {chosen['number']} it is. Tell me what to change next, or undo to go back."}]
                return soulforge.save(agent)
        CHAT_DIR.mkdir(exist_ok=True)
        tag = uuid.uuid4().hex[:8]
        seen, locked = CHAT_DIR / f"base-{tag}.png", None
        copy_picture(agent["base"]["file"], seen)
        note = f"The base image (with all edits so far) is {seen.name}."
        if agent.get("edits"):
            locked = CHAT_DIR / f"locked-{tag}.png"
            copy_picture(agent["edits"][0]["before"]["file"], locked)
            note += (f" The locked-in image, before any edit, is {locked.name}. Edits so far: "
                     + "; ".join(e["instruction"] for e in agent["edits"]))
        recent = "\n".join(f"{'User' if m['role'] == 'user' else 'You'}: {m['text']}" for m in agent["messages"][-6:])
        job["status"] = "Thinking …"
        try:
            answer, _ = ask_claude(f"[Reply in English.]\n[Agent: {agent['name']}. {note}]\n[Look: {agent['look']}]\n"
                                   f"[Conversation so far:\n{recent}]\n\nNew message:\n{message}", None, ghost=True,
                                   see=True, system=POLISH_SYSTEM, schema=POLISH_SCHEMA)
        finally:
            for f in (seen, locked):
                if f:
                    f.unlink(missing_ok=True)
        if answer["action"] == "wake":
            return self.soul_idle(agent, said, job)
        if answer["action"] == "redo_frame" and answer.get("piece") in soulforge.PIECES:
            return self.soul_redo(agent, answer["piece"], said, job, answer["instruction"], answer.get("level") or "same",
                                  answer["reply"], answer.get("mood"))
        reply = {"role": "bot", "text": answer["reply"], "mood": answer.get("mood") or "happy"}
        if answer.get("look", "").strip():  # the description follows the picture, so a later redraw keeps the change
            agent["look"] = answer["look"].strip()
            agent["base"]["look"] = agent["look"]
        agent["messages"] += [said, reply]
        if answer["action"] == "variants" and answer.get("variations"):
            soulforge.save(agent)
            self.soul_refine(agent, agent["base"], agent["look"], 0, reply, job, answer["variations"], edits=True)
            agent["grids"][-1]["polish"] = True  # a pick from here is an edit of the base, not a new candidate
            return soulforge.save(agent)
        if answer["action"] == "undo" or (answer["action"] == "edit" and answer.get("redo") and not answer["from_locked"]):
            soulforge.undo(agent)
        elif answer["action"] == "restore" or (answer["action"] == "edit" and answer["from_locked"]):
            soulforge.restore(agent)
        soulforge.save(agent)
        if answer["action"] == "edit" and answer["instruction"].strip():
            job["status"] = "Editing the base image …"
            ensure_comfy()
            with gpu:
                edit = soulforge.polish(agent, answer["instruction"], live=self.soul_live(job),
                                        focus=answer.get("focus") or "whole")
            reply["edit"] = {"before": edit["before"]["file"], "after": edit["file"], "instruction": edit["instruction"]}
            # her own look at the result, said plainly. A second try on her own judgement never came out better in
            # 17 judged edits (it only cost 2-4 minutes), so the user decides what happens next
            job["status"] = "Checking the result …"
            verdict = self.soul_verify(agent, edit, message)
            if not verdict["done"] and verdict["problem"].strip():
                reply["text"] += f" One thing I see: {verdict['problem']} Tell me to fix it, or undo."
        return soulforge.save(agent)

    @staticmethod
    def soul_verify(agent: dict, edit: dict, request: str) -> dict:
        """Her own look at an edit: did the asked change really happen, cleanly? If not, a corrected instruction."""
        CHAT_DIR.mkdir(exist_ok=True)
        tag = uuid.uuid4().hex[:8]
        before, after = CHAT_DIR / f"before-{tag}.png", CHAT_DIR / f"after-{tag}.png"
        copy_picture(edit["before"]["file"], before)
        copy_picture(edit["file"], after)
        try:
            verdict, _ = ask_claude(f"The user asked: \"{request}\"\nThe edit instruction was: {edit['instruction']}\n"
                                    f"Before: {before.name}. After: {after.name}.", None, ghost=True, see=True,
                                    system=VERIFY_SYSTEM, schema=VERIFY_SCHEMA)
        except RuntimeError:
            return {"done": True, "problem": "", "retry": ""}  # a failed check must not cost the edit
        finally:
            before.unlink(missing_ok=True)
            after.unlink(missing_ok=True)
        return verdict

    @staticmethod
    def soul_candidate(agent: dict, n: int) -> dict | None:
        """Candidate n (1-9) of the latest grid, or for 0 the one being refined."""
        if n == 0:
            return agent.get("pick")
        candidates = agent["grids"][-1]["candidates"] if agent["grids"] else []
        if 1 <= n <= len(candidates) and candidates[n - 1]:
            return {**candidates[n - 1], "grid": len(agent["grids"]) - 1, "number": n}
        return None

    def soul_refine(self, agent: dict, chosen: dict, look: str, denoise: float, reply: dict, job: dict,
                    looks: list[str] | None = None, edits: bool = False) -> None:
        """The chosen candidate into the middle, eight variations around; the reply shows the new grid."""
        agent["pick"] = chosen
        if reply not in agent["messages"]:
            agent["messages"].append(reply)
        soulforge.save(agent)

        def progress(i, grid):
            job["status"] = f"Rendering variation {i + 1} of {soulforge.GRID - 1} …"
            job["candidates"], job["slot"] = list(grid["candidates"]), grid["slot"]
        ensure_comfy()
        with gpu:
            soulforge.render_variations(agent, chosen, look, denoise, progress, looks, live=self.soul_live(job), edits=edits)
        reply["grid"] = len(agent["grids"]) - 1

    def soul_grid(self, agent: dict, look: str, job: dict, looks: list[str] | None = None) -> None:
        def progress(i, grid):
            job["status"] = f"Rendering candidate {i + 1} of {soulforge.GRID} …"
            job["candidates"], job["slot"] = list(grid["candidates"]), grid["slot"]  # the page shows each as it lands
        ensure_comfy()
        with gpu:
            soulforge.render_grid(agent, look, progress, live=self.soul_live(job), looks=looks)

    @staticmethod
    def soul_live(job: dict):
        """Sampler steps and ComfyUI's preview frames of the picture forming, served by /api/job/<id>/preview."""
        def update(step=None, total=None, preview=None):
            if step is not None:
                job["step"], job["total"] = step, total
            if preview is not None:
                job["_preview"] = preview
                job["previews"] = job.get("previews", 0) + 1
        return update

    def generate(self, req):
        """Again on a Dreamforge picture: the same prompt and format, a new seed (or the given one)."""
        prompt = str(req.get("prompt", "")).strip()
        if not prompt:
            raise ValueError("Please enter a prompt.")
        answer = {"prompt": prompt, "width": int(req.get("width") or 1024), "height": int(req.get("height") or 1024)}
        return self.render(answer, bool(req.get("ghost")), req, seed=req.get("seed"))

    def edit(self, req):
        """Edit by instruction. The source is a gallery image (path under output/) or an upload as a data URL."""
        prompt = str(req.get("prompt", "")).strip()
        if not prompt:
            raise ValueError("Please describe what should change.")
        ghost = bool(req.get("ghost"))
        ref = str(req.get("source", ""))
        source_ref = None
        if req.get("upload"):
            data = base64.b64decode(str(req["upload"]).split(",", 1)[-1])
            if ghost:
                source = Image.open(BytesIO(data))  # a ghost upload never touches the disk
            else:
                # Uploads live in output/uploads, so results can link back to them; history() only reads output/*.json.
                source = morpheus.OUTPUT / "uploads" / f"{time.strftime('%Y%m%d-%H%M%S')}.png"
                source.parent.mkdir(parents=True, exist_ok=True)
                source.write_bytes(data)
        elif ref.startswith("ghost/"):
            source = ghost_image(ref)
            source_ref = ref if ghost else ""  # a kept result must not link to a ghost that will vanish
        else:
            source = (morpheus.OUTPUT / ref).resolve()
            if morpheus.OUTPUT.resolve() not in source.parents or not source.is_file():
                raise ValueError("Please pick a source picture.")
        tmp = None
        if isinstance(source, Image.Image):  # an upload in ghost mode or a ghost picture: the worker reads a file
            tmp = Path(tempfile.mkdtemp(prefix="morpheus-edit-")) / "source.png"
            source.convert("RGB").save(tmp)
        if source_ref is None and isinstance(source, Path):  # the gallery links back to a source under output/
            try:
                source_ref = source.resolve().relative_to(morpheus.OUTPUT.resolve()).as_posix()
            except ValueError:
                source_ref = str(source)
        try:
            seed = dreamforge.new_seed(req.get("seed"))
            picks = dreamforge.picked("edit", req.get("loras"))
            work = dreamforge.edit_job(prompt, tmp or source, seed, picks)
            job = req.get("_job") if req.get("_job") is not None else {}
            out = self.engine_job(job, work, work["params"].get("steps", 4))
        finally:
            if tmp:
                shutil.rmtree(tmp.parent, ignore_errors=True)
        meta = dreamforge.keep("edit", prompt, Path(out["files"][0]), seed, out.get("seconds"), ghost, source_ref, picks=picks)
        return ghost_keep(meta) if ghost else meta

    ENGINE_PHASES = {"loading_model": "Loading the models", "encoding_text": "Reading the prompt", "inference": "Rendering",
                     "decoding": "Decoding the video", "postprocessing": "Upscaling", "starting_wsl": "Starting WSL"}

    # keep-warm choice from the page -> seconds the WSL worker keeps the model loaded after a job
    WSL_KEEP = {"wsl": 20, "wsl10": 600, "wsl30": 1800}

    def engine_job(self, job: dict, work: dict, total: int | None, engine: str = "wsl10") -> dict:
        """One render or upscale in the WSL worker (engine/wsl_runner.py) under the GPU lock, ComfyUI stopped first: the engine
        and ComfyUI never share the GPU. Progress goes to the job the page polls; the worker's per-phase steps are summed
        over phases. Stop (/api/playground/stop) kills the worker."""
        stopped = lambda: job.get("_stop")
        job.update(phase="Waiting for the GPU", step=0, total=total)
        seen = {"offset": 0, "key": None, "step": 0}

        def progress(ev):
            job["phase"] = self.ENGINE_PHASES.get(ev.get("phase"), str(ev.get("phase") or "Working").replace("_", " ").capitalize())
            if ev.get("image") and job.get("count", 1) > 1:
                job["phase"] += f" {ev['image']}/{job['count']}"
            if ev.get("preview"):  # the image worker's step preview (a small JPEG it rewrites), served by /api/job/<id>/preview
                try:
                    pv = str(ev["preview"])
                    pv = pv[5].upper() + ":" + pv[6:] if pv.startswith("/mnt/") else pv
                    job["_preview"] = Path(pv).read_bytes()
                    job["previews"] = job.get("previews", 0) + 1
                except OSError:
                    pass
            step, of = ev.get("step"), ev.get("total")
            if step is None or not of:
                return
            key = (ev.get("phase"), of)
            if key != seen["key"]:  # a new sampling phase: the steps before it count
                if seen["key"] is not None and seen["key"][0] == "inference":
                    seen["offset"] += seen["key"][1]
                seen["key"] = key
            if ev.get("phase") == "inference":
                job["step"] = seen["offset"] + step
                job["total"] = max(total or 0, seen["offset"] + of)
            elif total is None:  # an upscale: its own counter
                job["step"], job["total"] = step, of

        keep = self.WSL_KEEP.get(engine, self.WSL_KEEP["wsl10"])
        with gpu:
            if stopped():
                raise ValueError("Stopped.")
            job["phase"] = "Stopping ComfyUI"
            morpheus.stop_comfy()
            job["phase"] = "Waiting for free RAM"
            engine_wsl.wait_for_ram(stopped)
            job["phase"] = "Starting the engine"
            return engine_wsl.run(work, progress, stopped, keep_warm=keep)

    def playground_render(self, req):
        """Render the Playground with the engine (H3 10Eros). The settings are frozen when Render is
        pressed (snapshot); the finished clip moves into the playground's clips/ with its meta json."""
        play_id = str(req.get("id", ""))
        snap = playground.snapshot(play_id)
        studio.run_source(play_id)  # Studio: refuses a render from a read-only rendered tile
        settings = engine_jobs.render_settings(snap, playground.folder(play_id), seed=snap.get("seed"))
        out = self.engine_job(req.get("_job", {}), {"kind": "render", "settings": settings}, snap["total_steps"],
                              engine=str(req.get("engine") or "wsl10"))
        meta = playground.add_clip(play_id, Path(out["file"]), snap, seed=settings["seed"], seconds=out["seconds"])
        return meta

    def playground_remaster(self, req):
        """Remaster (seed_2026_11_16_remix_remaster): playground.remaster_run renders the shots one after the other; each
        one is a normal engine render (same GPU lock, same Stop)."""
        job, engine = req.get("_job", {}), str(req.get("engine") or "wsl10")

        def render(snap):
            settings = engine_jobs.render_settings(snap, playground.folder(snap["playground"]), seed=snap["seed"])
            return self.engine_job(job, {"kind": "render", "settings": settings}, snap["total_steps"], engine=engine), settings["seed"]

        return playground.remaster_run(str(req.get("id", "")), job, render)

    def image_render(self, req):
        """Image Playground render (seed image_playground): settings frozen at Render (snapshot), the job runs in the WSL warm
        worker (own SDXL / Qwen-Edit loops, H3-Image via WanGP), the pictures land on the playground's shelf with a sidecar."""
        play_id = str(req.get("id", ""))
        snap = image_playground.snapshot(play_id)
        studio.run_source(play_id)  # Studio: refuses a render from a read-only rendered tile
        job = req.get("_job", {})
        job["count"] = snap["count"]
        work, t0 = image_playground.worker_job(play_id, snap), time.time()
        if work is None:  # Resharpen "Swap only": no redraw, the picture itself gets the persona's face
            tmp = Path(tempfile.mkdtemp(prefix="morpheus-swap-")) / "picture.png"
            shutil.copyfile(playground.folder(play_id) / snap["inputs"][0], tmp)
            out = {"files": [str(tmp)], "seeds": [snap["seed"]]}
        else:
            out = self.engine_job(job, work, snap["total_steps"], engine=str(req.get("engine") or "wsl10"))
        files = out.get("files") or [out["file"]]
        if snap.get("persona"):  # Resharpen with a persona: her face goes back onto every result (seed muse_resharpen stage 2)
            persona = playground.folder(play_id) / snap["persona"]
            for f in files:
                swap_picture(persona, Path(f))
        if snap.get("mask"):  # seed resharpen_mask: outside the painted mask the source stays, the swap included
            d = playground.folder(play_id)
            for f in files:
                image_playground.composite_mask(d / snap["inputs"][0], Path(f), d / snap["mask"], int(snap["params"].get("feather", 16)))
        metas = image_playground.add_images(play_id, files, out.get("seeds") or [], snap,
                                             seconds=out.get("seconds") if work is not None and not snap.get("persona") else round(time.time() - t0))
        return {"images": metas, "state": image_playground.load(play_id)}

    TRY_MODELS = {"krea2": "muse_krea2", "h3_image": "h3_image", "sdxl": "janku_v5"}  # families the LoRAs tab can try without a reference picture

    def lora_try(self, req):
        """Mini renderer of the LoRAs tab (Glia seed lora_library_order): one picture of one prompt with this one LoRA loaded.
        Runs on a scratch image playground ("lora_try", not a Studio, so no gallery lists it) that keeps only the newest picture."""
        entry = lora_library.get(str(req.get("lora", "")))
        if not entry:
            raise ValueError("This LoRA is not in the library.")
        model = self.TRY_MODELS.get(entry["family"])
        if not model:
            raise ValueError(f"{lora_library.FAMILIES.get(entry['family'], entry['family'])} LoRAs need a reference picture or a video: not tried here.")
        prompt = str(req.get("prompt", "")).strip()
        if not prompt:
            raise ValueError("The prompt is empty.")
        slots = [{"id": entry["id"], "strength": req.get("strength", 1.0)}]
        who = str(req.get("character") or "")
        if who:  # "test with a character": her LoRA joins (at its top strength) and her trigger words open the prompt
            ch = lora_library.get(who)
            if not ch or ch.get("category") != "character" or ch["family"] != entry["family"]:
                raise ValueError("Pick a character LoRA of the same model family.")
            slots.append({"id": ch["id"], "strength": ch.get("strength_max", 1.0)})
            trig = str(ch.get("keywords", "")).strip()
            if trig and trig.lower() not in prompt.lower():
                prompt = f"{trig}, {prompt}"
        play_id = "lora_try"
        d = playground.folder(play_id)
        if not (d / "playground.json").is_file():
            playground.write(image_playground.fresh_state(play_id))
        shutil.rmtree(d / "images", ignore_errors=True)  # scratch: only the newest picture stays
        slots = slots + [{"id": "", "strength": 1.0}] * (image_playground.LORAS - len(slots))
        image_playground.save({"id": play_id, "model": model, "prompt": prompt, "seed": req.get("seed"), "count": 1, "loras": slots})
        out = self.image_render({"id": play_id, "_job": req.get("_job", {})})
        meta = out["images"][0]
        return {"image": f"/output/playground/{play_id}/{meta['image']}", "seed": meta["seed"], "seconds": meta.get("render_seconds"), "model": model}

    def mansion_render(self, req):
        """Mansion render (Glia seed mansion): Krea 2 t2i with one character LoRA in the WSL warm worker, the picture lands in
        that character's gallery with a sidecar."""
        snap = mansion.snapshot(req)
        work = mansion.worker_job(snap)
        out = self.engine_job(req.get("_job", {}), work, snap["total_steps"], engine=str(req.get("engine") or "wsl10"))
        files, seeds = out.get("files") or [out["file"]], out.get("seeds") or []
        return {"picture": mansion.add_result(snap, Path(files[0]), seeds[0] if seeds else None, out.get("seconds"))}

    def training_model(self, wid, req):
        """(writer entry, key) for a Training or Mansion call; the key comes with the request, is used for that one call and never stored."""
        writer, key = training.writer(wid), str(req.get("key") or "").strip()
        if writer["via"] == "openrouter" and not key:
            raise ValueError(f"{writer['label']} needs your OpenRouter key. Log in once under Dreamforge (Key) or Cloud.")
        return writer, key

    def training_start(self, req):
        """Dreamforge Training: a new round; the brain writes the prompts and the pictures render in a thread, the page polls the round."""
        writer, key = self.training_model(req.get("writer"), req)
        r = training.new_round(req)
        job = TRAIN_JOBS[r["id"]] = {}

        def ask(message, system, schema):
            if writer["via"] == "openrouter":
                return chat_models.ask_openrouter(writer, key, message, [], system, schema, max_tokens=training.WRITER_TOKENS)
            return ask_claude(message, None, ghost=True, system=system, schema=schema, timeout=300, model=writer["id"])[0]

        def render(prompt, loras, seed, width=1024, height=1024):
            picks = dreamforge.picked("generate", [{"id": l["id"], "strength": l["strength"]} for l in loras if not l.get("forced")])
            for l in loras:  # the round's style (training.round_style): loaded past the agent switch and the per-picture limit
                e = lora_library.get(l["id"]) if l.get("forced") else None
                if e and lora_library.file_path(e).is_file():
                    picks.append({"id": e["id"], "name": e["name"], "category": e.get("category", ""),
                                  "path": str(lora_library.file_path(e).resolve()), "strength": float(l["strength"])})
            work = dreamforge.generate_job(prompt, width, height, seed, picks)
            return self.engine_job(job, work, work["params"]["steps"])["files"][0]

        threading.Thread(target=training.run, args=(r["id"], ask, render, lambda: job.get("_stop")), daemon=True).start()
        return r

    def training_stop(self, req):
        job = TRAIN_JOBS.get(str(req.get("id", "")))
        if job is not None:
            job["_stop"] = True
        return {"ok": job is not None}

    def training_coach(self, req):
        """Close the round's rating (once) and let the coach look at it in a thread: the model that wrote the round (the user, 2026-12-16)."""
        rid = str(req.get("id", ""))
        r = training.load(rid)
        writer, key = self.training_model((r.get("writer") or {}).get("id"), req)  # before finish: without a key nothing changes
        if rid in training.COACHING:
            return r  # already at it: a second click must not pay twice
        training.COACHING.add(rid)
        try:
            if r["status"] == "rate":
                training.finish(rid)
            training.clear_error(rid)  # asked again: the page shows it working, not the last error
        except Exception:
            training.COACHING.discard(rid)
            raise
        def ask(message, system, schema, pictures):  # the coach looks at the flagged pictures itself (copies in CHAT_DIR, Read tool)
            CHAT_DIR.mkdir(exist_ok=True)
            for name, src in pictures.items():
                shutil.copyfile(src, CHAT_DIR / name)
            try:
                if writer["via"] == "openrouter":  # the pictures go along in the message, there is no tool to open them
                    message = message.replace(READ_TOOL, "").replace("(they are in your working folder)", "(attached)")
                    return chat_models.ask_openrouter(writer, key, message, [CHAT_DIR / n for n in pictures], system, schema, max_tokens=training.WRITER_TOKENS)
                return ask_claude(message, None, ghost=True, see=bool(pictures), system=system, schema=schema, timeout=480, model=writer["id"])[0]
            finally:
                for name in pictures:
                    (CHAT_DIR / name).unlink(missing_ok=True)

        threading.Thread(target=training.coach, args=(rid, ask), daemon=True).start()
        return training.load(rid)

    def mansion_life_prompt(self, req):
        """Bring to life: the brain looks at the gallery picture (a copy in CHAT_DIR, Read tool) and writes the H3 prompt."""
        writer, key = self.training_model(req.get("writer"), req)
        schema = mansion.life_schema(req)
        name = f"life_{time.time_ns():x}.png"  # own name per call: two prompts may be asked at once
        system, message, src = mansion.life_brief(req, name)
        CHAT_DIR.mkdir(exist_ok=True)
        shutil.copyfile(src, CHAT_DIR / name)
        try:
            if writer["via"] == "openrouter":  # the picture goes along in the message, there is no tool to open it; strict mode wants every field
                out = chat_models.ask_openrouter(writer, key, message.replace(mansion.LIFE_LOOK, "LOOK at the attached picture first"), [CHAT_DIR / name], system,
                                                 {**schema, "required": list(schema["properties"])})
            else:
                out, _ = ask_claude(message, None, ghost=True, see=True, system=system, schema=schema, timeout=240, model=writer["id"])
        finally:
            (CHAT_DIR / name).unlink(missing_ok=True)
        return mansion.life_answer(out, bool(req.get("loop")) and mansion.life_at(req) == "start", mansion.life_at(req))

    def mansion_life_render(self, req):
        """Bring to life: one 5 or 10 s H3 clip from a gallery picture; it waits for the GPU in line with every other render."""
        snap = mansion.life_snapshot(req)
        settings = mansion.life_settings(snap)
        out = self.engine_job(req.get("_job", {}), {"kind": "render", "settings": settings}, snap["total_steps"],
                              engine=str(req.get("engine") or "wsl10"))
        return {"clip": mansion.add_clip(snap, Path(out["file"]), settings["seed"], out.get("seconds"))}

    def mansion_upscale(self, req):
        """A gallery clip to 2K or 4K (RelayVSR) as a new clip beside it; it waits for the GPU in line like every render."""
        mp4, snap, factor = mansion.upscale_source(req)
        out = self.engine_job(req.get("_job", {}), {"kind": "upscale", "video": str(mp4), "upsampling": engine_jobs.upscale_request("relayvsr", factor)}, None, engine="wsl10")
        return {"clip": mansion.add_clip(snap, Path(out["file"]), snap.get("seed"), out.get("seconds"))}

    def mansion_auto_prompts(self, req):
        """Auto Mode: the next n prompts for one character (or, with `ids`, one prompt each for several), written by Claude's CLI (the user's login, no
        extra cost) or by the OpenRouter model picked on the page (the user's key, real credit, one call per batch)."""
        writer, key = self.training_model(req.get("writer"), req)
        ids = mansion.auto_ids(req["ids"]) if "ids" in req else None
        schema = mansion.AUTO_SCHEMA_ALL if ids else mansion.AUTO_SCHEMA
        system, message, n = mansion.auto_brief({**req, "ids": ids})
        if writer["via"] == "openrouter":
            out = chat_models.ask_openrouter(writer, key, message, [], system, schema, max_tokens=training.WRITER_TOKENS)
        else:
            out, _ = ask_claude(message, None, ghost=True, system=system, schema=schema, model=writer["id"])
        return {"prompts": mansion.auto_clean(out, n, ids), **({"ids": ids} if ids else {})}

    def playground_upscale(self, req):
        """Upscale a shelf clip (G4/G13): RelayVSR (quick) or SeedVR2 3B (best), x1.5 to x4 in 0.5 steps. The result is
        a new clip next to the source; its meta links the source."""
        play_id, video = str(req.get("id", "")), str(req.get("video", ""))
        method = str(req.get("method", ""))
        upsampling = engine_jobs.upscale_request(method, req.get("factor"))
        mp4, meta = playground.clip_meta(play_id, video)
        out = self.engine_job(req.get("_job", {}), {"kind": "upscale", "video": str(mp4), "upsampling": upsampling}, None,
                              engine=str(req.get("engine") or "wsl10"))
        snap = playground.upscaled_snap(meta, video, method, engine_jobs.UPSCALERS[method], float(req.get("factor")))
        return playground.add_clip(play_id, Path(out["file"]), snap, seed=meta.get("seed"), seconds=out["seconds"])

    def studio_import_clip(self, req):
        """A video from the disk (sent through /api/upload first) onto the Studio shelf. The upload is gone afterwards."""
        upload = str(req.get("upload", ""))
        if not re.fullmatch(r"[0-9a-f]{1,32}", upload) or not (UPLOADS / upload).is_file():
            raise ValueError("The upload is gone. Please pick the video again.")
        try:
            return playground.import_clip(str(req.get("id", "")), UPLOADS / upload, str(req.get("name", "")))
        finally:
            (UPLOADS / upload).unlink(missing_ok=True)

    def job_stop(self, req):
        job = JOBS.get(str(req.get("job", "")))
        if job:
            job["_stop"] = True
        return {"ok": bool(job)}

    def upload(self):
        """Store a raw upload (the video) in chunks and hand back its id."""
        length = int(self.headers.get("Content-Length", 0))
        if not length:
            return self.send_json({"error": "Empty upload."}, 400)
        UPLOADS.mkdir(exist_ok=True)
        upload_id = f"{time.time_ns():x}"
        with open(UPLOADS / upload_id, "wb") as f:
            while length:
                chunk = self.rfile.read(min(length, 1 << 20))
                if not chunk:
                    break
                f.write(chunk)
                length -= len(chunk)
        self.send_json({"id": upload_id})

    def ghost_clear(self, req):
        with ghost_lock:
            GHOST.clear()
        for sid in [k for k, v in self.PENDING_EDIT.items() if v["ghost"]]:
            self.PENDING_EDIT.pop(sid, None)
        return {"ok": True}

    def delete(self, req):
        """Delete one gallery picture from disk: the picture, its raw version and the sidecar. Edit sources in
        output/uploads stay, other results may still link to them."""
        ref = str(req.get("image", ""))
        if ref.startswith("ghost/"):
            with ghost_lock:
                GHOST.pop(ref.removeprefix("ghost/"), None)
            return {"ok": True}
        out = morpheus.OUTPUT.resolve()
        for sidecar in out.glob("*.json"):
            try:
                meta = json.loads(sidecar.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if ref not in (meta.get("image"), meta.get("raw")):
                continue
            for name in {meta.get("image"), meta.get("raw")} - {None}:
                f = (out / name).resolve()
                if f.parent == out:  # never outside output/
                    f.unlink(missing_ok=True)
            sidecar.unlink()
            print(f"Morpheus: deleted {sidecar.stem} ({time.strftime('%H:%M:%S')})", flush=True)
            return {"ok": True}
        raise ValueError("This picture is not in the gallery.")


yumeko.ask_claude, yumeko.ensure_comfy, yumeko.CHAT_DIR = ask_claude, ensure_comfy, CHAT_DIR

yumeko._unstick()  # panels cut off by the last restart are free again
yumeko.register_all()
yumeko_auto.resume_all()
try:
    mansion.sync_library()  # the characters as category Character in the LoRA library
except Exception:
    traceback.print_exc()


if __name__ == "__main__":
    print(f"Morpheus is running on http://127.0.0.1:{PORT}")
    threading.Thread(target=sample_gpu, daemon=True).start()
    # Listens on the home network too (the user, 2026-11-15): laptop and phone reach it at http://<this PC>:5196.
    # There is no login: anyone on the home network can use it (the router keeps the internet out). MORPHEUS_HOST=127.0.0.1 closes it again.
    ThreadingHTTPServer((os.environ.get("MORPHEUS_HOST", "0.0.0.0"), PORT), Handler).serve_forever()
