# Morpheus

AI image studio — generate, edit, face swap — running locally on the AMD Radeon RX 7900 XT (20 GB),
driven from the web UI, the command line or by Glia. v0.2 (formerly Imageer).

## Web UI

```
start_morpheus.ps1        # serves http://127.0.0.1:5196 and opens the browser
```

Laid out like a chat app: past **sessions** on the left (kept in the browser's `localStorage`), the
current session in the middle with every result inline as a clickable thumbnail, and a composer at
the bottom. Top right: **Ghost** mode and the light/dark switch (follows the system until chosen).
The look is 16-bit cyberpunk: Silkscreen and VT323 pixel type for the chrome, Inter for text, neon
cyan and magenta, stepped corners, CRT scanlines (never over pictures); logo and favicon in `web/`.

The header shows ComfyUI's state (idle, thinking while Claude writes the prompt, rendering with its queue,
off), VRAM in use and GPU load. Both come from the Windows GPU performance counters, so they count every
program, like Task Manager; a PowerShell sampler started by the server reads them each second and ends
with it. Hovering VRAM lists the top 3 programs on the card plus everything else, so the rows add up
(per process it reads "Local Usage", what is resident; "Dedicated Usage" counts the desktop's mapped buffers
again). Under ComfyUI, and when hovering its state, come its loaded models with their kind and how much of
each sits on the card. ComfyUI has no route for that, so `comfy_ext/morpheus_status.py` adds
`/morpheus/loaded`; the server copies it into `ComfyUI/custom_nodes` whenever it starts ComfyUI.
The GPU temperature comes from AMD's driver library (`atiadlxx.dll`, ADL PMLog: edge, hotspot, memory, fan),
since Windows has no counter for it; hovering shows all four, and it hides on cards without ADL. Sessions with a job running get a red REC dot in the list.

ComfyUI starts only when Soulforge or Yumeko need it (no warm-up render at boot since the Dreamforge rework). Every render shows its step count and a live, pixelated preview; a
finished picture arrives with a scanline reveal. Jobs run in the background on the server, so a
reload mid-render picks the result up again.

Dreamforge is a chat (Glia seed `dreamforge_wsl_rework`, 2026-12-09; Manual and Guise are gone): describe the picture,
Claude (Claude Code CLI, `claude -p --model sonnet`) writes the English prompt and picks format and LoRAs, then the WSL
engine renders. Two models, nothing else:

- **Generate: Z-Image-Turbo** (`engine/wsl/image/zimage.py`, diffusers ZImagePipeline; DiT stored fp8, encoder bf16, all
  on the card at ~15 GB). Warm about 13 s per picture, the first one after the worker starts about a minute.
- **Edit: Qwen-Image-Edit 2511** (the Studio's own loop), Lightning 4-step always on. "make it night" edits the
  session's latest picture; an attached picture (paperclip, paste or drop) is edited or used as a style reference.
  With a reference picture, generate runs a **refine loop**: Claude compares each result and re-prompts, at most 5 rounds.

Every result has **Again** (same prompt, format and LoRAs, new seed), **Edit**, **Copy prompt** and **Open**, and shows the
LoRAs it used as chips. **Gallery** (bottom left) shows all saved pictures. **Ctrl+K** opens a command palette.

### LoRAs

`dreamforge.json` lists the LoRAs the agent may turn on: a LoRA library id (Settings), the model (generate / edit),
strength, `always`, and a rule for **when** it fires. Glia keeps the file; the user adds the files in Settings. The
composer's **⚙ LoRAs** shows the list read-only. Z-Image LoRAs are merged into the fp8 weights (a weight is rebuilt from
the checkpoint, so taking one off is exact); ComfyUI-style keys (`layers.N.attention.qkv`) are mapped by hand.

| LoRA | Model | When |
|---|---|---|
| Mystic XXX v7 | Z-Image | nudity / explicit adult content wanted, adults only, 0.8 |
| Comics Factory Opus | Z-Image | comic / graphic-novel look, 0.75 |
| Instapic v1 | Z-Image | selfie / phone-snapshot look, 0.8 |
| Lightning 4-step | Qwen-Edit | always |
| Anything2Real | Qwen-Edit | art → photo |
| Multiple Angles | Qwen-Edit | another camera angle (`<sks> …`) |

### Ghost mode

The **Ghost** button (top right) turns on a mode where nothing is stored — for trying things out.
All modes work in a separate, unsaved session; the accent turns neon pink and ghost results get
dashed frames.

- Pictures and edits stay in the server's memory (last 40, `GHOST` in `server.py`), served from
  `/output/ghost/` with `Cache-Control: no-store`. No sidecar, no gallery entry.
- The WSL worker's PNG is read into memory and deleted; a ghost edit's source goes through a temp file that is removed.
- Ghost uploads stay in the page and in memory, never in `output/uploads`.
- Chat runs with `--no-session-persistence` (no session file); the page sends the ghost
  conversation along each turn instead, and none of it goes to `localStorage`.
- Turning ghost mode off, or restarting the server, discards everything.

Claude runs from `%TEMP%\imageer-chat` (outside `C:\dev`, so no project CLAUDE.md is loaded; still the
pre-rename name, so old chat sessions resume). It has no tools, except Read when a picture is
attached; the picture is copied into that folder for the turn and deleted right after.

## Stack

- ComfyUI (cloned in `ComfyUI/`), Python 3.12 venv in `.venv/`
- PyTorch 2.9.1 for ROCm 7.2.1 on Windows, from `repo.radeon.com/rocm/windows/rocm-rel-7.2.1/`
- ComfyUI is started with `--reserve-vram` (VRAM held by other programs + 1 GB) and
  `--preview-method latent2rgb` for the live preview

## Gotchas

- **`av` is pinned to 17.0.0.** Windows Smart App Control blocks the DLLs of newer PyAV builds
  (17.0.1, 19.x); older ones lack APIs ComfyUI imports at startup. Don't let pip upgrade it.
- **Models as fp8.** With models at full precision, ComfyUI streams weights between RAM and VRAM and
  a picture takes minutes instead of seconds.
- **Z-Image's text encoder runs on the GPU** (a new prompt 59 s → ~20 s).
- **Reserve VRAM for the desktop.** Without `--reserve-vram`, a render that spills over what Windows
  and other apps hold slowed from 1.2 s to 81 s per step.
- The first runs after a fresh install are slower while ROCm warms up its kernels.
