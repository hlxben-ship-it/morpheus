---
name: add_lora
description: File a LoRA from a Civitai link into Morpheus' LoRA library, completely (family, category, trigger words, "when to use", strength, picture, source). Use when the user pastes a civitai.com model link and wants the LoRA added, or asks to read a model page for an existing library entry.
---

# add_lora

The user pastes a Civitai link. You read the whole model page, look at the example pictures, decide what the LoRA is for, and file it. The user corrects afterwards in the LoRAs tab. Glia seed: `lora_library_order`.

Run everything from `C:/dev/morpheus` with the project venv: `.venv/Scripts/python.exe tools/civitai_lora.py …`. The Civitai token is in `.env` (`CIVITAI_TOKEN`); the helper uses it. Never print it, never put it in a URL, never write it anywhere.

## Steps

1. **Read.** `civitai_lora.py info "<link>" --out <scratch dir>` prints the model as JSON: title, version, `base_model`, `family_guess`, `trigger_words`, `description`, `files`, `examples` (with the prompts and settings each picture was made with) and `saved_examples` (pictures on disk).
   - `family_guess` null or not a family the library has (krea2, qwen_edit, h3_image, sdxl, minimax_h3): **stop and report** the base model; download nothing. A base model that looks like a family but the header later disagrees is reported, never forced.
   - No `.safetensors` file, early access, removed, 401/403/404/429: report the helper's message. No retry loop.
2. **Look.** Open 2–3 of the saved example pictures with Read. Read the description in full. What does the LoRA do — a whole topic as a base, one act, a body feature, a look, a slider, an edit tool (a person is a character LoRA: not here)?
3. **Decide the fields** (the library's rules, `lora_library.py`):
   - `category`: one of `concept` (a whole topic as a base), `act` (a sexual act or position), `pose` (non-sexual pose), `body` (anatomy / body features), `outfit` (a garment or costume: harness, lingerie, uniform), `style` (the look of the whole picture), `slider` (negative min, ± range), `tool` (edit / quality helper). Required.
   - `name`: a plain description of what it is **for** (≤ 40 characters, no trigger words, no version noise): "Realistic NSFW base", not "snofs v1 6". Civitai's own title is kept automatically as the old label.
   - `when`: one sentence the Dreamforge agent reads to decide whether the wish needs it ("she rides him facing away, seen from behind"). From what you saw and read, not from the title.
   - `keywords`: the trigger words (default: the model's `trigger_words`).
   - `strength_min` / `strength_max`: from the author's recommendation in the description or the examples' LoRA weights; for a slider its declared range; else 0.6–1.0.
   - `prompt` and `prompt2`: **two example prompts for two different motifs** (e.g. a different pose, setting, camera angle or look, not a reworded copy), taken from the author's examples but **rewritten as full natural sentences** (the user, 2026-12-14): trigger words first, then 3–5 plain sentences describing subject, pose, what the LoRA shows, setting, light and camera. Never paste a comma-separated tag list. If the page offers only one motif, write the second yourself from `when` + trigger words and a clearly different scene, and say in the report that it is yours.
   - `keywords` is a **plain comma-separated string**, never a JSON list (a list is stored as `['a', 'b']`). `info`: the description text (default). Do not overwrite anything the user already wrote on an existing entry.
   - `picture`: the saved example that shows the use best (its path from `saved_examples`).
   - If you cannot tell what it is for, say so and ask; do not invent a use.
4. **File.** `civitai_lora.py add "<link>" --fields '<json>'` with those fields. It downloads the file, reads the header (family check), refuses a duplicate (same sha256) and a missing category, stores the picture, and leaves **`agent` off**: the user switches a LoRA on for Dreamforge's agent after looking at it.
5. **Report in two lines:** what was filed (name, family, category, trigger words, strength) and what you guessed. Nothing more.

## Rules

- **Character LoRAs are not filed here.** The library refuses category `character`; a character LoRA (a person) is imported in the Morpheus **Mansion** tab, which then shows it in the library as Character by itself. If the link is a character LoRA, say so and stop.
- Only Civitai's API and the file / picture URLs it names are fetched. No scraping of the model page, no other sites.
- Only `.safetensors`. A file that is not a LoRA of a known family is reported.
- For an **existing** entry with a `url`: run `info` the same way, fill only the **empty** fields (`info`, `keywords`, `prompt`, `prompt2`, `when`) through the LoRAs tab's update route or ask the user; never replace what they wrote.
- If the library server is running it reads `library.json` on every request, so a new entry shows on the next reload of the LoRAs tab.
- Check the token still answers (`civitai_lora.py check`) before the first run of a session if a call returned 401.
