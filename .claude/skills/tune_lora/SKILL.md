---
name: tune_lora
description: Tune an existing LoRA in Morpheus' library so Dreamforge uses it consistently - find what goes wrong (limbs, anatomy, pose), A/B test better example prompts with fixed seeds, then write the winners into the entry as prompt, prompt2, recipe and angle variants. Use when the user says a LoRA gives bad or inconsistent pictures (e.g. "Rear Admiral has leg problems"), or asks to improve, tune, test or write better prompts or recipes for a library LoRA.
---

# tune_lora

Goal: for one library LoRA, find wording that gives **good pictures on most seeds**, and file it so Dreamforge's agent actually uses it. Takes as long as it takes (many renders); say what you are on in a line now and then. Glia seed: `lora_library_order`.

## What Dreamforge sees (read first, it decides what is worth tuning)

`lora_library.prompt_block` gives the agent per LoRA only: id, category, name, **trigger words**, **when**, strength range, and (matched LoRAs only) **recipe** and **angle variants**. It never sees `prompt`, `prompt2` or `info`; those are for the example picture and the user. So a tuned wording only helps Dreamforge if it lands in `recipe` / `variants` (or `when` / `keywords`).

- `recipe` (≤ 600 chars): **only invariants** that stop anatomy breaking: limb positions, who is where. **Never** scene, light, outfit, hair, camera or mood, or every picture of that LoRA looks the same.
- `variants` (≤ 5 lines): other **tested** camera angles / poses of the same act. The agent rotates one per picture. Only angles you rendered and judged good.
- `prompt` / `prompt2`: two different full example prompts (the UI's +P button, the example picture). Characters in all prompts are explicitly adult (e.g. "adult woman, about 30 years old"); `tools/lora_examples.adult_ok` refuses minor wording and ages under 18.

## Steps

1. **Read the entry** from `models/loras/video/library.json` (id, family, prompt, when, info, strength range) and the safetensors header (`ss_num_train_images`, captions in `ss_tag_frequency`: no captions means no trigger words, the pose must be spelled out in the prompt).
2. **Diagnose.** Look (Read) at the entry's example picture and 2-3 baseline renders. Name the failure in plain words: crossed or missing limbs, wrong count of feet, cropped legs, mirrored pose, face not turned, wrong who-is-where. Ask the user only if the failure is unclear from what they said.
3. **Write 2-4 prompt variants.** First the baseline (the current `prompt`, adult wording added), then variants that add one thing: explicit limb positions (thighs, knees, lower legs, feet, his knees relative to hers), camera level, "four distinct legs, correct anatomy, no tangled limbs". Change one factor per variant so the A/B means something.
4. **Render.** Put the variants in a JSON file in the scratchpad, then (server running, game not running):
   `.venv/Scripts/python.exe tools/lora_tune.py --id <id> --variants <file> --seeds 101,202,303 --strength <mid of range>`
   It renders a row per variant, a column per seed, and writes `output/lora_tune/<id>/sheet.png`. Run it in the background; it waits while the GPU is busy. Krea 2: about 1 min per picture.
5. **Judge honestly.** Read every picture, not only the sheet. Count what is wrong per variant (limbs, anatomy, crop, face). A trend over 3 seeds is a trend, not proof: say so. If no variant is clean, iterate (one more round with the best variant plus one new factor) before filing.
6. **Show the user** the sheet on the Canvas: widget `image`, props `{src: <absolute path>, caption}`. Say what won and why in two lines.
7. **Variants round (optional, with a GO).** Render the winning recipe with 2-3 other camera angles on the same seeds; keep the ones that stay clean as `variants`. A recipe fixes anatomy only; check that the pictures still differ in scene and light.
8. **File it.** Back up first: `cp library.json library.backup-before-<id>-tune-<date>.json` (in `models/loras/video/`). Then write `prompt`, `prompt2` (a clearly different motif), `recipe`, `variants`, and a one-line note in `info` through the LoRAs tab's update route (`/api/loras/video/update`) or by editing `library.json` directly (the server re-reads it per request). Do not overwrite anything the user wrote by hand without saying so.
9. **Report** in a few lines: failure found, what won, what is filed, what is only a guess (seeds, strengths not covered).

## Rules

- The user's own words about what is wrong come first; do not "fix" something they did not mention.
- Characters in every render and prompt are clearly adult. If a result looks youthful, do not file it; change the wording or the strength and re-render.
- GPU: never start while Wow.exe runs or the server is busy with the user's job; `lora_tune.py` waits by itself, do not kill other jobs.
- Never run it against the user's real playgrounds: the tool makes a throwaway one.
- Outputs stay in `output/lora_tune/`; nothing is deleted.
