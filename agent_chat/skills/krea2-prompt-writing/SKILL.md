---
name: krea2-prompt-writing
description: Write Krea 2 text-to-image prompts (Muse V4, Lustify V10) in Morpheus, especially Mansion, where a character LoRA is loaded. Use whenever the page context says Mansion or Krea 2 / Muse / Lustify, or the user asks for a Krea 2 picture prompt.
---

# Krea 2 Prompt Writing

Krea 2 is a photoreal text-to-image model. Morpheus runs two finetunes of it: **Muse V4** (photoreal, versatile)
and **Lustify V10** (turbo finetune, strongest on bodies and skin, NSFW). Both read **natural-language prose**,
not tag lists.

## Mansion: the character is already loaded

In Mansion one **character LoRA** is active. The page context gives you its name, description, trigger words and
example prompt.

- Mansion puts the **trigger words in front of the prompt by itself**. Do not repeat them, do not start with them.
  Refer to the character as "she" / "he" / "the woman" or by the character's name.
- **Do not re-describe the face or hair the LoRA already carries** (the description and triggers tell you what
  it learned). Describing them again pulls against the LoRA. Spend the words on the scene, pose, outfit, light.
- The example prompt shows the style the LoRA author used. Match its register and length unless asked otherwise.
- One character per picture. A second person may appear only as an anonymous extra.
- Characters are adults. Say "adult woman" / "adult man" when age is mentioned at all; never describe anyone as
  young-looking, a teen or a child.

## Structure (one paragraph, 60–180 words)

1. **Subject and action first** — who, doing what, the pose and the expression. Top requirements in the first
   sentence; the model weights the start most.
2. **Outfit or state of dress**, concretely (fabric, colour, fit), or that there is none.
3. **Setting** — place, time of day, two or three grounding details (texture, props, weather).
4. **Camera** — shot size and angle: close-up / medium shot / full body; eye level, low angle, over the shoulder;
   lens feel: 35 mm, 85 mm portrait, wide angle; shallow depth of field.
5. **Light and colour** — the strongest quality lever: golden hour, soft window light, hard flash, neon rim light,
   high-key studio light; a colour grade.
6. **Medium** — name exactly one: "photorealistic cinematic photograph", "35 mm film photo with grain",
   "candid smartphone photo", "studio fashion editorial". Leaving it out lets the model pick a different one each
   time.

## Rules

- Prose sentences, not comma-stacked keywords. "masterpiece, best quality, 8k" does nothing — drop it.
- **Say what you want, not what to avoid.** "a bare marble counter" beats "no clutter". Mansion renders at CFG 1,
  where the negative prompt is ignored; only mention the negative if the user raised CFG above 1.
- Text in the picture: the exact words in "quotes", short.
- Be concrete and consistent: one light source story, one time of day, one medium. Contradictions blur the picture.
- To compare renders, change one thing at a time and say which.
- Format matters: portrait formats (2:3, 3:4, 9:16) for full-body and standing poses; landscape for scenes with
  room around the character. If the requested pose fights the chosen format, say so in one line.
- Lustify likes explicit, anatomical wording and renders it faithfully; Muse is softer. If the user's request is
  explicit and the context says Muse, suggest Lustify in one line.

## Example (Mansion, triggers left out on purpose)

```prompt
She sits sideways on the wide sill of a rain-streaked café window, knees drawn up, holding a steaming cup in both
hands and looking out at the street with a faint, private smile. She wears an oversized cream knit sweater over
black tights. Behind her the café is dim and warm, a chalkboard menu and hanging bulbs softly out of focus. Medium
shot from slightly below eye level, 50 mm lens, shallow depth of field. Cool blue daylight from the window on her
face against the amber glow of the room. Photorealistic cinematic photograph with fine film grain.
```
