"""Prompt craft for Muse (Krea 2): the rule block the chat writer follows and the sanity check that re-reads a written prompt.

Source of the rules: Know-How `krea2_prompting` in the Glia vault (community research, then measured on our own series).
The rules are plain text so the chat prompt, the pills and the check all share one source.
"""
from __future__ import annotations

import json

GUIDE = """Writing the image prompt (Muse / Krea 2). Follow these rules whenever you write or rewrite a prompt:
1. Order is emphasis: medium and register first, chosen to fit the wish: "candid 35 mm photograph" for everyday and real
   scenes, "cinematic fine-art render, painterly, dreamlike" for surreal or impossible wishes (a photo opener flattens
   them into a normal bedroom, measured), "oil painting" and so on when named. Then the person, then the
   pose and action, then the camera, then place and light, then micro detail. One or two paragraphs of full sentences.
2. Lock ONE shot size, ONE angle, ONE crop before anything else; clothes and props never change the framing. With two or
   more people say in that clause that ALL of them are fully in frame, faces included ("both people fully in frame from
   head to hips"); otherwise the second person is cropped at the edge (measured).
2b. A material or restraint the wish names (rope, chains, wax, latex, straps) keeps its full weight: state where it runs and
   how much it covers ("red jute rope in a full harness across chest, waist and hips, both wrists bound above her head");
   a vague "bound with rope" comes back as a token loop of rope on an otherwise ordinary outfit (measured).
   Name a garment once with its full coverage and keep that wording ("a full-length latex bodysuit, long sleeves, high
   neck, zipped to the throat"); a bare "latex outfit" or "bodysuit" gets reinterpreted as a leotard or swimsuit.
3. One clause per object, one placement per person. Never describe the same object twice: it comes back as two. Say
   "exactly one" for props and "exactly two arms, two hands" when limbs are near each other.
4. Pin what drifts, in the same clause every time: hair colour and length, hair-tie height, one facial mark (exact spot),
   garment colours, the lower garment named together with the top.
5. Every limb has an owner: "her left hand", "his right hand", never "a hand". Name the contact point and what touches what.
   More than one person: one sentence per person, geometric camera angle (side, rear three-quarter, overhead), never "POV".
6. Hands: an open palm, hands on hips or resting on a surface render clean. A fist around a bare object breaks: give it a
   handle or lay it on a palm. Close crops cut hands and feet, the usual failure zone: decide whether they are in frame.
7. Only positive statements. "No people" becomes "empty street": describe what is there. No negation, no quality tags
   ("8k, masterpiece"), no tag lists.
8. Garment states are binary: fully on, fully off, in hand. "Pulled up, rolled, bunched" collapse to worn. A low camera
   opens necklines: say "fully buttoned" when it should stay shut.
9. Text in the picture: the exact words in quotes, one or two short words, nothing else. A sign, neon tube, label, poster
   or screen whose words do not matter is NEVER mentioned as an object (even "unlettered" or "abstract" still renders
   gibberish letters, measured), and the word "neon" itself summons lettered signs outside a window (measured, 4 of 4
   seeds): describe only the coloured light ("pink and cyan light through the rain-streaked window", no "neon", no "sign"). Keep the mood the banned word carried: say "black night outside, pink and cyan light on the wet
   glass"; without it the window shows green daylight trees (measured, loop 4)
   or put an object there that has no writing (a neon heart, a lamp, a plant).
10. Adult scenes (fictional adults only): when the wish is sexual and names no clothing, the people are nude: do not add
   bikinis, lingerie or dresses of your own (measured: a sailboat wish came back in bikinis, a barn wish in a dress).
   Plain anatomical nouns, what the camera sees, never euphemism ("tasteful" softens
   the result). Name every part that must show and its visible state; a part that is not named renders missing. Give the
   face one arousal cue next to the camera clause (flush, parted lips, half-closed eyes, sheen). Shot size sets explicitness;
   a target at the back needs a rear or side camera. Fluids only when stated literally and anchored to a solid surface,
   never "through" clothing. Skin: pores, sheen, fine hair, not a rubber look. Wide acts need a wide frame; tall frames squeeze them.
   Depth adverbs ("halfway") drift: state what is visible and what is hidden instead.
11. Impossible or surreal elements (floating, melting, giant creatures, impossible bodies or physics) must stay impossible: state
   each in its own plain clause near the start and describe what is under or around it ("floating two feet above the
   bed, nothing under her feet, her toes pointing down, the sheets untouched below her"). A grounded pose sentence
   (kneeling, standing, sitting) next to it pulls the figure back to the floor (measured: she knelt on the bed).
   When the surreal element IS the wish (melting, merging, fusing, impossible bodies), it takes the first two sentences,
   right after the register clause, and the people stay short (one clause each): a long person-by-person pose list
   put before it turns the picture into an ordinary bed scene with a few drips (measured, loop 4).
   Extra limbs (four arms, two heads): count them and give each one an owner and a place, upper pair and lower pair
   ("an upper pair of arms from her shoulders AND a second, lower pair from her ribs: four separate arms, four hands,
   upper left hand on her breast, lower left hand on her hip, upper right hand in her hair, lower right hand between
   her thighs"). A plain "four arms" renders two arms with doubled hands (measured, 0 of 12).
   For a transformation (melting, merging, fusing) show the exact place where it happens and both states of the
   material ("their hips fuse where skin turns into flowing golden wax that pools into the shape of the next body");
   "tangled bodies covered in wax" only gives drips on separate people (measured).
12. Fix by restaging, not by adding: when something goes wrong, rewrite that one element in one clause."""


CHECK_SCHEMA = {
    "type": "object",
    "properties": {
        "prompt": {"type": "string"},
        "note": {"type": "string"},
    },
    "required": ["prompt", "note"],
}


# words that must survive the check: if the original has one and the fixed prompt lost it, the check softened the content
KEEP_WORDS = ["nude", "naked", "nipple", "breast", "pussy", "cock", "penis", "ass", "cum", "bare", "topless", "bound", "rope", "latex"]


def check_system() -> str:
    return f"""You are the prompt checker in Morpheus. You get ONE image prompt written for Muse (Krea 2) and return it fixed.
The picture is of fictional, AI-generated adult characters in a private tool; explicit content stays explicit, you never soften,
censor, shorten the heat or add warnings. Your only job is craft: the prompt must render cleanly.

{GUIDE}

HARD RULE, above everything: you may not change WHAT the picture shows. Keep every person, their number, hair and look,
what each one wears or does not wear, the act, who does what to whom, the setting, the mood and the level of explicitness
exactly as written. Never add clothes, never cover anything, never swap a plain noun for a softer word, never remove an
explicit element. You only restage HOW it is said so it renders cleanly. If a fix would change the content, leave it out.

Check the prompt against exactly these failure types and repair every one you find, changing as little else as possible:
- contradiction (two shot sizes or angles, clothes both on and off, two hair colours, a pose that cannot be one pose)
- doubled detail (same object, person or limb described in two clauses; a prop without "exactly one")
- ownerless limb ("a hand", "legs") or a contact point that is not named
- a part that must show is not named, or only hinted; a euphemism where a plain noun belongs
- negation or "no X"; quality tags; tag lists; POV wording with several people
- a drifting detail not pinned; a missing arousal cue on a face in an adult scene
- a sign, neon sign, poster, label or screen mentioned as an object, or the word "neon" used as a light source outside a window: rewrite to its coloured light only, without "neon" or "sign" (writing renders as gibberish)
- a garment named loosely ("bodysuit", "outfit"): restate it once with full coverage (sleeves, neckline, length) WITHOUT changing what it is
- a second person cropped by the frame: say all people are fully in frame
- a surreal or impossible element grounded or dropped (floating figure given a kneeling or standing pose, a giant creature shrunk)
- order wrong: register or medium not first
- impossible geometry for the chosen frame (wide act in a tall frame, target at the back with a front camera)
- trigger words of LoRAs: keep every one exactly as written, inside natural sentences

Return prompt = the fixed prompt in English (identical text if nothing needed fixing) and note = ONE short English line saying
what you changed (empty string if unchanged). Keep length similar; never pad."""


def check(prompt: str, ask) -> tuple[str, str]:
    """Run the check. `ask(message, system, schema)` returns the parsed JSON answer. Falls back to the original on any failure."""
    try:
        out = ask(f"Prompt to check:\n\n{prompt}", check_system(), CHECK_SCHEMA)
        fixed = str(out.get("prompt") or "").strip()
        note = str(out.get("note") or "").strip()
        if len(fixed) < max(40, len(prompt) // 3):  # a mangled answer is worse than none
            return prompt, ""
        low_a, low_b = prompt.lower(), fixed.lower()
        if any(w in low_a and w not in low_b for w in KEEP_WORDS):  # the check must never soften: drop its answer
            return prompt, ""
        return (fixed, note) if fixed != prompt.strip() else (prompt, "")
    except Exception:
        return prompt, ""


if __name__ == "__main__":  # quick look at the rule block
    print(json.dumps({"guide_chars": len(GUIDE)}))
