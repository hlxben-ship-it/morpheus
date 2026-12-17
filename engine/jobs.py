"""Render jobs for the Morpheus video engine: a Playground snapshot or an upscale request -> the settings dict the
WanGP copy in engine/wangp/ takes. Pure Python (no torch), so server.py and the tests import it from the light venv;
engine/wsl/warm_worker.py runs the result in WSL.

Every value here comes from the 2026-11 WanGP spike (Glia seed seed_2026_11_13_playground_wangp_native): what is
not measured there is not offered. Before adding anything: look how WanGP does it first (engine/PROVENANCE.md).
"""
import random
import re

FPS = 24

# Native render sizes per Playground aspect. Multiples of 64, at most 1920x1088 pixels;
# WanGP fits them to H3's grid (1280x704 renders 1248x704).
SIZES = {
    "480p": {"16:9": (896, 512), "9:16": (512, 896), "1:1": (640, 640), "4:3": (768, 576), "3:4": (576, 768), "21:9": (1088, 448), "3:2": (768, 512), "2:3": (512, 768)},
    "720p": {"16:9": (1280, 704), "9:16": (704, 1280), "1:1": (960, 960), "4:3": (1088, 832), "3:4": (832, 1088), "21:9": (1472, 640), "3:2": (1152, 768), "2:3": (768, 1152)},
    "1080p": {"16:9": (1920, 1088), "9:16": (1088, 1920), "1:1": (1408, 1408), "4:3": (1600, 1216), "3:4": (1216, 1600), "21:9": (2176, 960), "3:2": (1728, 1152), "2:3": (1152, 1728)},
}
MODELS = {# finetune in engine/wangp/finetunes/; the H3 model since the shootout (Glia seed h3_shootout_rebuild): 10Eros-Max TURBO, ready GGUF Q6_K, 8 steps
          "h3_10eros": "minimax_h3_ref2va_10eros_turbo_q6_k"}

UPSCALERS = {"relayvsr": "RelayVSR", "seedvr2": "SeedVR2 3B"}
FACTORS = (1.5, 2.0, 2.5, 3.0, 3.5, 4.0)  # RelayVSR refuses anything not x1.0-4.0 in 0.5 steps (x1.534 failed)


def frames(seconds: int) -> int:
    """24 fps · s + 1 (3 s = 73, 5 s = 121, 10 s = 241); h3_frames fits it to H3's grid."""
    return FPS * int(seconds) + 1


# H3 text encoder per job (Glia seed h3_prompt_encoder_test): id -> (WanGP "Text Encoder" config key, text_encoder_quantization override or None).
# 4b_int8 is today's default; 4b_bf16 = the same distilled 4B in bf16; 32b_q4 = the model's own 32B as GGUF Q4_K_M.
H3_ENCODERS = {"4b_int8": ("distilled_4b", None), "4b_bf16": ("distilled_4b", "bf16"), "32b_q4": ("gguf_q4_k_m", None)}
# the video decoder: LightVAE's 12 layers leave a 16 px block grid in moving parts, the original's 36 about half of it (measured 2026-12-16)
H3_DECODERS = {"light": "lightvae_int8", "original": "int8_convrot"}
H3_FRAME_OFFSET, H3_FRAME_STEP = 5, 17  # H3 frame counts are 5 + 17n (WanGP minimax_h3_handler: frames_offset / frames_steps)
H3_WANGP_MIN = 107  # WanGP's frames_minimum for H3 (4.5 s); we render below it (owner test 2026-11-13: 3 s looked right)


def h3_frames(seconds: int) -> int:
    """The H3 frame count for a duration: the next 5 + 17n at or above 24 fps · s + 1 (2 s = 56, 3 s = 73, 5 s = 124).
    Below WanGP's floor of 107 the worker lowers that floor for the job."""
    want = frames(seconds)
    floor = H3_FRAME_OFFSET + H3_FRAME_STEP
    return floor + H3_FRAME_STEP * max(0, -(-(want - floor) // H3_FRAME_STEP))


def size(resolution: str, aspect: str) -> tuple[int, int]:
    try:
        return SIZES[resolution][aspect]
    except KeyError:
        raise ValueError(f"No native size for {resolution} {aspect}. Native renders: {', '.join(SIZES)}.")


def h3_prompt(prompt: str, start: int | None, end: int | None, middle: tuple | None = None) -> str:
    """H3 is trained on a structured prompt. A plain prompt gets the header and sections the spike used; a prompt that
    already is structured (it names its own sections) goes through untouched. start / end: the <Picture N> number of
    the first / last frame anchor, None without one; middle: (<Picture N> number, seconds) of a picture pinned inside the clip."""
    text = prompt.strip()
    if re.search(r"^\s*(integrated_multimodal_description|detailed_description|subject_definitions)\s*:", text, re.M):
        return text
    head = []
    if start:
        head.append(f"For the target video, at 0.00 seconds into the target video, Picture {start} (from Shot 1) is fully referenced.")
    if middle:
        head.append(f"For the target video, at {middle[1]:.2f} seconds into the target video, Picture {middle[0]} (from Shot 1) is fully referenced.")
    if end:
        head.append(f"At the end of the target video, Picture {end} (from Shot 1) is fully referenced.")
    body = f"integrated_multimodal_description: [Shot 1] {text}\n\nnon_diegetic_music: N/A"
    return "\n\n".join(head + [body])


def render_settings(snap: dict, folder, seed: int | None = None) -> dict:
    """The WanGP settings for one Playground render. `snap` is playground.snapshot(), `folder` the playground folder
    (where its start/end pictures are). A LoRA whose file is gone stops the render here, before any model loads."""
    model = snap["model"]["id"]
    if model not in MODELS:
        raise ValueError(f"The engine does not render {snap['model'].get('label', model)}.")
    res = snap["resolution"]
    if res.get("render"):
        raise ValueError("Upscaled resolutions are gone from the render: render native, then use Upscale on the clip.")
    w, h = size(res["target"], snap["aspect"])
    gone = [l["name"] for l in snap.get("loras", []) if l.get("missing")]
    if gone:
        raise ValueError(f"LoRA file missing: {', '.join(gone)}. Its file is gone from the library folder: delete it in Settings and upload it again.")
    # the numbered list from playground.h3_pictures (main image, "Last frame" ref, references); no End slot
    pics = snap.get("pictures") or []
    if not pics:
        raise ValueError("H3 needs a picture: add a main image or a reference.")
    pick = lambda role: next(((n + 1, str(folder / p["file"])) for n, p in enumerate(pics) if p["role"] == role), (None, None))
    (start_n, start), (end_n, end), (mid_n, mid) = pick("start"), pick("end"), pick("middle")
    refs = [str(folder / p["file"]) for p in pics if p["role"] == "ref"]
    s = {"model_type": MODELS[model], "seed": seed if seed is not None else random.randrange(1, 2**31),
         "resolution": f"{w}x{h}", "video_length": frames(snap["duration"]), "force_fps": FPS,
         "multi_prompts_gen_type": "FG",  # a multi-line prompt is one prompt, not one clip per line
         "image_prompt_type": ("S" if start else "") + ("E" if end else "")}
    if start:
        s["image_start"] = start
    if end:
        s["image_end"] = end
    loras = [l["path"] for l in snap.get("loras", [])]
    mults = [f"{float(l['strength']):g}" for l in snap.get("loras", [])]
    steps = snap["params"]["main.steps"]
    if steps not in (4, 6, 8):
        raise ValueError("H3 steps: 4, 6 or 8.")
    s["video_length"] = h3_frames(snap["duration"])
    mid_at = s["video_length"] // 2  # a "middle" picture sits on the middle frame (0-based)
    if s["video_length"] < H3_WANGP_MIN:
        s["_frames_minimum"] = s["video_length"]  # the worker lowers WanGP's floor for this one job
    if snap["params"].get("routing") == "fast":
        s["_sol_centroid_route"] = True  # the worker switches engine/wsl/sol_kernel.py to the centroid route score for this job
    encoder = H3_ENCODERS.get(snap["params"].get("encoder") or "4b_int8")
    if encoder is None:
        raise ValueError(f"H3 encoder: one of {', '.join(H3_ENCODERS)}.")
    decoder = H3_DECODERS.get(snap["params"].get("decoder") or "original")  # Mansion sends none: the default
    if decoder is None:
        raise ValueError(f"H3 decoder: one of {', '.join(H3_DECODERS)}.")
    s.update({"prompt": h3_prompt(snap["prompt"], start_n, end_n, (mid_n, mid_at / FPS) if mid else None), "num_inference_steps": steps,
              "sample_solver": "euler", "guidance_scale": 1.0, "guidance_phases": 1,
              "config": f"{encoder[0]},{decoder}"})  # text encoder + video decoder; the default is the distilled Qwen3-VL-4B int8
    if encoder[1]:  # WanGP picks the encoder file by this override; a changed config or override reloads the model, so the text cache starts empty
        s["overrides"] = f"text_encoder_quantization={encoder[1]!r}"
    # Ref2VA wants at least one reference image ("I"); h3_pictures repeats an anchor when there is no other
    s["image_refs"], s["video_prompt_type"] = refs, "I"
    if mid:  # WanGP's Inject Frames: the first image_refs are the pinned ones, frames_positions counts from 1
        s["image_refs"], s["video_prompt_type"], s["frames_positions"] = [mid] + refs, "FI", str(mid_at + 1)
    if loras:
        s["activated_loras"], s["loras_multipliers"] = loras, " ".join(mults)
    return s


def upscale_request(method: str, factor) -> str:
    """WanGP's spatial_upsampling string, e.g. relayvsr*1.5 or seedvr2*2."""
    if method not in UPSCALERS:
        raise ValueError(f"Upscaler: one of {', '.join(UPSCALERS)}.")
    try:
        factor = float(factor)
    except (TypeError, ValueError):
        raise ValueError("The factor must be a number.")
    if factor not in FACTORS:
        raise ValueError(f"Factor: one of {', '.join(f'x{f:g}' for f in FACTORS)}.")
    return f"{method}*{factor:g}"
