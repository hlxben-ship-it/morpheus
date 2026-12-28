"""Mansion checks (Glia seed mansion): import gate, store, snapshot / worker job, gallery, delete.

Runs against a throwaway store with fake LoRA headers; touches nothing in models/ and needs no GPU.
    .venv\\Scripts\\python tools\\check_mansion.py
"""
import json
import struct
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import lora_library  # noqa: E402
import mansion  # noqa: E402

fails = 0
PNG = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="


def check(name, ok):
    global fails
    print(("PASS " if ok else "FAIL ") + name)
    fails += not ok


def raises(fn, text):
    try:
        fn()
    except ValueError as e:
        return text in str(e)
    return False


def fake_lora(keys) -> str:
    """A safetensors file with only a header (zero-size tensors), dropped where /api/upload puts uploads."""
    header = json.dumps({k: {"dtype": "F16", "shape": [0], "data_offsets": [0, 0]} for k in keys}).encode()
    lora_library.UPLOADS.mkdir(exist_ok=True)
    uid = f"mansioncheck{len(keys)}{abs(hash(tuple(keys))) % 10**8}"
    (lora_library.UPLOADS / uid).write_bytes(struct.pack("<Q", len(header)) + header)
    return uid


KREA = ["diffusion_model.blocks.0.attn.wq.lora_A.weight", "diffusion_model.blocks.0.attn.wq.lora_B.weight"]
SDXL = ["lora_unet_input_blocks_1_0_emb_layers_1.lora_down.weight"]

with tempfile.TemporaryDirectory() as tmp:
    mansion.DIR = Path(tmp) / "mansion"
    lora_library.DIR = Path(tmp) / "lib"  # the characters are linked into the LoRA library: never the real one

    # import gate
    sd = fake_lora(SDXL)
    check("probe: SDXL file is not ok", mansion.probe({"upload_id": sd})["ok"] is False)
    check("add: SDXL file refused", raises(lambda: mansion.add({"upload_id": sd, "name": "X", "fictional": True}), "not a Krea 2 LoRA"))
    kr = fake_lora(KREA)
    check("probe: Krea 2 file is ok", mansion.probe({"upload_id": kr})["ok"] is True)
    check("add: without fictional box refused", raises(lambda: mansion.add({"upload_id": kr, "name": "Aria"}), "fictional"))
    check("add: without name refused", raises(lambda: mansion.add({"upload_id": kr, "name": " ", "fictional": True}), "name"))
    check("add: source that is no link refused", raises(lambda: mansion.add({"upload_id": kr, "name": "X", "fictional": True, "source": "civitai"}), "link"))
    c = mansion.add({"upload_id": kr, "name": "Aria Vale", "fictional": True, "source": "https://civitai.com/models/123",
                     "triggers": "ar1a, red coat, ar1a", "look": "22 years old, blue eyes, freckles", "hair": "long wavy blonde hair", "example": "on a balcony", "strength": 9, "model": "nope", "cover": PNG})["character"]
    check("add: stored with props", c["name"] == "Aria Vale" and c["source"] == "https://civitai.com/models/123" and c["example"] == "on a balcony")
    check("add: triggers split + deduped", c["triggers"] == ["ar1a", "red coat"])
    check("add: strength clamped, bad model → Muse default", c["strength"] == 1.5 and c["model"] == "muse_krea2")
    check("add: file + cover in the store", (mansion.folder(c["id"]) / "lora.safetensors").is_file() and c["cover"] == "cover.png")
    lib = [e for e in lora_library.entries() if e.get("link_key") == f"mansion-{c['id']}"]
    check("library: the character shows as Character, krea2, agent off, triggers as keywords",
          len(lib) == 1 and (lib[0]["category"], lib[0]["family"], lib[0]["agent"], lib[0]["keywords"]) == ("character", "krea2", False, "ar1a, red coat"))
    check("library: the character carries a 'when' that names her", "Aria Vale" in lib[0]["when"] and "specific person" in lib[0]["when"])
    check("look/hair: stored on the character and mirrored into the library entry",
          c["look"] == "22 years old, blue eyes, freckles" and c["hair"] == "long wavy blonde hair" and lib[0]["look"] == c["look"] and lib[0]["hair"] == c["hair"])
    lt = lora_library.look_text(lib[0])
    check("look/hair: the agent's line carries both, hair as a default", "22 years old" in lt and "long wavy blonde hair" in lt and "unless the wish names another" in lt)
    check("look/hair: an entry without them adds nothing", lora_library.look_text({"name": "x"}) == "")
    check("look/hair: an old character without them loads empty", mansion.clean_props({"name": "Old"})["look"] == "")
    check("library: the entry points at the Mansion file", lora_library.file_path(lib[0]) == mansion.folder(c["id"]) / "lora.safetensors")
    check("library: a Character cannot be added by hand", raises(lambda: lora_library.clean_props({"name": "X", "category": "character"}), "Mansion tab"))
    check("library: the Mansion entry may keep its category", lora_library.clean_props({"name": "X"}, lib[0])["category"] == "character")
    check("state: lists the character", [x["id"] for x in mansion.state()["characters"]] == [c["id"]])
    _o = mansion.entries(); _z = [{**_o[0], "id": "zed", "name": "Zed"}, {**_o[0], "id": "abe", "name": "abe"}, {**_o[0], "id": "busy", "name": "Busy"}]
    mansion.write_entries(_o + _z); (mansion.folder("busy") / "gallery").mkdir(parents=True)
    for _i in range(2): (mansion.folder("busy") / "gallery" / f"{_i}.png").write_bytes(b"x"); (mansion.folder("busy") / "gallery" / f"{_i}.json").write_text(json.dumps({"file": f"{_i}.png"}), encoding="utf-8")
    _names = [x["name"] for x in mansion.state()["characters"]]
    check("state: most pictures first, ties by name (case-blind)", _names == ["Busy", "abe", "Aria Vale", "Zed"])
    mansion.write_entries(_o)
    check("state: Muse first and default", mansion.state()["default_model"] == "muse_krea2" and [m["id"] for m in mansion.models()] == ["muse_krea2", "lustify_krea2"])
    check("models: no reference-picture params", all("ref_scale" not in m["params"] for m in mansion.models()))

    # snapshot + worker job
    check("snapshot: empty prompt refused", raises(lambda: mansion.snapshot({"id": c["id"], "prompt": " "}), "prompt"))
    check("snapshot: unknown model refused", raises(lambda: mansion.snapshot({"id": c["id"], "prompt": "x", "model": "sdxl"}), "Unknown model"))
    s = mansion.snapshot({"id": c["id"], "prompt": "smiling in the rain", "seed": "42", "params": {"steps": 99, "cfg": 2}})
    check("snapshot: triggers in front", s["full_prompt"] == "ar1a, red coat, smiling in the rain")
    check("snapshot: Muse default, steps clamped, cfg kept", s["model"]["id"] == "muse_krea2" and s["params"]["steps"] == 30 and s["params"]["cfg"] == 2)
    s2 = mansion.snapshot({"id": c["id"], "prompt": "Ar1a in red coat", "model": "lustify_krea2", "params": {"shift": 1, "second_pass": "maybe"}})
    check("snapshot: triggers already named → not repeated", s2["full_prompt"] == "Ar1a in red coat")
    check("triggers: trailing dot dropped", mansion.clean_triggers("NylaX, blunt bangs.") == ["NylaX", "blunt bangs"])
    check("full_prompt: dotted trigger already in the prompt → not repeated", mansion.full_prompt(["blunt bangs."], "x, blunt bangs,. y") == "x, blunt bangs,. y")
    check("snapshot: Lustify fixed shift + bad choice → defaults", s2["params"]["shift"] == 4 and s2["params"]["second_pass"] == "on")
    check("snapshot: second pass adds steps", s2["total_steps"] == 8 + 3)
    w = mansion.worker_job(s)
    p = w["params"]
    check("worker job: krea2 t2i, Muse checkpoint", w["family"] == "krea2" and p["checkpoint"] == "muse_v4_q4_0.gguf" and p["images"] == [])
    check("worker job: the character's LoRA at its strength", len(p["loras"]) == 1 and p["loras"][0]["path"].endswith("lora.safetensors") and p["loras"][0]["strength"] == 1.5)
    check("worker job: size + seed", (p["width"], p["height"], p["seed"]) == (1024, 1024, 42))

    # extra LoRA slots: the LoRA library's Krea 2 entries on top of the character's own (throwaway library)
    lora_library.DIR = Path(tmp) / "lib"
    for fam, name in (("krea2", "film.safetensors"), ("krea2", "glow.safetensors"), ("sdxl", "old.safetensors")):
        (lora_library.DIR / fam).mkdir(parents=True, exist_ok=True)
        (lora_library.DIR / fam / name).write_bytes(b"x")
    lora_library.write_entries([{"id": "film", "name": "Film", "family": "krea2", "file": "film.safetensors"},
                                {"id": "glow", "name": "Glow", "family": "krea2", "file": "glow.safetensors"},
                                {"id": "old", "name": "Old", "family": "sdxl", "file": "old.safetensors"},
                                {"id": "gone", "name": "Gone", "family": "krea2", "file": "gone.safetensors"},
                                {"id": "spare", "name": "Spare", "family": "krea2", "file": "film.safetensors"},
                                {"id": "size", "name": "Size slider", "family": "krea2", "file": "film.safetensors", "strength_min": -15, "strength_max": 15}])
    base = {"id": c["id"], "prompt": "x"}
    sx = mansion.snapshot({**base, "loras": [{"id": "film", "strength": 9}, {"id": "glow", "strength": "0.6"}]})
    check("extra: both slots kept, strength clamped to 2", sx["loras"] == [{"id": "film", "name": "Film", "strength": 2.0}, {"id": "glow", "name": "Glow", "strength": 0.6}])
    check("extra: slider LoRA keeps -9, clamped to its ±20", [l["strength"] for l in mansion.snapshot({**base, "loras": [{"id": "size", "strength": -9}]})["loras"]] == [-9.0]
          and mansion.snapshot({**base, "loras": [{"id": "size", "strength": 30}]})["loras"][0]["strength"] == 20.0)
    check("extra: a normal LoRA below 0 clamped to 0", mansion.snapshot({**base, "loras": [{"id": "film", "strength": -0.75}]})["loras"][0]["strength"] == 0.0)
    px = mansion.worker_job(sx)["params"]["loras"]
    check("extra: worker job = character LoRA first, then the two extras", len(px) == 3 and px[0]["path"].endswith("lora.safetensors")
          and px[1]["path"].endswith("film.safetensors") and px[2]["strength"] == 0.6)
    check("extra: empty slots skipped", mansion.snapshot({**base, "loras": [{"id": ""}, {"id": "glow"}]})["loras"] == [{"id": "glow", "name": "Glow", "strength": 1.0}])
    check("extra: none given = no extras", mansion.snapshot(base)["loras"] == [] and len(mansion.worker_job(mansion.snapshot(base))["params"]["loras"]) == 1)
    check("extra: slots beyond EXTRA ignored (four slots, the fifth is not even read)", len(mansion.snapshot({**base, "loras": [{"id": "film"}, {"id": "glow"}, {"id": "size"}, {"id": "spare"}, {"id": "old"}]})["loras"]) == mansion.EXTRA == 4)
    check("extra: other family refused", raises(lambda: mansion.snapshot({**base, "loras": [{"id": "old"}]}), "not a Krea 2"))
    check("extra: missing file refused", raises(lambda: mansion.snapshot({**base, "loras": [{"id": "gone"}]}), "missing"))
    check("extra: unknown id refused", raises(lambda: mansion.snapshot({**base, "loras": [{"id": "nope"}]}), "gone from the library"))
    check("extra: same LoRA twice refused", raises(lambda: mansion.snapshot({**base, "loras": [{"id": "film"}, {"id": "film"}]}), "two slots"))
    (lora_library.DIR / "krea2" / "glow.safetensors").unlink()
    check("extra: file gone between Render and the job refused", raises(lambda: mansion.worker_job(sx), "Glow is gone"))

    # Auto Mode and the extra LoRAs: the brain sees only usable library entries and its picks are validated
    _L = lora_library.entries()
    for _e in _L:
        if _e["id"] in ("film", "size", "old", "gone"):
            _e["agent"] = True; _e["category"] = "act" if _e["id"] == "film" else _e.get("category", "act"); _e["when"] = f"when {_e['id']}"
    lora_library.write_entries(_L)
    (lora_library.DIR / "krea2" / "glow.safetensors").write_bytes(b"x")  # glow came back for this check (agent off: must stay hidden)
    _ids = {e["id"] for e in mansion.auto_library()}
    check("auto library: agent-on, present, Krea 2, not a character", {"film", "size"} <= _ids and not (_ids & {"old", "gone", "glow"}) and not any(i.startswith("aria") for i in _ids))
    _, _m, _ = mansion.auto_brief({"id": c["id"]})
    check("auto: the brain gets the catalogue and the rule to pick LoRAs for acts", "Extra LoRA library" in _m and "id=film" in _m and "id=gone" not in _m)
    _c = mansion.auto_clean({"prompts": [{"prompt": "p1", "loras": [{"id": "film", "strength": 9}, {"id": "old", "strength": 1}, {"id": "nope", "strength": 1},
                                          {"id": "film", "strength": 1}, {"id": "size", "strength": -9}]}]}, 5)
    check("auto: picks validated: strength clamped, wrong family / unknown / duplicate dropped, slider kept",
          _c[0]["loras"] == [{"id": "film", "name": "Film", "strength": 2.0}, {"id": "size", "name": "Size slider", "strength": -9.0}])
    _four = mansion.auto_clean({"prompts": [{"prompt": "x", "loras": [{"id": i, "strength": 1} for i in ("film", "size", "spare", "glow")]}]}, 1)[0]["loras"]
    check("auto: the brain adds at most AUTO_MAX (3) although the page has 4 slots", len(_four) == mansion.AUTO_MAX == 3 and mansion.EXTRA == 4)
    _lid = lora_library.entries()
    check("auto: a character cannot be picked as an extra", mansion.auto_clean({"prompts": [{"prompt": "x", "loras": [{"id": mansion.lib_id(c["id"]), "strength": 1}]}]}, 1)[0]["loras"] == [])

    # gallery
    out = Path(tmp) / "out.png"
    out.write_bytes(b"\x89PNG fake")
    meta = mansion.add_result(s, out, seconds=37)
    g = mansion.gallery(c["id"])
    check("gallery: picture + sidecar", len(g) == 1 and g[0]["file"] == meta["file"] and g[0]["prompt"] == "smiling in the rain")
    check("file_path: gallery picture served", mansion.file_path(f"{c['id']}/gallery/{meta['file']}").is_file())
    check("file_path: escape refused", raises(lambda: mansion.file_path("../../server.py"), "No such"))
    check("file_path: LoRA itself not served", raises(lambda: mansion.file_path(f"{c['id']}/lora.safetensors"), "No such"))
    cv = mansion.update({"id": c["id"], "cover_from": meta["file"]})["character"]
    cdir = mansion.folder(c["id"])
    check("update: cover picked from the gallery", cv["cover"] == "cover.png" and (cdir / "cover.png").read_bytes() == b"\x89PNG fake")
    check("update: cover_from outside the gallery refused", raises(lambda: mansion.update({"id": c["id"], "cover_from": "../lora.safetensors"}), "gone from the gallery"))
    check("update: cover_from missing picture refused", raises(lambda: mansion.update({"id": c["id"], "cover_from": "nope.png"}), "gone from the gallery"))
    mansion.remove_picture({"id": c["id"], "file": meta["file"]})
    check("remove_picture: gone with its sidecar", mansion.gallery(c["id"]) == [] and not list((mansion.folder(c["id"]) / "gallery").iterdir()))

    # Add to Mansion (seed mansion_add): a Dreamforge picture made with her LoRA is copied into her gallery
    import morpheus  # noqa: E402
    out = Path(tmp) / "output"; out.mkdir(); morpheus.OUTPUT = out
    lid = mansion.lib_id(c["id"])
    check("adopt: the character has a library id", bool(lid) and mansion.state()["characters"][0]["lora_id"] == lid)
    (out / "a_raw.png").write_bytes(b"\x89PNG fake")
    (out / "a.json").write_text(json.dumps({"image": "a_raw.png", "prompt": "ar1a on a balcony", "model": "muse-krea2", "width": 832, "height": 1216,
                                           "seed": 7, "loras": [{"id": "film", "name": "Film", "strength": 0.7}, {"id": lid, "name": "Aria Vale", "strength": 0.9}, {"id": "old", "name": "Old", "strength": 1}, {"id": "gone", "name": "Gone", "strength": 1}]}), encoding="utf-8")
    (out / "b_raw.png").write_bytes(b"\x89PNG fake")
    (out / "b.json").write_text(json.dumps({"image": "b_raw.png", "prompt": "x", "model": "muse-krea2", "width": 8, "height": 8, "seed": 1, "loras": []}), encoding="utf-8")
    r = mansion.adopt({"character": c["id"], "image": "a_raw.png"})
    g = mansion.gallery(c["id"])
    check("adopt: copied into the gallery with a Mansion-shaped sidecar", r["added"] and len(g) == 1 and g[0]["source"] == "dreamforge"
          and g[0]["model"]["id"] == "muse_krea2" and g[0]["size"] == "832x1216" and g[0]["strength"] == 0.9 and (out / "a_raw.png").is_file())
    check("adopt: the picture's other LoRAs come along as extra slots; her own, other-family and missing ones do not",
          g[0]["loras"] == [{"id": "film", "name": "Film", "strength": 0.7}])
    check("adopt: twice makes no duplicate", mansion.adopt({"character": c["id"], "image": "a_raw.png"})["added"] is False and len(mansion.gallery(c["id"])) == 1)
    check("state: lists what is adopted", mansion.state()["characters"][0]["adopted"] == ["a_raw.png"])
    check("adopt: picture without her LoRA refused", raises(lambda: mansion.adopt({"character": c["id"], "image": "b_raw.png"}), "not made with"))
    check("adopt: path escape refused", raises(lambda: mansion.adopt({"character": c["id"], "image": "../server.py"}), "gone"))
    check("adopt: unknown character refused", raises(lambda: mansion.adopt({"character": "nope", "image": "a_raw.png"}), "gone"))
    mansion.remove_picture({"id": c["id"], "file": g[0]["file"]})
    check("adopt: removing the Mansion copy keeps the Dreamforge picture and re-offers Add",
          (out / "a_raw.png").is_file() and mansion.state()["characters"][0]["adopted"] == [])

    # Auto Mode: the brief the brain gets, and what is accepted back
    sysm, msg, n = mansion.auto_brief({"id": c["id"], "n": 99, "keywords": ["trippy", " ", "clothed"], "steer": "different outfits",
                                       "history": [{"prompt": "a on a balcony", "hot": True}, {"prompt": "b in the rain", "hot": False}, {"prompt": " "}]})
    check("auto: n capped at 10, keywords + steering + both verdict lists + her look reach the brain",
          n == 10 and "trippy, clothed" in msg and "different outfits" in msg and "HOT" in msg and "a on a balcony" in msg and "NOT hot" in msg and "b in the rain" in msg
          and "22 years old" in msg and "long wavy blonde hair" in msg and "Write exactly 10" in msg and "ar1a" not in msg.split("Example prompt")[0])
    _, msg2, n2 = mansion.auto_brief({"id": c["id"], "n": "x"})
    check("auto: defaults to 5, no keywords/history sections", n2 == 5 and "none, surprise me" in msg2 and "HOT" not in msg2 and "Steering" not in msg2)
    _shape = {s: mansion.auto_brief({"id": c["id"], "n": 5, "size": s})[1] for s in ("1024x1536", "1344x768", "1024x1024")}
    check("auto: the brain is told the picked format", "1024x1536, portrait" in _shape["1024x1536"] and "1344x768, landscape" in _shape["1344x768"] and "1024x1024, square" in _shape["1024x1024"])
    check("auto: a missing, unknown or foreign size leaves the brief as it was", "Picture format" not in msg2
          and all(mansion.auto_brief({"id": c["id"], "n": 5, "size": s})[1] == msg2 for s in (None, "", "9x9", "832x1216", ["x"])))
    _, msg3, _ = mansion.auto_brief({"id": c["id"], "moods": ["rough", "spicy", "nope"], "keywords": ["rain"]})
    check("auto: moods are expanded to their meaning, unknown ids dropped, own keywords stay separate",
          "power play" in msg3 and "turbo modifier" in msg3 and "innocent" not in msg3.split("Example prompt")[1] and "Own keywords for this session: rain." in msg3)
    check("state: carries the mood list for the pills", [m["id"] for m in mansion.state()["moods"]] == ["trippy", "innocent", "clothed", "hardcore", "couple", "cum", "spicy", "detail", "fantasy", "dirty", "solo", "fetish", "rough", "public", "shapes", "niche"])
    check("auto: the brain is told to vary expressions and everything else, also against earlier prompts",
          "facial expression" in sysm and "OWN facial expression" in sysm and "earlier prompt" in sysm)
    _, msg4, _ = mansion.auto_brief({"id": c["id"], "moods": ["hardcore", "group"]})
    check("auto: hardcore = solo or partner porn, the retired crew mood is dropped", "solo" in msg4 and "orgies" not in msg4 and mansion.MAX_PEOPLE in sysm)
    _, msg5, _ = mansion.auto_brief({"id": c["id"], "moods": ["couple"]})
    check("auto: couple = she + one partner, a man by default, or another woman", "a man by default" in msg5 and "another woman" in msg5)
    # Auto Mode over all residents (seed mansion_auto_all): one prompt per resident, matched by number
    _two = [{**c, "id": "r1", "name": "Resi One", "look": "red braids"}, {**c, "id": "r2", "name": "Resi Two", "look": "green eyes", "example": "y" * 900}]
    _real = mansion.entries
    mansion.entries = lambda: [*_real(), *_two]
    try:
        check("auto all: deleted, unknown and repeated residents are left out", mansion.auto_ids(["r1", "gone", "r2", "r1"]) == ["r1", "r2"])
        check("auto all: nobody left is refused", raises(lambda: mansion.auto_ids(["gone"]), "None of these") and raises(lambda: mansion.auto_ids("r1"), "None of these"))
        sysA, msgA, nA = mansion.auto_brief({"ids": ["r2", "r1"], "n": 10, "size": "1024x1536", "history": [{"prompt": "on a pier", "hot": True}]})
        check("auto all: every resident is numbered with her own look, n = residents, format and verdicts included",
              nA == 2 and "Character 1: Resi Two. Her look: green eyes" in msgA and "Character 2: Resi One. Her look: red braids" in msgA
              and "Write exactly 2" in msgA and "1024x1536, portrait" in msgA and "on a pier" in msgA and "y" * 501 not in msgA)
        check("auto all: the rules say one character per prompt and ask for the number", "ONE fictional" not in sysA and "a different one in every prompt" in sysA and "{character, prompt" in sysA)
        check("auto all: the single brief is unchanged", mansion.auto_brief({"id": c["id"], "n": "x", "ids": None})[:2] == (sysm, msg2))
        _p = lambda no, t="t": {"character": no, "prompt": t, "loras": []}
        check("auto all: prompts go to the resident with that number, in any order",
              [(x["cid"], x["prompt"]) for x in mansion.auto_clean({"prompts": [_p(2, "b"), _p(1, "a")]}, 2, ["r2", "r1"])] == [("r1", "b"), ("r2", "a")])
        check("auto all: unknown, missing, odd and repeated numbers are dropped",
              [x["prompt"] for x in mansion.auto_clean({"prompts": [_p(0), _p(3), _p("1"), _p(True), {"prompt": "t"}, "t", _p(1, "ok"), _p(1, "again")]}, 9, ["r2", "r1"])] == ["ok"])
        check("auto all: no prompt with a resident is an error", raises(lambda: mansion.auto_clean({"prompts": [_p(7)]}, 2, ["r2", "r1"]), "no prompts"))
        check("auto all: the single answer carries no resident", "cid" not in mansion.auto_clean({"prompts": [_p(1)]}, 1)[0])
    finally:
        mansion.entries = _real
    g = [{"file": f"p{i}.png", "kind": "picture", "size": "1024x1536"} for i in range(20)] + [{"file": "w.png", "kind": "picture", "size": "1344x768"},
         {"file": "s.png", "kind": "picture", "size": "1024x1024"}, {"file": "x.png", "kind": "picture"}, {"file": "c.mp4", "kind": "clip", "size": None}]
    d = mansion.deck(g)
    check("deck: at most 12, portrait pictures only (no wide, square or unknown size)", len(d) == 12 and not {"w.png", "s.png", "x.png"} & set(d))
    check("deck: clips are in", "c.mp4" in mansion.deck(g[-2:]) and mansion.deck(g[20:23]) == [])
    check("auto: unknown character refused", raises(lambda: mansion.auto_brief({"id": "nope"}), "gone"))
    check("auto: answer trimmed to n, blanks dropped, plain strings still accepted", [x["prompt"] for x in mansion.auto_clean({"prompts": ["a", " ", {"prompt": "b", "loras": []}, "c"]}, 2)] == ["a", "b"])
    check("auto: an empty answer is an error", raises(lambda: mansion.auto_clean({"prompts": []}, 3), "no prompts") and raises(lambda: mansion.auto_clean("x", 3), "no prompts"))

    # Hall of Fame (seed hall_of_fame): the crown sits in the sidecar
    (Path(tmp) / "h.png").write_bytes(b"\x89PNG fake")
    hp = mansion.add_result({**s, "size": "832x1216"}, Path(tmp) / "h.png")["file"]
    hg = mansion.folder(c["id"]) / "gallery"
    (hg / "9_clip.mp4").write_bytes(b"x")
    (hg / "9_clip.json").write_text(json.dumps({"file": "9_clip.mp4", "source": hp, "resolution": {"label": "720p"}, "prompt": "ü"}), encoding="utf-8")
    check("hall: empty without crowns", mansion.state()["hall"] == [] and mansion.state()["hall_deck"] == [])
    t1 = mansion.crown({"id": c["id"], "file": hp, "on": True})["crowned"]
    check("hall: only the crowned file", bool(t1) and [m["file"] for m in mansion.state()["hall"]] == [hp])
    check("hall: crowning twice keeps the first time", mansion.crown({"id": c["id"], "file": hp, "on": True})["crowned"] == t1)
    time.sleep(.01); mansion.crown({"id": c["id"], "file": "9_clip.mp4", "on": True})
    st = mansion.state()
    check("hall: newest crown first, resident named, clip can be reprompted", [(m["file"], m["name"], m["reprompt"]) for m in st["hall"]] == [("9_clip.mp4", c["name"], True), (hp, c["name"], False)])
    check("hall: the deck names the resident", sorted(st["hall_deck"]) == sorted([f"{c['id']}/{hp}", f"{c['id']}/9_clip.mp4"]))
    check("hall: the rest of the sidecar survives", json.loads((hg / "9_clip.json").read_text(encoding="utf-8"))["prompt"] == "ü")
    check("hall: an upscaled clip does not inherit the crown", "crowned" not in mansion.upscale_source({"id": c["id"], "file": "9_clip.mp4", "to": "2K"})[1])
    check("hall: missing file, sidecar and path escape refused", all(raises(lambda f=f: mansion.crown({"id": c["id"], "file": f, "on": True}), "gone") for f in ("nope.png", "9_clip.json", "../lora.safetensors")))
    mansion.crown({"id": c["id"], "file": "9_clip.mp4", "on": False})
    check("hall: crown taken away", [m["file"] for m in mansion.state()["hall"]] == [hp])
    mansion.remove_picture({"id": c["id"], "file": hp}); mansion.remove_picture({"id": c["id"], "file": "9_clip.mp4"})
    check("hall: deleting the file empties it", mansion.state()["hall"] == [])

    # edit + delete
    u = mansion.update({"id": c["id"], "name": "Aria", "triggers": ["ar1a"], "model": "lustify_krea2"})["character"]
    check("update: the library follows the new name and keeps the agent switch",
          [e["name"] for e in lora_library.entries() if e.get("link_key") == f"mansion-{c['id']}"] == ["Aria"])
    check("update: props changed, source kept", u["name"] == "Aria" and u["triggers"] == ["ar1a"] and u["model"] == "lustify_krea2" and u["source"] == "https://civitai.com/models/123")
    mansion.delete({"id": c["id"]})
    check("delete: entry + folder gone", mansion.entries() == [] and not mansion.folder(c["id"]).exists())
    check("delete: the library entry goes with it", not [e for e in lora_library.entries() if e.get("link_key") == f"mansion-{c['id']}"])
    check("delete: twice refused", raises(lambda: mansion.delete({"id": c["id"]}), "gone"))

    for f in lora_library.UPLOADS.glob("mansioncheck*"):
        f.unlink()

print(f"\n{'all passed' if not fails else f'{fails} failed'}")
sys.exit(1 if fails else 0)
