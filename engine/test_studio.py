"""Studio (seed combined_playground): video half at the top level, image half under "image". Run: python -m unittest engine.test_studio"""
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import image_models as im
import image_playground as ip
import morpheus
import playground
import playground_models as pm
import studio

PNG = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="


class Studio(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.p = [mock.patch.object(playground, "ROOT", self.tmp), mock.patch.object(ip, "ROOT", self.tmp),
                  mock.patch.object(morpheus, "OUTPUT", self.tmp.parent)]
        for x in self.p:
            x.start()
        self.id = studio.new({})["id"]

    def tearDown(self):
        for x in self.p:
            x.stop()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def raw(self):
        return json.loads((self.tmp / self.id / "playground.json").read_text(encoding="utf-8"))

    def add_picture(self, name="20260101_000000_1"):
        d = self.tmp / self.id / "images"
        d.mkdir(parents=True, exist_ok=True)
        import base64
        (d / f"{name}.png").write_bytes(base64.b64decode(PNG.split(",")[1]))
        (d / f"{name}.json").write_text(json.dumps({"created": "2026-01-01T00:00:00", "model": {"label": "x"}}), encoding="utf-8")
        return f"{self.tmp.name}/{self.id}/images/{name}.png"

    def test_new_has_both_halves(self):
        st = self.raw()
        self.assertEqual((st["kind"], st["side"]), ("studio", "video"))
        self.assertIn("model", st["image"])
        self.assertEqual(ip.load(self.id)["kind"], "image")  # the image half reads like an image playground
        self.assertEqual(playground.load(self.id)["kind"], "studio")

    def make_video(self, name, *args):
        import subprocess
        f = self.tmp / name
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=s=322x180:r=24:d=1", "-f", "lavfi", "-i", "sine=d=1",
                        "-shortest", *args, str(f)], check=True)
        return f

    def test_import_video_lands_on_the_shelf_and_opens(self):
        for name, args in (("a.mp4", ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac"]), ("b.mkv", ["-c:v", "ffv1", "-c:a", "flac"])):
            meta = playground.import_clip(self.id, self.make_video(name, *args), f"C:\\\\fake\\\\{name}")
            mp4 = self.tmp / self.id / meta["video"]
            got = playground.probe(mp4)
            self.assertEqual((got["video"]["codec_name"], got["video"]["pix_fmt"], got["audio"]["codec_name"]), ("h264", "yuv420p", "aac"))
            self.assertEqual((got["video"]["width"], got["video"]["height"]), (322, 180))
            self.assertEqual(meta["imported"]["name"], name)
            playground.save({"id": self.id, "prompt": "keep me"})
            self.assertEqual(studio.open_tile({"id": self.id, "tile": meta["video"]})["open"], meta["video"])  # no settings, still opens
            self.assertEqual(self.raw()["prompt"], "keep me")
        shelf = playground.clips(self.id)
        self.assertEqual(len(shelf), 2)
        self.assertEqual({c["label"].split(" · ")[0] for c in shelf}, {"a.mp4", "b.mkv"})
        self.assertFalse(any(c["settings"] for c in shelf))

    def test_import_refuses_what_is_no_video(self):
        bad = self.tmp / "x.mp4"
        bad.write_text("hello")
        with self.assertRaisesRegex(ValueError, "no video"):
            playground.import_clip(self.id, bad, "x.mp4")
        self.assertEqual(playground.clips(self.id), [])

    def test_halves_do_not_overwrite_each_other(self):
        ip.save({"id": self.id, "prompt": "a picture"})
        playground.save({"id": self.id, "prompt": "a clip"})
        ip.save({"id": self.id, "count": 1})
        st = self.raw()
        self.assertEqual(st["prompt"], "a clip")
        self.assertEqual(st["image"]["prompt"], "a picture")
        self.assertEqual(st["kind"], "studio")

    def test_side_switch_takes_model(self):
        img = im.models()[-1]["id"]
        studio.side({"id": self.id, "side": "image", "model": img})
        self.assertEqual((self.raw()["side"], self.raw()["image"]["model"]), ("image", img))
        vid = pm.models()[-1]["id"]
        studio.side({"id": self.id, "side": "video", "model": vid})
        self.assertEqual((self.raw()["side"], self.raw()["model"]), ("video", vid))

    def test_side_refuses_bad_input(self):
        with self.assertRaises(ValueError):
            studio.side({"id": self.id, "side": "audio"})
        with self.assertRaises(ValueError):
            studio.side({"id": self.id, "side": "image", "model": pm.models()[0]["id"]})  # a video model on the image side
        with self.assertRaises(ValueError):
            studio.side({"id": ip.new({})["id"], "side": "video"})  # not a Studio

    def test_picture_to_start_frame(self):
        pic = self.add_picture()
        st = studio.picture_frame({"id": self.id, "image": pic, "kind": "start"})
        self.assertTrue(st["start"] and (self.tmp / self.id / st["start"]).is_file())
        with self.assertRaises(ValueError):
            studio.picture_frame({"id": self.id, "image": "elsewhere/x.png", "kind": "start"})

    def test_star_picture_keeps_studio(self):
        pic = self.add_picture()
        ip.star_image({"id": self.id, "image": pic, "starred": True})
        st = self.raw()
        self.assertEqual((st["kind"], st["cover"]), ("studio", "images/20260101_000000_1.png"))
        ip.star_image({"id": self.id, "image": pic, "starred": False})
        self.assertNotIn("cover", self.raw())

    def test_gallery_counts_clips_and_pictures(self):
        self.add_picture()
        row = next(r for r in playground.list_all() if r["id"] == self.id)
        self.assertEqual((row["kind"], row["clips"]), ("studio", 1))
        self.assertTrue(row["thumb"].endswith(".png"))

    # ---- stage 2: stateful tiles ----
    def add_clip(self, prompt="a clip", **extra):
        """A rendered clip as add_clip writes it, from the current video state (no real mp4 needed for the settings)."""
        snap = playground.snapshot(self.id)
        snap.update(prompt=prompt, studio_prompt=prompt, **extra)
        src = self.tmp / "x.mp4"
        src.write_bytes(b"\0")
        return playground.add_clip(self.id, src, snap, seed=7)["video"]

    def test_new_studio_opens_one_empty_draft(self):
        i = studio.info({"id": self.id})
        self.assertEqual((i["open"], i["readonly"]), ("draft:1", False))
        self.assertEqual(i["drafts"], [{"ref": "draft:1", "label": "Draft", "from": None}])

    def test_rendered_tile_opens_read_only_with_its_settings(self):
        playground.save({"id": self.id, "prompt": "my draft"})
        clip = self.add_clip("rendered prompt")
        i = studio.open_tile({"id": self.id, "tile": clip})
        self.assertEqual((i["open"], i["readonly"], self.raw()["prompt"]), (clip, True, "rendered prompt"))
        studio.open_tile({"id": self.id, "tile": "draft:1"})
        self.assertEqual(self.raw()["prompt"], "my draft")  # the draft kept its edits across the switch

    def test_use_on_new_makes_a_draft_from_the_tile(self):
        playground.save({"id": self.id, "prompt": "first draft"})
        clip = self.add_clip("rendered prompt")
        studio.open_tile({"id": self.id, "tile": clip})
        i = studio.new_draft({"id": self.id, "tile": clip})
        self.assertEqual((i["open"], i["readonly"]), ("draft:2", False))
        self.assertEqual(i["drafts"][0], {"ref": "draft:2", "label": "Draft · from " + clip.split("/")[-1], "from": clip})
        self.assertEqual(self.raw()["prompt"], "rendered prompt")
        playground.save({"id": self.id, "prompt": "second draft"})
        studio.new_draft({"id": self.id})  # "+ New": a third, empty one
        self.assertEqual(self.raw()["prompt"], "")
        studio.open_tile({"id": self.id, "tile": "draft:2"})
        self.assertEqual(self.raw()["prompt"], "second draft")
        studio.open_tile({"id": self.id, "tile": "draft:1"})
        self.assertEqual(self.raw()["prompt"], "first draft")
        self.assertEqual([d["ref"] for d in studio.info({"id": self.id})["drafts"]], ["draft:3", "draft:2", "draft:1"])

    def test_use_on_new_refuses_drafts_and_missing_tiles(self):
        for bad in ("draft:1", "clips/gone.mp4", "../x.mp4"):
            with self.assertRaises(ValueError):
                studio.new_draft({"id": self.id, "tile": bad})
        self.assertEqual(len(studio.info({"id": self.id})["drafts"]), 1)

    def test_delete_draft(self):
        studio.new_draft({"id": self.id})
        playground.save({"id": self.id, "prompt": "two"})
        studio.open_tile({"id": self.id, "tile": "draft:1"})
        i = studio.delete_draft({"id": self.id, "tile": "draft:2"})  # not the open one: only it goes
        self.assertEqual((i["open"], [d["ref"] for d in i["drafts"]]), ("draft:1", ["draft:1"]))
        i = studio.delete_draft({"id": self.id, "tile": "draft:1"})  # the last one, open: a fresh empty draft takes over
        self.assertEqual((i["open"], [d["ref"] for d in i["drafts"]], self.raw()["prompt"]), ("draft:3", ["draft:3"], ""))

    def test_delete_refuses_rendered_tiles_and_unknown_drafts(self):
        clip = self.add_clip("A")
        for bad in (clip, "draft:9"):
            with self.assertRaises(ValueError):
                studio.delete_draft({"id": self.id, "tile": bad})
        self.assertTrue((self.tmp / self.id / clip).is_file())

    def test_migrates_old_edited_copies_into_drafts(self):
        a, b = self.add_clip("A"), self.add_clip("B")
        st = self.raw()
        for k in ("drafts", "next_draft"):
            st.pop(k)
        st.update(open=a, dirty=True, prompt="A tweaked", names={"new": "loose one"},
                  tiles={"new": {**studio.settings_of(st), "prompt": "loose"}, b: {**studio.settings_of(st), "prompt": "B tweaked"}})
        (self.tmp / self.id / "playground.json").write_text(json.dumps(st), encoding="utf-8")
        i = studio.info({"id": self.id})
        got = {d["from"]: d for d in i["drafts"]}
        self.assertEqual(set(got), {None, a, b})
        self.assertEqual(got[None]["label"], "loose one")
        self.assertEqual(i["open"], got[a]["ref"])  # the open edited render became an open draft
        self.assertEqual(self.raw()["prompt"], "A tweaked")
        studio.open_tile({"id": self.id, "tile": got[b]["ref"]})
        self.assertEqual(self.raw()["prompt"], "B tweaked")
        studio.open_tile({"id": self.id, "tile": got[None]["ref"]})
        self.assertEqual(self.raw()["prompt"], "loose")
        self.assertNotIn("tiles", self.raw())

    def test_migrates_clean_render_open_read_only(self):
        a = self.add_clip("A")
        st = self.raw()
        for k in ("drafts", "next_draft"):
            st.pop(k)
        st.update(open=a, dirty=False, tiles={})
        (self.tmp / self.id / "playground.json").write_text(json.dumps(st), encoding="utf-8")
        i = studio.info({"id": self.id})
        self.assertEqual((i["open"], i["readonly"], len(i["drafts"])), (a, True, 1))

    # ---- removed models (seed studio_model_trim): their tiles open on the first model in the file ----
    def add_render(self, model, label, size, params):
        self.add_picture("r1")
        f = self.tmp / self.id / "images" / "r1.json"
        f.write_text(json.dumps({"created": "2026-01-01T00:00:00", "model": {"id": model, "label": label}, "size": size,
                                 "params": params, "prompt": "a castle", "seed": 42,
                                 "loras": [{"slot": 1, "id": "gone_lora", "strength": 1.0}]}), encoding="utf-8")
        return "images/r1.png"

    def test_picture_of_a_removed_model_opens_on_muse(self):
        tile = self.add_render("moss_realism_v20", "Moss Realism v2.0 (spike)", "832x1216", {"steps": 8, "sampler": "euler"})
        i = studio.open_tile({"id": self.id, "tile": tile})
        st, muse = self.raw()["image"], im.get("muse_krea2")
        self.assertEqual((st["model"], st["prompt"], st["seed"]), ("muse_krea2", "a castle", 42))
        self.assertEqual(st["params"], im.defaults(muse))  # steps 8 was MOSS's value, not Muse's
        self.assertEqual(st["size"], "1024x1536")          # Muse has no 832x1216: the closest shape
        self.assertFalse(any(l["id"] for l in st["loras"]))
        self.assertEqual(i["banner"], "Rendered with Moss Realism v2.0 (spike) (removed), now set to Muse V4 (Krea 2)")
        d = studio.new_draft({"id": self.id, "tile": tile})
        self.assertEqual((d["readonly"], d["banner"], self.raw()["image"]["model"]), (False, "", "muse_krea2"))

    def test_picture_of_a_kept_model_keeps_its_settings(self):
        tile = self.add_render("janku_v5", "JANKU", "832x1216", {"steps": 22})
        i = studio.open_tile({"id": self.id, "tile": tile})
        st = self.raw()["image"]
        self.assertEqual((st["model"], st["params"]["steps"], st["size"], i["banner"]), ("janku_v5", 22, "832x1216", ""))

    def test_clip_of_a_removed_model_opens_on_10eros(self):
        clip = self.add_clip("old", model={"id": "h3_gguf_q6", "label": "HyperFlow"}, params={"main.steps": 4})
        i = studio.open_tile({"id": self.id, "tile": clip})
        st = self.raw()
        self.assertEqual((st["model"], st["params"]["main.steps"], st["prompt"]), ("h3_10eros", 8, "old"))
        self.assertIn("Rendered with HyperFlow (removed), now set to H3 10Eros", i["banner"])

    def test_loras_of_another_family_are_dropped_matching_ones_stay(self):
        import lora_library
        lib = [{"id": i, "family": f, "file": "x", "name": i} for i, f in (("m", "moss"), ("k", "krea2"), ("l", "krea2"), ("h", "minimax_h3"))]
        used = lambda *ids: [{"slot": n + 1, "id": i, "strength": 0.5} for n, i in enumerate(ids)]
        with mock.patch.object(lora_library, "entries", lambda: lib):
            tile = self.add_render("moss_realism_v20", "Moss", "832x1216", {})
            f = self.tmp / self.id / "images" / "r1.json"
            f.write_text(json.dumps({**json.loads(f.read_text(encoding="utf-8")), "loras": used("m", "k")}), encoding="utf-8")
            clip = self.add_clip("old", model={"id": "gone_video", "label": "Gone"}, loras=used("l", "h"))
            studio.open_tile({"id": self.id, "tile": tile})
            studio.open_tile({"id": self.id, "tile": clip})
        st = self.raw()
        self.assertEqual([l["id"] for l in st["image"]["loras"]][:2], ["", "k"])
        self.assertEqual([l["id"] for l in st["loras"]], ["", "h"])

    def test_loop_of_a_removed_model_names_both(self):
        clip = self.add_clip("x", model={"id": "h3_gguf_q6", "label": "HyperFlow"}, loop={"source": "clips/a.mp4"})
        self.assertTrue(studio.banner_of(self.id, clip).startswith("Loop of a.mp4 · Rendered with HyperFlow (removed)"))

    def test_studio_set_to_a_removed_model_loads_on_the_first(self):
        st = self.raw(); st["model"] = "h3_gguf_q6"; st["image"]["model"] = "moss_realism_v20"
        (self.tmp / self.id / "playground.json").write_text(json.dumps(st), encoding="utf-8")
        self.assertEqual((playground.load(self.id)["model"], ip.load(self.id)["model"]), ("h3_10eros", "muse_krea2"))

    def test_old_clip_with_stale_params_opens(self):
        clip = self.add_clip("old", params={**playground.load(self.id)["params"], "length": 3})
        studio.open_tile({"id": self.id, "tile": clip})
        self.assertEqual(self.raw()["prompt"], "old")
        self.assertNotIn("length", self.raw()["params"])

    def test_rename_tile(self):
        clip = self.add_clip("A")
        self.assertEqual(studio.rename({"id": self.id, "tile": clip, "name": "  Forest   take 1 "})["names"], {clip: "Forest take 1"})
        self.assertEqual(studio.rename({"id": self.id, "tile": clip, "name": ""})["names"], {})
        i = studio.rename({"id": self.id, "tile": "draft:1", "name": "my draft"})
        self.assertEqual((i["names"], i["drafts"][0]["label"]), ({"draft:1": "my draft"}, "my draft"))
        with self.assertRaises(ValueError):
            studio.rename({"id": self.id, "tile": "clips/gone.mp4", "name": "x"})

    # ---- stage 3: layout config + default prompt / negative ----
    def test_config_covers_every_model(self):
        import studio_models as sm
        ms = sm.models()
        self.assertEqual(set(ms), {m["id"] for m in pm.models()} | {m["id"] for m in im.models()})
        self.assertNotIn("ltx23", ms)
        self.assertTrue(ms["janku_v5"]["prompt"]["negative"])
        self.assertTrue(ms["janku_v5"]["prompt"]["default"])  # from image_models.json's prompt_default
        self.assertFalse(ms["h3_image"]["prompt"]["negative"])

    def test_config_refuses_bad_values(self):
        import studio_models as sm
        with self.assertRaises(ValueError):
            sm.check({"references": {"slots": 99}}, "x")
        with self.assertRaises(ValueError):
            sm.check({"references": {"toggles": ["middle"]}}, "x")
        with self.assertRaises(ValueError):
            sm.clean_defaults({"prompt": 5})
        with self.assertRaises(ValueError):
            sm.clean_defaults({"other": "x"})

    def test_video_default_prompt_joined_at_render(self):
        playground.save({"id": self.id, "prompt": "she waves", "defaults": {"prompt": "cinematic, 35mm", "negative": None}})
        snap = playground.snapshot(self.id)
        self.assertEqual((snap["prompt"], snap["studio_prompt"]), ("cinematic, 35mm, she waves", "she waves"))
        self.assertEqual(self.raw()["prompt"], "she waves")  # the prompt itself stays clean

    def test_studio_image_half_starts_clean_and_joins(self):
        ip.save({"id": self.id, "model": "janku_v5"})
        st = self.raw()["image"]
        self.assertEqual((st["prompt"], st["negative"]), ("", ""))
        ip.save({"id": self.id, "prompt": "a cat"})
        snap = ip.snapshot(self.id)
        self.assertTrue(snap["prompt"].endswith(", a cat") and snap["prompt"].startswith("masterpiece"))
        self.assertTrue(snap["negative"])  # JANKU's default negative
        self.assertEqual(snap["studio_prompt"], "a cat")

    def test_model_switch_drops_tile_defaults(self):
        playground.save({"id": self.id, "defaults": {"prompt": "x", "negative": None}})
        two = pm.models() + [{**pm.models()[0], "id": "other"}]  # there is one video model: a second one for the switch
        with mock.patch.object(pm, "models", lambda: two):
            playground.save({"id": self.id, "model": "other"})
        self.assertNotIn("defaults", self.raw())

    def test_reopen_gives_prompt_without_defaults(self):
        playground.save({"id": self.id, "prompt": "she waves", "defaults": {"prompt": "cinematic", "negative": None}})
        snap = playground.snapshot(self.id)
        src = self.tmp / "x.mp4"; src.write_bytes(b"\0")
        clip = playground.add_clip(self.id, src, snap, seed=3)["video"]
        playground.save({"id": self.id, "prompt": "other"})
        studio.open_tile({"id": self.id, "tile": clip})
        st = self.raw()
        self.assertEqual((st["prompt"], st["defaults"]["prompt"]), ("she waves", "cinematic"))

    def test_old_playgrounds_unaffected_by_defaults(self):
        vid = playground.new({})["id"]
        playground.save({"id": vid, "prompt": "plain"})
        self.assertEqual(playground.snapshot(vid)["prompt"], "plain")
        img = ip.new({})["id"]
        ip.save({"id": img, "model": "janku_v5"})
        self.assertTrue(ip.load(img)["prompt"].startswith("masterpiece"))  # the image playground still prefills its prompt

    # ---- stage 4: stills in the Remix timeline ----
    def test_remix_takes_stills_with_seconds(self):
        st = playground.save({"id": self.id, "remix": ["images/a.png@3", "images/b.jpg@0.5", "clips/x.mp4"]})
        self.assertEqual(st["remix"], ["images/a.png@3", "images/b.jpg@0.5", "clips/x.mp4"])
        for bad in (["images/a.png"], ["images/a.png@0.2"], ["images/a.png@31"], ["images/a.gif@3"], ["../a.png@3"]):
            with self.assertRaises(ValueError):
                playground.save({"id": self.id, "remix": bad})

    def test_remaster_refuses_stills(self):
        playground.save({"id": self.id, "remix": ["images/a.png@3"]})
        plan = playground.remaster_plan({"id": self.id})
        self.assertFalse(plan["ok"])
        self.assertIn("still", plan["reason"])

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg not on PATH")
    def test_export_with_stills(self):
        import subprocess
        from PIL import Image
        d = playground.folder(self.id)
        (d / "clips").mkdir(exist_ok=True); (d / "images").mkdir(exist_ok=True)
        subprocess.run([shutil.which("ffmpeg"), "-y", "-loglevel", "error", "-f", "lavfi", "-i", "color=c=red:s=320x240:r=24:d=1",
                        "-pix_fmt", "yuv420p", str(d / "clips" / "c.mp4")], check=True)
        Image.new("RGB", (200, 300), "blue").save(d / "images" / "p.png")
        playground.save({"id": self.id, "remix": ["clips/c.mp4", "images/p.png@2"]})
        out = playground.export_remix({"id": self.id})
        self.assertFalse(out["copied"])
        self.assertAlmostEqual(out["seconds"], 3, delta=0.2)
        info = playground.video_info(morpheus.OUTPUT / out["video"])
        self.assertEqual((info["w"], info["h"]), (320, 240))
        self.assertAlmostEqual(info["seconds"], 3, delta=0.2)
        # stills only: the first picture's frame at 24 fps
        playground.save({"id": self.id, "remix": ["images/p.png@1.5"]})
        info = playground.video_info(morpheus.OUTPUT / playground.export_remix({"id": self.id})["video"])
        self.assertEqual((info["w"], info["h"], round(info["fps"])), (200, 300, 24))

    def test_unknown_tile_refused(self):
        for bad in ("clips/nope.mp4", "../x.mp4", "images/x.jpg"):
            with self.assertRaises(ValueError):
                studio.open_tile({"id": self.id, "tile": bad})

    def test_render_only_from_a_draft_and_the_draft_stays(self):
        playground.save({"id": self.id, "prompt": "run me"})
        self.assertEqual(studio.run_source(self.id), "draft:1")
        self.add_clip("run me")  # the render lands as a new tile; nothing moves in the editor (Q1)
        i = studio.info({"id": self.id})
        self.assertEqual((i["open"], self.raw()["prompt"]), ("draft:1", "run me"))
        clip = self.add_clip("other")
        studio.open_tile({"id": self.id, "tile": clip})
        with self.assertRaises(ValueError):
            studio.run_source(self.id)  # read-only: no render from a rendered tile

    def test_banner_and_deleted_open_tile(self):
        a = self.add_clip("A")
        loopy = self.add_clip("A", loop={"source": "clips/" + a.split("/")[-1]})
        studio.open_tile({"id": self.id, "tile": loopy})
        self.assertTrue(studio.info({"id": self.id})["banner"].startswith("Loop of "))
        (self.tmp / self.id / loopy).unlink()
        self.assertEqual(studio.info({"id": self.id})["open"], "draft:1")

    def test_open_picture_tile_switches_to_image_side(self):
        ip.save({"id": self.id, "prompt": "a picture prompt"})
        src = self.tmp / "p.png"
        import base64
        src.write_bytes(base64.b64decode(PNG.split(",")[1]))
        ref = ip.add_images(self.id, [str(src)], [5], ip.snapshot(self.id))[0]["image"]
        ip.save({"id": self.id, "prompt": "changed since"})
        studio.open_tile({"id": self.id, "tile": ref})
        st = self.raw()
        self.assertEqual((st["side"], st["image"]["prompt"], st["open"]), ("image", "a picture prompt", ref))

    def test_run_source_none_for_other_kinds(self):
        self.assertIsNone(studio.run_source(ip.new({})["id"]))
        self.assertIsNone(studio.run_source(playground.new({})["id"]))

    def test_image_playground_unchanged(self):
        other = ip.new({})["id"]
        ip.save({"id": other, "prompt": "x"})
        st = json.loads((self.tmp / other / "playground.json").read_text(encoding="utf-8"))
        self.assertEqual((st["kind"], st["prompt"]), ("image", "x"))
        self.assertNotIn("image", st)


class ResharpenLast(unittest.TestCase):
    """Glia seed muse_resharpen stage 2: clip viewer "Resharpen last frame" fills the image half's Resharpen helper."""
    setUp, tearDown, raw = Studio.setUp, Studio.tearDown, Studio.raw
    def _clip(self, start=True):
        import base64
        d = self.tmp / self.id
        (d / "clips").mkdir(parents=True, exist_ok=True)
        meta = {"prompt": "<Subject 1> dances"}
        if start:
            (d / "start_1.png").write_bytes(base64.b64decode(PNG.split(",")[1]))
            meta["start_frame"] = "start_1.png"
        (d / "clips" / "c.mp4").write_bytes(b"x")
        (d / "clips" / "c.json").write_text(json.dumps(meta), encoding="utf-8")
        return f"{self.tmp.name}/{self.id}/clips/c.mp4"

    def _run(self, video):
        with mock.patch.object(playground, "last_frame", lambda req: {"data": PNG}):
            return studio.resharpen_last({"id": self.id, "video": video})

    def test_last_frame_and_persona_in_resharpen_on_the_image_side(self):
        st = self._run(self._clip())
        raw = self.raw()
        self.assertEqual(raw["side"], "image")
        img = ip.load(self.id)
        self.assertEqual(img["model"], "muse_resharpen")
        self.assertEqual(img["params"]["mode"], "max")
        self.assertEqual(img["prompt"], "")  # the video prompt is not taken over
        self.assertTrue(img["inputs"][0] and img["inputs"][1])
        snap = ip.snapshot(self.id)
        self.assertEqual(snap["persona"], img["inputs"][1])

    def test_clip_without_start_frame_has_no_persona(self):
        self._run(self._clip(start=False))
        img = ip.load(self.id)
        self.assertTrue(img["inputs"][0])
        self.assertIsNone(img["inputs"][1])

    def test_keeps_the_users_cheap_settings_but_picks_max(self):
        ip.save({"id": self.id, "model": "muse_resharpen", "params": {"mode": "cheap", "strength": 0.45}})
        self._run(self._clip())
        prm = ip.load(self.id)["params"]
        self.assertEqual((prm["mode"], prm["strength"]), ("max", 0.45))


class Migrate(unittest.TestCase):
    """Seed studio_only: every old Video / Image playground becomes a Studio (studio.migrate / migrate_all)."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.p = [mock.patch.object(playground, "ROOT", self.tmp), mock.patch.object(ip, "ROOT", self.tmp),
                  mock.patch.object(morpheus, "OUTPUT", self.tmp.parent)]
        for x in self.p:
            x.start()

    def tearDown(self):
        for x in self.p:
            x.stop()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def raw(self, pid):
        return json.loads((self.tmp / pid / "playground.json").read_text(encoding="utf-8"))

    def put(self, pid, st):
        (self.tmp / pid / "playground.json").write_text(json.dumps(st), encoding="utf-8")

    def file(self, pid, rel, data=b"x"):
        f = self.tmp / pid / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(data)

    def video(self, kind=True):
        pid = playground.new({})["id"]
        st = self.raw(pid)
        st.update(prompt="a cat walks", remix=["clips/a.mp4"], starred=True, cover="clips/a.mp4", updated="2026-11-13T10:00:00")
        if not kind:
            st.pop("kind")
        self.put(pid, st)
        self.file(pid, "clips/a.mp4")
        self.file(pid, "clips/a.json", b"{}")
        return pid

    def image(self, pictures=True):
        pid = ip.new({})["id"]
        st = self.raw(pid)
        st.update(prompt="masterpiece, a fox", negative="blurry", count=2, starred=True, cover="images/p.png", updated="2026-11-16T09:00:00")
        self.put(pid, st)
        if pictures:
            self.file(pid, "images/p.png")
            self.file(pid, "images/p.json", b"{}")
        return pid

    def test_video_becomes_studio_on_the_video_side(self):
        pid = self.video()
        self.assertEqual(studio.migrate(pid), "video")
        st = self.raw(pid)
        self.assertEqual((st["kind"], st["side"]), ("studio", "video"))
        self.assertEqual((st["prompt"], st["remix"], st["starred"], st["cover"]), ("a cat walks", ["clips/a.mp4"], True, "clips/a.mp4"))
        self.assertEqual(st["updated"], "2026-11-13T10:00:00")  # the gallery order stays
        self.assertEqual(st["defaults"], {"prompt": "", "negative": ""})  # the old prompt is the whole prompt
        self.assertEqual(st["image"]["model"], im.models()[0]["id"])
        self.assertEqual(st["open"], "draft:1")
        self.assertEqual(st["drafts"]["draft:1"]["settings"]["prompt"], "a cat walks")
        self.assertTrue((self.tmp / pid / "clips/a.mp4").is_file())
        self.assertEqual(json.loads((self.tmp / pid / "playground.json.pre_studio").read_text(encoding="utf-8"))["kind"], "video")
        self.assertEqual(studio.info({"id": pid})["open"], "draft:1")
        snap = playground.snapshot(pid)
        self.assertEqual(snap["prompt"], "a cat walks")  # no model default joined in front

    def test_legacy_video_without_kind(self):
        pid = self.video(kind=False)
        self.assertEqual(studio.migrate(pid), "video")
        self.assertEqual(self.raw(pid)["kind"], "studio")

    def test_image_becomes_studio_on_the_image_side(self):
        pid = self.image()
        self.assertEqual(studio.migrate(pid), "image")
        st = self.raw(pid)
        self.assertEqual((st["kind"], st["side"], st["starred"], st["cover"]), ("studio", "image", True, "images/p.png"))
        self.assertEqual(st["updated"], "2026-11-16T09:00:00")
        self.assertEqual(st["model"], pm.models()[0]["id"])  # a fresh video half
        self.assertEqual((st["image"]["prompt"], st["image"]["negative"], st["image"]["count"]), ("masterpiece, a fox", "blurry", 2))
        self.assertNotIn("cover", st["image"])
        self.assertNotIn("kind", st["image"])
        half = ip.load(pid)
        self.assertEqual((half["studio"], half["prompt"]), (True, "masterpiece, a fox"))
        self.assertEqual(ip.snapshot(pid)["prompt"], "masterpiece, a fox")  # the old prompt is not doubled
        row = next(r for r in playground.list_all() if r["id"] == pid)
        self.assertEqual((row["kind"], row["clips"]), ("studio", 1))

    def test_empty_image_playground_is_deleted(self):
        pid = self.image(pictures=False)
        self.assertEqual(studio.migrate(pid), "deleted")
        self.assertFalse((self.tmp / pid).exists())

    def test_studio_left_alone_and_second_run_changes_nothing(self):
        sid = studio.new({})["id"]
        before = (self.tmp / sid / "playground.json").read_bytes()
        vid, iid = self.video(), self.image()
        self.assertEqual(studio.migrate_all(), {sid: "studio", vid: "video", iid: "image"})
        self.assertEqual((self.tmp / sid / "playground.json").read_bytes(), before)
        self.assertFalse((self.tmp / sid / "playground.json.pre_studio").exists())
        after = {p: (self.tmp / p / "playground.json").read_bytes() for p in (vid, iid)}
        self.assertEqual(set(studio.migrate_all().values()), {"studio"})
        self.assertEqual({p: (self.tmp / p / "playground.json").read_bytes() for p in (vid, iid)}, after)

    def test_refuses_unknown_kind_and_missing_playground(self):
        pid = self.video()
        st = self.raw(pid)
        st["kind"] = "board"
        self.put(pid, st)
        with self.assertRaises(ValueError):
            studio.migrate(pid)
        self.assertEqual(self.raw(pid)["kind"], "board")
        with self.assertRaises(ValueError):
            studio.migrate("nope")

    def _clip_tile(self, pid, model_id):
        self.file(pid, "clips/b.mp4")
        self.file(pid, "clips/b.json", json.dumps({"model": {"id": model_id, "label": "x"}, "prompt": "old clip", "seed": 7}).encode())
        return studio.open_tile({"id": pid, "tile": "clips/b.mp4"})

    def test_clip_of_a_removed_model_still_opens(self):
        pid = self.video()
        studio.migrate(pid)
        before = playground.load(pid)["model"]
        info = self._clip_tile(pid, "h3_gone_since")
        st = playground.load(pid)
        self.assertEqual((info["open"], info["readonly"]), ("clips/b.mp4", True))
        self.assertEqual((st["model"], st["prompt"], st["seed"]), (before, "old clip", 7))

    def test_clip_of_a_known_model_takes_it(self):
        pid = self.video()
        studio.migrate(pid)
        other = pm.models()[-1]["id"]
        self._clip_tile(pid, other)
        self.assertEqual(playground.load(pid)["model"], other)

    def test_list_shows_only_studios(self):
        vid, sid = self.video(), studio.new({})["id"]
        self.assertEqual([r["id"] for r in playground.list_all()], [sid])


class Merge(unittest.TestCase):
    """Gallery drag and drop: Studio A dropped on Studio B (studio.merge)."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.p = [mock.patch.object(playground, "ROOT", self.tmp), mock.patch.object(ip, "ROOT", self.tmp),
                  mock.patch.object(morpheus, "OUTPUT", self.tmp.parent)]
        for x in self.p:
            x.start()
        self.a, self.b = studio.new({})["id"], studio.new({})["id"]

    def tearDown(self):
        for x in self.p:
            x.stop()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def raw(self, pid):
        return json.loads((self.tmp / pid / "playground.json").read_text(encoding="utf-8"))

    def put(self, pid, st):
        (self.tmp / pid / "playground.json").write_text(json.dumps(st), encoding="utf-8")

    def file(self, pid, rel, data=b"x"):
        f = self.tmp / pid / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(data if isinstance(data, bytes) else json.dumps(data).encode())

    def fill_a(self):
        a = self.a
        self.file(a, "start_1.png")
        self.file(a, "clips/c1.mp4"); self.file(a, "clips/c1_thumb.jpg")
        self.file(a, "clips/c1.json", {"playground": a, "video": f"playground/{a}/clips/c1.mp4", "start_frame": "start_1.png", "prompt": "a"})
        self.file(a, "images/p1.png"); self.file(a, "images/p1.json", {"image": f"playground/{a}/images/p1.png", "inputs": ["in1_9.png"]})
        self.file(a, "in1_9.png")
        self.file(a, "remix/remix_1.mp4")
        st = self.raw(a)
        st.update(remix=["clips/c1.mp4", "images/p1.png@2"], names={"clips/c1.mp4": "Hero"}, cover="clips/c1.mp4", hearts={"images/p1.png": "images/p1.png"})
        st["drafts"]["draft:1"]["settings"] = {"prompt": "draft of a", "start": "start_1.png"}
        st["open"] = "clips/c1.mp4"
        self.put(a, st)

    def test_moves_everything_and_a_is_gone(self):
        self.fill_a()
        b_st = self.raw(self.b)
        b_st["remix"] = ["clips/old.mp4"]
        self.put(self.b, b_st)
        res = studio.merge({"id": self.b, "source": self.a})
        self.assertEqual((res["moved"], res["id"]), (2, self.b))
        self.assertFalse((self.tmp / self.a).exists())
        for rel in ("start_1.png", "in1_9.png", "clips/c1.mp4", "clips/c1_thumb.jpg", "images/p1.png", "remix/remix_1.mp4"):
            self.assertTrue((self.tmp / self.b / rel).is_file(), rel)
        meta = json.loads((self.tmp / self.b / "clips/c1.json").read_text(encoding="utf-8"))
        self.assertEqual((meta["playground"], meta["video"], meta["start_frame"]), (self.b, f"playground/{self.b}/clips/c1.mp4", "start_1.png"))
        st = self.raw(self.b)
        self.assertEqual(st["remix"], ["clips/old.mp4", "clips/c1.mp4", "images/p1.png@2"])  # appended
        self.assertEqual(st["names"]["clips/c1.mp4"], "Hero")
        self.assertEqual(st["cover"], "clips/c1.mp4")  # B had none
        self.assertEqual(st["hearts"], {"images/p1.png": "images/p1.png"})
        drafts = [d["settings"].get("prompt") for d in st["drafts"].values()]
        self.assertIn("draft of a", drafts)
        self.assertEqual(len(st["drafts"]), 2)  # B's own + A's
        self.assertEqual(st["open"], "draft:1")  # B stays where it was
        row = next(r for r in playground.list_all() if r["id"] == self.b)
        self.assertEqual(row["clips"], 2)
        self.assertEqual([r["id"] for r in playground.list_all()], [self.b])

    def test_clash_renames_the_group_and_its_references(self):
        self.fill_a()
        self.file(self.b, "clips/c1.mp4", b"B's own")
        self.file(self.b, "clips/c1.json", {"prompt": "b"})
        self.file(self.b, "start_1.png", b"B's frame")
        studio.merge({"id": self.b, "source": self.a})
        d = self.tmp / self.b
        self.assertEqual((d / "clips/c1.mp4").read_bytes(), b"B's own")
        self.assertTrue((d / "clips/c1_m2.mp4").is_file() and (d / "clips/c1_m2_thumb.jpg").is_file())
        meta = json.loads((d / "clips/c1_m2.json").read_text(encoding="utf-8"))
        self.assertEqual((meta["video"], meta["start_frame"]), (f"playground/{self.b}/clips/c1_m2.mp4", "start_1_m2.png"))
        self.assertEqual((d / "start_1.png").read_bytes(), b"B's frame")
        st = self.raw(self.b)
        self.assertIn("clips/c1_m2.mp4", st["remix"])
        self.assertEqual(st["names"].get("clips/c1_m2.mp4"), "Hero")
        self.assertIn("start_1_m2.png", [x["settings"].get("start") for x in st["drafts"].values()])

    def test_refuses_self_missing_and_non_studio(self):
        with self.assertRaises(ValueError):
            studio.merge({"id": self.b, "source": self.b})
        with self.assertRaises(ValueError):
            studio.merge({"id": self.b, "source": ""})
        with self.assertRaises(ValueError):
            studio.merge({"id": self.b, "source": "nope"})
        st = self.raw(self.a)
        st["kind"] = "video"
        self.put(self.a, st)
        with self.assertRaises(ValueError):
            studio.merge({"id": self.b, "source": self.a})
        self.assertTrue((self.tmp / self.a).exists())  # nothing moved


if __name__ == "__main__":
    unittest.main()
