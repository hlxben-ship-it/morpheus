"""Dreamforge Training (Glia seed dreamforge_training) without GPU or Claude: the round (brain → renders), rating, the log, the
coach's proposal, accept / reject / rollback of guide edits, and that Dreamforge and Mansion Auto Mode read the edited guide.
python -m unittest engine.test_training"""
import json
import shutil
import tempfile
import random
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image

import mansion
import prompt_guide
import training

GUIDE = "Writing the image prompt. Rule one: order is emphasis.\n" + "Filler rule that keeps the guide long enough. " * 8 + "\nRule two: hands render clean on a surface."
CAST = [{"id": "ana", "name": "Ana", "keywords": "ana_x", "category": "character"}]


def fake_pick(picks, family, limit=3):
    PICKED.append(limit)
    return [{"id": p["id"], "name": p["id"].title(), "category": "x", "path": "p", "strength": float(p.get("strength", 1.0))}
            for p in picks if p["id"] in ("ana", "act1")]


PICKED = []  # the limit each fake_pick call got


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        (self.tmp / "g.md").write_text("<!-- version: 1 -->\n" + GUIDE + "\n", encoding="utf-8")
        self.patches = [mock.patch.object(training, "DIR", self.tmp / "t"),
                        mock.patch.object(prompt_guide, "FILE", self.tmp / "g.md"),
                        mock.patch.object(prompt_guide, "HISTORY", self.tmp / "hist"),
                        mock.patch.object(training, "characters", lambda: CAST),
                        mock.patch.object(training.lora_library, "pick_valid", fake_pick),
                        mock.patch.object(training.lora_library, "get", lambda i: {"id": i, "category": "character" if i == "ana" else "act"} if i in ("ana", "act1") else None),
                        mock.patch.object(training.dreamforge, "families", lambda: {"generate": "krea2", "edit": "qwen"}),
                        mock.patch.object(training.mansion, "auto_library", lambda: [])]
        for p in self.patches:
            p.start()
        training.RUNNING.clear()

    def tearDown(self):
        for p in self.patches:
            p.stop()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def brain(self, n=3, probe=""):
        return lambda msg, system, schema: {"prompts": [{"prompt": f"scene {i}", "character": "ana" if i else "ghost", "probe": probe if i == 0 else "",
                                                         "loras": [{"id": "act1", "strength": 0.8}, {"id": "nope", "strength": 1}]} for i in range(n)]}

    def render_ok(self, prompt, loras, seed, w=1024, h=1024):
        f = self.tmp / f"{seed}.png"
        Image.new("RGB", (8, 8)).save(f)
        return f

    def round(self, n=3, render=None, **kw):
        r = training.new_round({"moods": ["hardcore", "bogus"], "n": n})
        return training.run(r["id"], self.brain(n, **kw), render or self.render_ok)

    def rate_all(self, r, score=6, chips=("limbs",)):
        for i in range(len(r["items"])):
            training.rate({"id": r["id"], "i": i, "score": score, "chips": list(chips) + ["bogus"], "comment": "legs wrong"})


class RoundTest(Base):
    def test_brief_carries_moods_guide_overused_probes(self):
        training._save_state({"overused": ["rooftop at dusk"], "probes": [{"hypothesis": "legs need owners", "instruction": "one clause per leg"}]})
        system, msg = training.brief(["hardcore"], 10)
        self.assertIn("Rule two: hands", system)
        hint = next(m[2] for m in mansion.MOODS if m[0] == "hardcore")
        self.assertIn(hint, msg)
        self.assertIn("rooftop at dusk", msg)
        self.assertIn("legs need owners", msg)
        self.assertIn("id=ana", msg)

    def test_detail_and_fantasy_switches_reach_the_brain(self):
        r = training.new_round({"moods": ["detail", "fantasy"], "n": 2})
        self.assertEqual(r["moods"], ["detail", "fantasy"])
        _, msg = training.brief(r["moods"], 2)
        self.assertIn("objects lying around", msg)
        self.assertIn("night elf", msg)
        self.assertNotIn("night elf", training.brief(["hardcore"], 2)[1])
        self.assertIn("night elf", dict((m[0], m[2]) for m in mansion.MOODS)["fantasy"])  # Mansion Auto Mode has them too
        self.assertEqual([m[0] for m in mansion.MOODS][-4:], ["rough", "public", "shapes", "niche"])

    def test_mood_rework_crew_and_explicit_gone(self):
        ids = [m[0] for m in mansion.MOODS]
        self.assertNotIn("group", ids)
        self.assertNotIn("explicit", ids)
        self.assertEqual(training.new_round({"moods": ["group", "explicit", "rough"], "n": 2})["moods"], ["rough"])  # old ids dropped
        self.assertEqual(training.CONFLICTS, [{"solo", "couple"}])  # crew gone; solo (2026-12-14) excludes couple
        hint = dict((m[0], m[2]) for m in mansion.MOODS)["niche"]
        self.assertIn("clearly adult", hint)
        self.assertIn("never passed out", hint)
        rows = [{"score": 4, "moods": ["group"], "version": 1}]
        with mock.patch.object(training, "log_rows", lambda: rows):
            self.assertEqual(training.mood_scores()[0]["label"], "(retired) crew")

    def test_third_person_only_in_couple_about_one_in_fifteen(self):
        rng = random.Random(7)
        draws = [mansion.third_person(["couple"], 10, rng) for _ in range(3000)]
        share = sum(len(d) for d in draws) / 30000
        self.assertAlmostEqual(share, 1 / 15, delta=0.01)
        self.assertEqual({w for d in draws for w in d.values()}, {"woman", "man"})
        self.assertEqual(mansion.third_person(["hardcore", "rough"], 10, rng), {})  # block: no couple, no third person
        line = mansion.people_lines({3: "man"}, 10)
        self.assertIn("prompt 4 shows exactly three people", line)
        self.assertIn("second man", line)
        self.assertIn("exactly two", line)
        self.assertEqual(mansion.people_lines({}, 10), "")

    def test_briefs_cap_at_three_people_and_name_the_threesome(self):
        self.assertIn(mansion.MAX_PEOPLE, training.brief(["trippy"], 3)[0])
        with mock.patch.object(mansion, "third_person", lambda moods, n, rng=None: {1: "woman"} if "couple" in moods else {}):
            self.assertIn("prompt 2 shows exactly three people", training.brief(["couple"], 3)[1])
            self.assertNotIn("exactly three people", training.brief(["rough"], 3)[1])
            with mock.patch.object(mansion, "get", lambda i: {"name": "Ana", "example": ""}):
                system, msg, _ = mansion.auto_brief({"id": "ana", "moods": ["couple"], "n": 3})
                self.assertIn(mansion.MAX_PEOPLE, system)
                self.assertIn("second woman", msg)

    def test_the_models_answer_is_kept_also_when_it_gives_no_prompts(self):
        r = training.new_round({"moods": ["solo"], "n": 2})
        r = training.run(r["id"], lambda m, s, sc: {"prompts": [], "note": "I left these out because X."}, self.render_ok)
        self.assertEqual((r["status"], r["note"]), ("error", "I left these out because X."))
        self.assertIn('"prompts": []', r["answer"])
        ok = self.round()
        self.assertEqual((ok["status"], ok["note"]), ("rate", ""))
        self.assertIn("scene 0", ok["answer"])

    def test_prompt_writer_is_picked_per_round_and_the_key_never_stored(self):
        import server
        calls = []
        claude = lambda msg, session, **kw: (calls.append(("claude", kw["model"])) or self.brain(1)(msg, "", {}), "sid")
        router = lambda model, key, *a, **kw: calls.append(("openrouter", model["id"], key)) or self.brain(1)("", "", {})
        ids = [w["id"] for w in training.writers()]
        self.assertEqual(ids[:3], ["sonnet", "haiku", "opus"])
        paid = next(w["id"] for w in training.writers() if w["via"] == "openrouter")
        handler = server.Handler.__new__(server.Handler)

        class Now:  # the round's thread, run on the spot
            def __init__(self, target, args, daemon): self.go = lambda: target(*args)
            def start(self): self.go()
        with mock.patch.object(server, "ask_claude", claude), mock.patch.object(server.chat_models, "ask_openrouter", router), \
                mock.patch.object(server.threading, "Thread", Now), mock.patch.object(server.Handler, "engine_job", side_effect=RuntimeError("no gpu")):
            for wid in (None, "haiku", "opus"):
                handler.training_start({"n": 1, "writer": wid})
            r = handler.training_start({"n": 1, "writer": paid, "key": "sk-or-secret"})
            self.assertEqual(calls, [("claude", "sonnet"), ("claude", "haiku"), ("claude", "opus"), ("openrouter", paid, "sk-or-secret")])
            self.assertEqual(training.load(r["id"])["writer"]["id"], paid)
            before = len(training.rounds())
            for bad in ({"writer": paid}, {"writer": "nope"}):  # no key, unknown model: refused, nothing sent, no round left behind
                with self.assertRaises(ValueError):
                    handler.training_start({"n": 1, **bad})
            self.assertEqual((len(calls), len(training.rounds()), training.RUNNING), (4, before, set()))
        self.assertFalse(any("sk-or-secret" in f.read_text(encoding="utf-8") for f in training.DIR.rglob("*.json*")))

    def test_a_partner_probe_waits_in_a_solo_round(self):
        training._save_state({"probes": [{"hypothesis": "his legs double", "instruction": "one sentence per leg", "mood": "any"},
                                         {"hypothesis": "wings need roots", "instruction": "say where each wing grows; the theme stays", "mood": "any"}]})
        self.assertEqual([p["hypothesis"] for p in training.waiting_probes(["solo"], 10)], ["wings need roots"])
        self.assertEqual(len(training.waiting_probes(["hardcore"], 10)), 2)
        self.assertNotIn("his legs double", training.brief(["solo"], 10)[1])
        self.assertIn("his legs double", training.brief(["hardcore"], 10)[1])
        self.assertEqual(len(training.state()["probes"]), 2)  # it waits, it is not dropped

    def test_style_and_craft_rules_reach_the_brain(self):
        e = {"id": "phone", "name": "Phone photo", "when": "A casual phone snapshot. More.", "keywords": "ph0ne"}
        with mock.patch.object(training.lora_library, "get", lambda i: e if i == "phone" else None):
            msg = training.brief(["trippy"], 3, None, {"id": "phone"})[1]
            self.assertIn('style LoRA "Phone photo" is on every picture', msg)
            self.assertIn("ph0ne", msg)
            self.assertNotIn("STYLE of the whole round", training.brief(["trippy"], 3)[1])
            seen = []
            r = training.new_round({"moods": ["trippy"], "n": 1})
            training._patch(r["id"], lambda x: x.update(style={"id": "phone", "name": "Phone photo", "strength": 1.0, "forced": True}))
            training.run(r["id"], lambda m, s, sc: seen.append(m) or self.brain(1)(m, s, sc), self.render_ok)
            self.assertIn("Phone photo", seen[0])  # the round hands its own style over
        system = training.brief(["trippy"], 3)[0]
        self.assertIn("about 150 words", system)
        self.assertIn("ONLY WHAT THE CAMERA SEES", system)

    def test_the_coach_runs_on_the_rounds_own_model(self):
        import server
        calls = []
        answer = {"summary": "s", "confidence": "low", "edits": [], "lora_suspects": [], "probes": [], "overused": [], "creativity": ""}
        router = lambda model, key, message, pictures, *a, **kw: (calls.append((model["id"], key, [p.name for p in pictures], all(p.is_file() for p in pictures), message)), answer)[1]
        claude = lambda msg, session, **kw: (calls.append(("claude", kw["model"], kw["see"])) or answer, "sid")
        paid = next(w["id"] for w in training.writers() if w["via"] == "openrouter")
        handler = server.Handler.__new__(server.Handler)

        class Now:
            def __init__(self, target, args, daemon): self.go = lambda: target(*args)
            def start(self): self.go()
        with mock.patch.object(server, "ask_claude", claude), mock.patch.object(server.chat_models, "ask_openrouter", router), \
                mock.patch.object(server.threading, "Thread", Now), mock.patch.object(server, "CHAT_DIR", self.tmp / "chat"):
            r = self.round()
            self.rate_all(r, score=2)
            training._patch(r["id"], lambda x: x.update(writer={"id": paid, "label": "Paid"}))
            with self.assertRaises(ValueError):
                handler.training_coach({"id": r["id"]})  # no key: refused, the round stays open for rating
            self.assertEqual((calls, training.load(r["id"])["status"]), ([], "rate"))
            training._patch(r["id"], lambda x: x.update(error="Coach: old"))
            done = handler.training_coach({"id": r["id"], "key": "sk-or-secret"})
            self.assertEqual((done["status"], done["error"]), ("coached", ""))
            model, key, names, there, message = calls[0]
            self.assertEqual((model, key, there, len(names)), (paid, "sk-or-secret", True, 3))
            self.assertTrue(all(n in message for n in names))
            self.assertNotIn("Read tool", message)
            self.assertNotIn("working folder", message)
            self.assertEqual(list((self.tmp / "chat").iterdir()), [])  # the copies are gone
            r = self.round()  # an older round without a writer: Claude Sonnet, as before
            training._patch(r["id"], lambda x: x.pop("writer"))
            self.rate_all(r, score=2)
            handler.training_coach({"id": r["id"]})
            self.assertEqual(calls[1], ("claude", "sonnet", True))
        self.assertFalse(any("sk-or-secret" in f.read_text(encoding="utf-8") for f in training.DIR.rglob("*.json*")))

    def test_a_coach_cut_off_by_a_restart_can_be_asked_again(self):
        import server
        r = self.round()
        self.rate_all(r)
        rid = r["id"]
        row = lambda: next(x for x in training.rounds() if x["id"] == rid)
        training.COACHING.add(rid)
        training.finish(rid)
        self.assertEqual((training.load(rid)["error"], row()["failed"]), ("", False))  # at work: no error
        handler = server.Handler.__new__(server.Handler)
        with mock.patch.object(server.threading, "Thread", side_effect=AssertionError("a second coach")):
            self.assertEqual(handler.training_coach({"id": rid})["status"], "coaching")  # a second click starts nothing
        training.COACHING.clear()  # the restart
        self.assertIn("ask Morpheus again", training.load(rid)["error"])
        self.assertTrue(row()["failed"])
        answer = {"summary": "s", "confidence": "low", "edits": [], "lora_suspects": [], "probes": [], "overused": [], "creativity": ""}
        training.coach(rid, lambda *a: answer)
        self.assertEqual((training.load(rid)["status"], training.load(rid)["error"], training.COACHING), ("coached", "", set()))

    def test_solo_shows_nobody_else(self):
        rule = "No part of anyone else is visible"
        self.assertIn(rule, training.brief(["solo", "hardcore"], 3)[1])
        self.assertNotIn(rule, training.brief(["hardcore"], 3)[1])
        with mock.patch.object(mansion, "get", lambda i: {"name": "Ana", "example": ""}):
            self.assertIn(rule, mansion.auto_brief({"id": "ana", "moods": ["solo"]})[1])

    def test_character_plus_three_extras(self):
        PICKED.clear()
        self.round()
        self.assertIn(mansion.AUTO_MAX + 1, PICKED)  # with a character: character + 3 extras
        self.assertIn(mansion.AUTO_MAX, PICKED)      # without: 3 extras

    def test_run_renders_and_cleans(self):
        r = self.round()
        self.assertEqual(r["status"], "rate")
        self.assertEqual(r["error"], "")  # a finished round is not reported as cut off by a restart
        self.assertEqual(training.load(r["id"])["error"], "")
        self.assertEqual(r["moods"], ["hardcore"])  # an unknown mood is dropped
        self.assertEqual(r["items"][0]["character"], "")  # an unknown character becomes none
        self.assertEqual(r["items"][1]["character"], "ana")
        self.assertEqual([l["id"] for l in r["items"][1]["loras"]], ["ana", "act1"])  # unknown LoRA dropped
        self.assertTrue((training.DIR / "pics" / r["items"][2]["file"]).is_file())

    def test_ratings_given_while_rendering_survive(self):
        r = training.new_round({"n": 3})
        def render(prompt, loras, seed, w=1024, h=1024):
            if prompt == "scene 1":  # the user rates picture 0 while picture 1 renders
                training.rate({"id": r["id"], "i": 0, "score": 8, "chips": ["hands"], "comment": "nice"})
            return self.render_ok(prompt, loras, seed)
        out = training.run(r["id"], self.brain(3), render)
        self.assertEqual((out["items"][0]["score"], out["items"][0]["chips"], out["items"][0]["comment"]), (8, ["hands"], "nice"))
        self.assertEqual(training.load(r["id"])["items"][0]["score"], 8)
        self.assertEqual(out["status"], "rate")

    def test_a_fifth_of_every_round_has_no_character(self):
        all_ana = lambda msg, system, schema: {"prompts": [{"prompt": f"scene {i}", "character": "ana", "probe": "", "loras": []} for i in range(10)]}
        r = training.new_round({"n": 10})
        out = training.run(r["id"], all_ana, self.render_ok)
        self.assertEqual([it["character"] for it in out["items"]], ["ana"] * 8 + ["", ""])
        self.assertEqual(out["items"][9]["loras"], [])  # the character LoRA went with it
        self.assertIn("Exactly 2 of them have NO character", training.brief([], 10)[1])
        mixed = lambda msg, system, schema: {"prompts": [{"prompt": f"s{i}", "character": "" if i < 4 else "ana", "probe": "", "loras": []} for i in range(10)]}
        r = training.new_round({"n": 10})
        out = training.run(r["id"], mixed, self.render_ok)
        self.assertEqual(sum(1 for it in out["items"] if not it["character"]), 4)  # more than a fifth is left alone

    def test_one_failed_render_does_not_end_the_round(self):
        def render(prompt, loras, seed, w=1024, h=1024):
            if prompt == "scene 1":
                raise RuntimeError("worker died")
            return self.render_ok(prompt, loras, seed)
        r = self.round(render=render)
        self.assertEqual(r["status"], "rate")
        self.assertIn("worker died", r["items"][1]["error"])
        self.assertIsNone(r["items"][1]["file"])

    def test_brain_failure_is_an_error_round(self):
        r = training.new_round({"n": 2})
        out = training.run(r["id"], lambda *a: {"prompts": []}, self.render_ok)
        self.assertEqual(out["status"], "error")
        self.assertFalse(training.RUNNING)

    def test_second_round_blocked_while_one_runs(self):
        training.new_round({"n": 2})
        with self.assertRaises(ValueError):
            training.new_round({"n": 2})

    def test_round_cut_by_restart_opens_for_rating(self):
        r = training.new_round({"n": 2})
        training.RUNNING.clear()  # the server restarted
        self.assertEqual(training.load(r["id"])["status"], "error")  # no picture yet
        r = self.round()
        r["status"] = "rendering"
        training._save(r)
        self.assertEqual(training.load(r["id"])["status"], "rate")

    def test_probe_is_spent_when_used(self):
        training._save_state({"probes": [{"hypothesis": "H1", "instruction": "do x"}, {"hypothesis": "H2", "instruction": "do y"}]})
        r = self.round(probe="H1")
        self.assertEqual(r["items"][0]["probe"], "H1")
        self.assertEqual([p["hypothesis"] for p in training.state()["probes"]], ["H2"])


class StyleTest(Base):
    """A style-locked round (the user, 2026-12-14): one style LoRA on every picture, the brain's own style picks dropped."""
    STYLES = [{"id": "lenovo", "name": "Lenovo", "strength": 2.0, "picture": True}]

    def test_style_on_every_picture_and_brain_style_dropped(self):
        got = []
        cat = lambda i: {"id": i, "category": {"ana": "character", "act1": "act", "look1": "style"}[i]} if i in ("ana", "act1", "look1") else None
        with mock.patch.object(training, "styles", lambda: self.STYLES), mock.patch.object(training.lora_library, "get", cat):
            r = training.new_round({"moods": ["hardcore"], "n": 3, "style": "lenovo"})
            self.assertEqual(r["style"], {"id": "lenovo", "name": "Lenovo", "strength": 2.0, "forced": True})
            items = [{"id": "ana", "name": "Ana", "strength": 1.0}, {"id": "look1", "name": "Look", "strength": 1.0}]
            with mock.patch.object(training, "clean", lambda out, n, fmts=None: [{"prompt": f"p{i}", "character": "ana", "loras": list(items), "probe": "",
                                                                                   "format": "square", "width": 8, "height": 8} for i in range(n)]):
                out = training.run(r["id"], self.brain(3), lambda p, l, s, w, h: got.append(l) or self.render_ok(p, l, s))
        self.assertEqual(len(got), 3)
        for l in got:
            self.assertEqual([x["id"] for x in l], ["ana", "lenovo"])  # look1 (the brain's style) gone, the round's style last
            self.assertTrue(l[-1]["forced"])
        self.assertEqual(training.rounds()[0]["style"]["id"], "lenovo")
        self.assertEqual(out["status"], "rate")

    def test_no_style_leaves_picks_alone(self):
        r = self.round(2)
        self.assertIsNone(r["style"])
        self.assertTrue(all(not any(l.get("forced") for l in it["loras"]) for it in r["items"]))

    def test_unknown_style_refused(self):
        with mock.patch.object(training, "styles", lambda: self.STYLES):
            with self.assertRaises(ValueError):
                training.new_round({"moods": [], "n": 2, "style": "titjob"})
        self.assertEqual(training.RUNNING, set())


class RateTest(Base):
    def test_rate_validates_and_drops_unknown_chips(self):
        r = self.round()
        with self.assertRaises(ValueError):
            training.rate({"id": r["id"], "i": 0, "score": 11})
        with self.assertRaises(ValueError):
            training.rate({"id": r["id"], "i": 9, "score": 5})
        r = training.rate({"id": r["id"], "i": 0, "score": 7, "chips": ["hands", "bogus"], "comment": "x"})
        self.assertEqual((r["items"][0]["score"], r["items"][0]["chips"]), (7, ["hands"]))
        r = training.rate({"id": r["id"], "chips": ["samey"], "comment": "seen it"})
        self.assertEqual((r["round_chips"], r["round_comment"]), (["samey"], "seen it"))

    def test_finish_blocks_until_all_rated_then_logs(self):
        r = self.round()
        training.rate({"id": r["id"], "i": 0, "score": 3})
        with self.assertRaises(ValueError):
            training.finish(r["id"])
        training.rate({"id": r["id"], "i": 1, "skip": True})
        training.rate({"id": r["id"], "i": 2, "score": 9, "chips": ["idea"]})
        r = training.finish(r["id"])
        self.assertEqual(r["status"], "coaching")
        rows = training.log_rows()
        self.assertEqual([x["score"] for x in rows], [3, 9])  # the skipped one is not logged
        self.assertEqual(rows[1]["version"], 1)
        self.assertIsNotNone(rows[1]["seed"])
        self.assertEqual(training.version_scores(), [{"version": 1, "n": 2, "avg": 6.0}])


class MansionTest(Base):
    def test_add_to_mansion_copies_a_character_picture(self):
        r = self.round()
        calls = []
        with mock.patch.object(training.lora_library, "get", lambda i: {"id": i, "category": "character", "link_key": "mansion-mely"} if i == "ana" else None), \
             mock.patch.object(training.mansion, "get", lambda cid: {"id": cid, "name": "Mely"}), \
             mock.patch.object(training.mansion, "adopt_file", lambda c, src, h, name, source: calls.append((c["id"], src, h, name, source)) or {"added": True}):
            self.assertEqual(training.load(r["id"])["items"][1]["mansion_char"], "mely")
            out = training.to_mansion({"id": r["id"], "i": 1})
            self.assertTrue(out["added"] and out["round"]["items"][1]["mansion"])
            cid, src, h, name, source = calls[0]
            self.assertEqual((cid, source, name), ("mely", "training", f"training/{r['items'][1]['file']}"))
            self.assertTrue(src.is_file())
            self.assertEqual(h["prompt"], "scene 1")
            with self.assertRaises(ValueError):  # picture 0 has no character
                training.to_mansion({"id": r["id"], "i": 0})

    def test_no_mansion_button_without_a_mansion_character(self):
        r = self.round()
        self.assertEqual(training.load(r["id"])["items"][1]["mansion_char"], "")  # ana has no Mansion link
        with self.assertRaises(ValueError):
            training.to_mansion({"id": r["id"], "i": 1})


class LookTest(Base):
    def test_coach_looks_at_bad_and_best_pictures_only(self):
        r = self.round(n=7)
        for i, (score, chips) in enumerate([(2, []), (6, ["limbs"]), (7, []), (9, []), (10, []), (5, ["idea"]), (None, [])]):
            training.rate({"id": r["id"], "i": i, "score": score, "chips": chips, "skip": score is None})
        r = training.load(r["id"])
        self.assertEqual(training.look_at(r), [0, 1, 4, 3])  # worst first, then the 10 and the 9; a 7, a 5 with only a good chip and a skip stay out
        training.finish(r["id"])
        got = {}
        answer = {"summary": "", "confidence": "low", "edits": [], "lora_suspects": [], "probes": [], "overused": [], "creativity": ""}
        training.coach(r["id"], lambda msg, system, schema, pics: got.update(msg=msg, pics=pics) or answer)
        self.assertEqual(sorted(got["pics"]), sorted(training.look_name(r["id"], i) for i in (0, 1, 3, 4)))
        self.assertTrue(all(p.is_file() for p in got["pics"].values()))
        self.assertIn(f"#1 = {training.look_name(r['id'], 1)}", got["msg"])

    def test_at_most_six_pictures_bad_ones_first(self):
        r = self.round(n=10)
        for i in range(10):
            training.rate({"id": r["id"], "i": i, "score": 10 if i >= 7 else i % 4})
        seen = training.look_at(training.load(r["id"]))
        self.assertEqual(len(seen), 6)
        self.assertEqual(sum(1 for i in seen if i >= 7), 2)  # two of the three 10s


class CoachTest(Base):
    def coached(self, edits):
        r = self.round()
        self.rate_all(r)
        training.finish(r["id"])
        answer = {"summary": "legs", "confidence": "medium", "edits": edits, "lora_suspects": [{"id": "act1", "problem": "legs", "evidence": "3/3"}],
                  "probes": [{"hypothesis": "H", "instruction": "I"}], "overused": ["rooftop"], "creativity": ""}
        self.seen = {}
        return training.coach(r["id"], lambda msg, system, schema, pics: self.seen.update(pics=pics, msg=msg) or answer)

    def test_pictures_go_when_the_next_round_starts(self):
        r = self.coached([])
        pics = training.DIR / "pics" / r["id"]
        self.assertTrue(any(pics.iterdir()))
        training.new_round({"moods": [], "n": 3})
        self.assertFalse(pics.exists())
        old = training.load(r["id"])
        self.assertTrue(old["cleared"])
        self.assertEqual(old["items"][0]["score"], 6)  # ratings stay
        self.assertEqual(training.mood_scores()[0]["mood"], "hardcore")
        self.assertEqual(training.mood_scores()[0]["versions"][0]["avg"], 6.0)

    def test_dice_rolls_five_without_contradictions_and_prefers_new_moods(self):
        for _ in range(200):
            m = set(training.dice()["moods"])
            self.assertEqual(len(m), 5)
            self.assertFalse(any(c <= m for c in training.CONFLICTS))
        rows = [{"score": 5, "moods": ["trippy"], "version": 1}] * 200
        with mock.patch.object(training, "log_rows", lambda: rows):
            hits = sum("trippy" in training.dice()["moods"] for _ in range(300))
        self.assertLess(hits, 60)  # 200 rated pictures: rarely rolled

    def test_formats_spread_reach_brain_and_render(self):
        sizes = []
        r = training.new_round({"moods": [], "n": 6})
        self.assertEqual(sorted(r["formats"]), ["portrait", "portrait", "square", "square", "wide", "wide"])
        seen = {}
        brain = lambda msg, system, schema: seen.update(msg=msg) or self.brain(6)(msg, system, schema)
        r = training.run(r["id"], brain, lambda p, l, s, w, h: sizes.append((w, h)) or self.render_ok(p, l, s))
        self.assertIn("prompt 1: " + training.FORMAT_LABEL[r["formats"][0]], seen["msg"])
        self.assertEqual(sizes, [training.FORMATS[f] for f in r["formats"]])
        self.assertEqual([it["format"] for it in r["items"]], r["formats"])
        self.assertEqual((r["items"][0]["width"], r["items"][0]["height"]), training.FORMATS[r["formats"][0]])

    def test_mood_probe_waits_for_its_mood_and_is_shown_to_the_coach(self):
        st = training.state()
        st["probes"] = [{"hypothesis": "wings", "instruction": "wing roots", "mood": "fantasy"}, {"hypothesis": "legs", "instruction": "one clause", "mood": "any"}]
        training._save_state(st)
        plain = training.brief(["hardcore"], 10)[1]
        self.assertIn("legs", plain.split("PROBES")[1]); self.assertNotIn("wings", plain.split("PROBES")[1])
        self.assertIn("wings", training.brief(["fantasy"], 10)[1].split("PROBES")[1])
        r = self.round(); self.rate_all(r); training.finish(r["id"])
        self.assertIn("WAITING", training.coach_brief(r["id"]))
        self.assertIn("[fantasy] wings", training.coach_brief(r["id"]))
        clean = training.coach_clean({"probes": [{"hypothesis": "h", "instruction": "i", "mood": "nonsense"}]})
        self.assertEqual(clean["probes"][0]["mood"], "any")

    def test_wet_counts_as_wet_and_dirty_and_solo_never_with_couple(self):
        rows = [{"score": 7, "moods": ["wet", "dirty"], "version": 1}, {"score": 5, "moods": ["wet"], "version": 1}]
        with mock.patch.object(training, "log_rows", lambda: rows):
            m = {x["mood"]: x for x in training.mood_scores()}
        self.assertEqual((m["dirty"]["n"], m["dirty"]["avg"]), (2, 6.0))
        self.assertNotIn("wet", m)
        self.assertEqual(training.new_round({"moods": ["wet"], "n": 3})["moods"], ["dirty"])
        for _ in range(200):
            self.assertFalse({"solo", "couple"} <= set(training.dice()["moods"]))

    def test_tidy_is_asked_for_over_the_limit(self):
        r = self.round()
        self.rate_all(r)
        training.finish(r["id"])
        self.assertNotIn("OVER THE LIMIT", training.coach_brief(r["id"]))
        with mock.patch.object(training, "GUIDE_SOFT", 10):
            self.assertIn("OVER THE LIMIT", training.coach_brief(r["id"]))
            self.assertTrue(training.overview()["guide_size"]["over"])

    def test_coach_marks_unfit_edits_and_stores_probes(self):
        r = self.coached([{"find": "Rule two: hands render clean on a surface.", "replace": "Rule two: hands render clean on a surface. Rule three: legs.", "why": "legs"},
                          {"find": "not in the guide", "replace": "x", "why": "bad"}])
        self.assertEqual(r["status"], "coached")
        self.assertEqual([e["status"] for e in r["coach"]["edits"]], ["open", "invalid"])
        self.assertEqual(training.state()["probes"], [{"hypothesis": "H", "instruction": "I", "mood": "any"}])
        self.assertEqual(training.state()["overused"], ["rooftop"])

    def test_accept_writes_a_new_version_everyone_reads(self):
        r = self.coached([{"find": "Rule two: hands render clean on a surface.", "replace": "Rule two: hands render clean on a surface. Rule three: legs one clause each.", "why": "legs"}])
        r = training.decide({"id": r["id"], "k": 0, "accept": True, "comment": "good"})
        self.assertEqual(r["coach"]["edits"][0]["status"], "accepted")
        self.assertEqual(prompt_guide.version(), 2)
        self.assertIn("Rule three: legs", prompt_guide.guide())
        self.assertIn("Rule one", (prompt_guide.HISTORY / "v1.md").read_text(encoding="utf-8"))
        self.assertIn("Rule three: legs", prompt_guide.check_system())  # the checker
        with mock.patch.object(mansion, "get", lambda i: {"name": "Ana", "example": ""}):
            self.assertIn("Rule three: legs", mansion.auto_brief({"id": "ana"})[0])  # Mansion Auto Mode (Grill #5)
        with self.assertRaises(ValueError):  # decided once only
            training.decide({"id": r["id"], "k": 0, "accept": False})

    def test_mood_note_reaches_only_its_mood(self):
        prompt_guide.save(prompt_guide.full() + "\n\n## Mood notes\n### fantasy\n(no notes yet)\n### hardcore\n(no notes yet)")
        r = self.coached([{"find": "### fantasy\n(no notes yet)", "replace": "### fantasy\nWings attach at the shoulder blades.", "why": "wings"}])
        training.decide({"id": r["id"], "k": 0, "accept": True})
        self.assertNotIn("Wings attach", prompt_guide.guide())  # not in the general rules
        self.assertNotIn("Wings attach", training.brief(["hardcore"], 3)[1])
        self.assertIn("Wings attach", training.brief(["fantasy"], 3)[1])
        self.assertIn("Wings attach", training.coach_brief(r["id"]))  # the coach sees the whole file
        self.assertEqual(prompt_guide.mood_notes("hardcore"), "")
        with mock.patch.object(mansion, "get", lambda i: {"name": "Ana", "example": ""}):
            self.assertIn("Wings attach", mansion.auto_brief({"id": "ana", "moods": ["fantasy"]})[1])
            self.assertNotIn("Wings attach", str(mansion.auto_brief({"id": "ana", "moods": ["trippy"]})))

    def test_gallery_add_copies_and_blocks_twice(self):
        r = self.round(3)
        kept = []
        with mock.patch.object(training.dreamforge, "keep", lambda role, prompt, f, seed, sec, ghost, picks=None: kept.append((prompt, Path(f).is_file(), picks))):
            training.to_gallery({"id": r["id"], "i": 0})
            with self.assertRaises(ValueError):
                training.to_gallery({"id": r["id"], "i": 0})
        self.assertEqual(kept[0][:2], ("scene 0", True))
        self.assertTrue(training.load(r["id"])["items"][0]["gallery"])
        self.assertTrue(training.pic_path(training.load(r["id"])["items"][0]["file"]).is_file())  # the training copy stays

    def test_hyperlike_logs_the_recipe_once(self):
        import hyperlike
        r = self.round(3)
        with mock.patch.object(hyperlike, "FILE", self.tmp / "hl.jsonl"), mock.patch.object(hyperlike, "PICS", self.tmp / "hl"):
            self.assertTrue(hyperlike.add({"source": "training", "id": r["id"], "i": 1})["added"])
            self.assertFalse(hyperlike.add({"source": "training", "id": r["id"], "i": 1})["added"])
            row = hyperlike.rows()[0]
            self.assertEqual((row["prompt"], row["moods"], "act1" in [l["id"] for l in row["loras"]]), ("scene 1", ["hardcore"], True))
            self.assertIn("seed", row)
            self.assertTrue((self.tmp / row["image"].replace("hyperlike/", "hl/")).is_file())
            self.assertTrue(row["image"].startswith("hyperlike/" + row["id"]))
            g = [{"file": "a.png", "prompt": "p", "loras": [{"id": "x"}], "seed": 7, "width": 896}]
            with mock.patch.object(hyperlike.mansion, "gallery", lambda cid: g), mock.patch.object(hyperlike.mansion, "folder", lambda cid: self.tmp / "nowhere"):
                hyperlike.add({"source": "mansion", "id": "ana", "file": "a.png", "moods": ["wet"]})
                with self.assertRaises(ValueError):
                    hyperlike.add({"source": "mansion", "id": "ana", "file": "gone.png"})
            self.assertEqual((hyperlike.rows()[1]["seed"], hyperlike.rows()[1]["moods"]), (7, ["wet"]))

    def test_reject_keeps_guide_and_feeds_the_comment_back(self):
        r = self.coached([{"find": "Rule one: order is emphasis.", "replace": "Rule one: whatever.", "why": "simplify"}])
        training.decide({"id": r["id"], "k": 0, "accept": False, "comment": "order matters, keep it"})
        self.assertEqual(prompt_guide.version(), 1)
        self.assertIn("Rule one: order is emphasis.", prompt_guide.guide())
        self.assertIn("REJECTED: simplify | user's comment: order matters, keep it", training.coach_brief(r["id"]))

    def test_accept_fails_when_the_guide_moved_on(self):
        r = self.coached([{"find": "Rule one: order is emphasis.", "replace": "Rule one: changed.", "why": "a"}])
        prompt_guide.save(GUIDE.replace("Rule one: order is emphasis.", "Rule one: edited by hand."))
        with self.assertRaises(ValueError):
            training.decide({"id": r["id"], "k": 0, "accept": True})
        self.assertEqual(training.load(r["id"])["coach"]["edits"][0]["status"], "invalid")

    def test_rollback_restores_as_new_version(self):
        prompt_guide.save(GUIDE + "\nRule nine.")
        self.assertEqual(training.rollback({"version": 1}), {"version": 3})
        self.assertNotIn("Rule nine", prompt_guide.guide())
        with self.assertRaises(ValueError):
            training.rollback({"version": 42})

    def test_coach_failure_keeps_round_open_for_retry(self):
        r = self.round()
        self.rate_all(r)
        training.finish(r["id"])
        def boom(*a):
            raise RuntimeError("cli down")
        r = training.coach(r["id"], boom)
        self.assertEqual(r["status"], "coaching")
        self.assertIn("cli down", r["error"])

    def test_guide_save_refuses_an_empty_guide(self):
        with self.assertRaises(ValueError):
            prompt_guide.save("tiny")


if __name__ == "__main__":
    unittest.main()
