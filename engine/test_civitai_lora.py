"""tools/civitai_lora.py without the network: link parsing, the API answer, the token's hop, and filing through lora_library.
python -m unittest engine.test_civitai_lora"""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import civitai_lora as cv  # noqa: E402
import lora_library as lib  # noqa: E402
from engine.test_lora_library import KREA_KEYS, fake_lora  # noqa: E402

MODEL = {"id": 77, "name": "Piledriver Pose", "type": "LORA", "tags": ["pose"], "description": "<p>Use <b>0.7</b>.</p><p>Works on Krea.</p>",
         "modelVersions": [{"id": 900, "name": "v2", "baseModel": "Krea 2", "trainedWords": ["p1ledriver", " "], "description": "",
                            "files": [{"name": "p.safetensors", "type": "Model", "sizeKB": 10, "downloadUrl": "https://civitai.com/api/download/models/900"},
                                      {"name": "p.pt", "type": "Model", "downloadUrl": "x"}],
                            "images": [{"url": "https://cdn/x.png", "nsfwLevel": 4, "meta": {"prompt": "p1ledriver, 1girl", "steps": 20, "seed": 5}},
                                       {"url": "https://cdn/v.mp4", "type": "video"}]}]}


class Civitai(unittest.TestCase):
    def test_links(self):
        self.assertEqual(cv.parse_link("https://civitai.com/models/77/piledriver"), ("civitai.com", 77, None))
        self.assertEqual(cv.parse_link("https://civitai.com/models/77?modelVersionId=900"), ("civitai.com", 77, 900))
        self.assertEqual(cv.parse_link("https://civitai.red/models/77/x?modelVersionId=900"), ("civitai.red", 77, 900))
        for bad in ("https://example.com/models/77", "https://civitai.com/images/5", "nonsense"):
            with self.assertRaises(cv.Err):
                cv.parse_link(bad)

    def test_summary(self):
        s = cv.summarize(MODEL, None)
        self.assertEqual((s["version_id"], s["family_guess"], s["trigger_words"]), (900, "krea2", ["p1ledriver"]))
        self.assertEqual(s["description"], "Use 0.7.\nWorks on Krea.")
        self.assertEqual([f["name"] for f in s["files"]], ["p.safetensors"])                    # only .safetensors
        self.assertEqual(len(s["examples"]), 1)                                                   # no videos
        self.assertEqual(s["examples"][0]["meta"], {"prompt": "p1ledriver, 1girl", "steps": 20})  # only the useful keys
        with self.assertRaises(cv.Err):
            cv.summarize({**MODEL, "type": "Checkpoint"}, None)
        with self.assertRaises(cv.Err):
            cv.summarize(MODEL, 5)
        self.assertIsNone(cv.family_of("Some Future Base"))

    def test_token_is_not_handed_to_the_cdn(self):
        seen = []

        class R:
            def __init__(self, code, loc=None, body=b""):
                self.code, self.loc, self.body = code, loc, body

        def fake_open(self, req, timeout=0):
            seen.append((req.full_url, req.get_header("Authorization")))
            if len(seen) == 1:
                import urllib.error
                raise urllib.error.HTTPError(req.full_url, 307, "r", {"Location": "https://cdn.example/f.safetensors"}, None)
            import io
            return io.BytesIO(b"DATA")
        self.assertEqual(cv.summarize(MODEL, None, "civitai.red")["link"], "https://civitai.red/models/77?modelVersionId=900")
        with mock.patch.object(cv, "token", lambda: "SECRET"), mock.patch("urllib.request.OpenerDirector.open", fake_open):
            self.assertEqual(cv.get("https://civitai.com/api/download/models/900"), b"DATA")
        self.assertEqual(seen[0][1], "Bearer SECRET")
        self.assertIsNone(seen[1][1])                                                             # the CDN hop carries no token

    def test_filing_and_nothing_half_filed(self):
        tmp = Path(tempfile.mkdtemp())
        up, libdir = tmp / "up", tmp / "lib"
        up.mkdir()
        fake_lora(tmp / "src.safetensors", KREA_KEYS)
        data = (tmp / "src.safetensors").read_bytes()
        fields = {"name": "Piledriver", "category": "act", "when": "she lies on her shoulders", "strength_min": 0.6, "strength_max": 1.0}
        with mock.patch.object(lib, "DIR", libdir), mock.patch.object(lib, "UPLOADS", up), \
                mock.patch.object(cv, "api", lambda p, host="civitai.com": MODEL), mock.patch.object(cv, "get", lambda url, **k: data):
            e = cv.file_it("https://civitai.com/models/77", fields)
            self.assertEqual((e["family"], e["category"], e["keywords"], e["label"], e["agent"]), ("krea2", "act", "p1ledriver", "Piledriver Pose", False))
            self.assertEqual(e["url"], "https://civitai.com/models/77?modelVersionId=900")
            with self.assertRaisesRegex(ValueError, "already in the library"):                      # block: the same file twice
                cv.file_it("https://civitai.com/models/77", fields)
            self.assertFalse(list(up.iterdir()))                                                      # and the download is cleaned up
            with self.assertRaisesRegex(ValueError, "Pick a category"):                             # block: no category, nothing filed
                cv.file_it("https://civitai.com/models/77", {**fields, "name": "Other", "category": ""})
            self.assertEqual(len(lib.entries()), 1)


if __name__ == "__main__":
    unittest.main()
