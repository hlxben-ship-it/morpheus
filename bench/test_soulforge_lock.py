"""Soulforge lock (seed soulforge_lock): refuses render/edit, keeps the read-only paths."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import server  # noqa: E402
import soulforge  # noqa: E402

H = next(v for k, v in vars(server).items() if isinstance(v, type) and hasattr(v, "soul_new"))


class Lock(unittest.TestCase):
    def setUp(self):
        self.was = soulforge.FROZEN

    def tearDown(self):
        soulforge.FROZEN = self.was

    def test_blocks_new_and_chat_when_frozen(self):
        soulforge.FROZEN = True
        for call, req in ((H.soul_new, {"description": "a fox"}), (H.soul_chat, {"agent": "glia", "message": "hi"})):
            with self.assertRaises(ValueError) as cm:
                call(None, req)
            self.assertIn("frozen", str(cm.exception))

    def test_lifted_switch_passes_the_guard(self):
        soulforge.FROZEN = False
        soulforge.guard()  # no raise
        with self.assertRaises(ValueError) as cm:  # now fails on its own validation, not the lock
            H.soul_new(None, {"description": ""})
        self.assertNotIn("frozen", str(cm.exception))

    def test_read_only_paths_survive(self):
        soulforge.FROZEN = True
        self.assertIsInstance(soulforge.agents(), list)
        server.host()  # Dreamforge's host still resolves


if __name__ == "__main__":
    unittest.main()
