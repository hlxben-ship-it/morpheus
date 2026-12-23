"""engine/wsl/sol_hip.py, h3_decoder.py, gguf_triton.py: when the faster paths step aside (WanGP, torch and the GPU are stubbed, the numbers are
checked on the card by bench/h3night4/modchk.py, memochk.py and decblk.py): python -m unittest engine.test_h3_hip (Morpheus root)."""
import importlib, os, sys, types, unittest
from pathlib import Path
from unittest import mock

WSL = str(Path(__file__).parent / "wsl")


class Tensor:
    """What the routing looks at: shape, dtype, strides."""
    def __init__(self, rows=36829, batch=1, dtype="bf16"): self.shape, self.dtype = (batch, rows, 56, 128), dtype
    def stride(self, i): return 1
    def __getitem__(self, k): return self


def fake_torch():
    t = types.ModuleType("torch"); t.bfloat16, t.Tensor = "bf16", Tensor
    t.cuda = types.SimpleNamespace(OutOfMemoryError=type("OutOfMemoryError", (RuntimeError,), {}))
    return t


class Base(unittest.TestCase):
    def load(self, name, mods, env=None):
        for p in (mock.patch.dict(sys.modules, mods), mock.patch.dict(os.environ, env or {}), mock.patch.object(sys, "path", [WSL] + sys.path)):
            p.start(); self.addCleanup(p.stop)
        for n in (name, "hip_kernels"): sys.modules.pop(n, None); self.addCleanup(sys.modules.pop, n, None)
        return importlib.import_module(name)


class SolHip(Base):
    def setUp(self):
        self.torch = fake_torch(); self.sol = types.ModuleType("shared.sol_attn"); self.sol.sol_attn = lambda q, k, v, **kw: "triton"
        self.sol.interface = types.SimpleNamespace(_sink_block_range=lambda rows, start, tokens: (0, 0))
        shared = types.ModuleType("shared"); shared.sol_attn = self.sol
        self.kernel = types.ModuleType("sol_kernel"); self.kernel._usable = lambda q, v: True
        self.mods = {"torch": self.torch, "shared": shared, "shared.sol_attn": self.sol, "sol_kernel": self.kernel}

    def call(self, on=True, attention=None, env=None, **kw):
        m = self.load("sol_hip", self.mods, env); m.STATE["on"] = on; m.attention = attention or (lambda *a, **k: "hip"); self.m = m
        q = kw.pop("q", None) or Tensor()
        return self.sol.sol_attn(q, q, q, **{"int8_qk": True, "tau": 1.3, **kw})

    def test_takes_over_the_h3_call(self): self.assertEqual(self.call(), "hip")
    def test_switch_off(self): self.assertEqual(self.call(on=None, env={"MORPHEUS_SOL_HIP": "0"}), "triton")

    def test_everything_else_stays_with_triton(self):
        for kw in ({"int8_qk": False}, {"int8_pv": True}, {"query_start": 64}, {"thresh_type": "max"}, {"q": Tensor(batch=2)}, {"q": Tensor(dtype="f16")}):
            with self.subTest(str(list(kw))): self.assertEqual(self.call(**kw), "triton")

    def test_an_error_switches_it_off_for_good(self):
        calls = []
        def broken(*a, **k): calls.append(1); raise RuntimeError("HIP error 1")
        with mock.patch("sys.stderr"): self.assertEqual(self.call(attention=broken), "triton")
        self.assertIs(self.m.STATE["on"], False); q = Tensor()
        self.assertEqual(self.sol.sol_attn(q, q, q, int8_qk=True), "triton"); self.assertEqual(len(calls), 1)

    def test_out_of_memory_is_not_hidden(self):
        def oom(*a, **k): raise self.torch.cuda.OutOfMemoryError("full")
        with self.assertRaises(self.torch.cuda.OutOfMemoryError): self.call(attention=oom)
        self.assertIs(self.m.STATE["on"], True)


class GgufMemo(Base):
    def setUp(self):
        torch = fake_torch(); torch.compiler = types.SimpleNamespace(is_compiling=lambda: False)
        tl = types.ModuleType("triton.language"); tl.constexpr = int; triton = types.ModuleType("triton"); triton.jit = lambda f: f; triton.language = tl
        self.unpacked = unpacked = []
        class Weight:
            def __init__(self, address): self._data = types.SimpleNamespace(is_cuda=True, data_ptr=lambda: address, numel=lambda: 10); self._tensor_type, self._tensor_shape = "Q6_K", (2, 5)
            def dequantize(self, dtype=None, device=None): unpacked.append(1); return object()
        self.Weight = Weight; G = types.ModuleType("shared.qtypes.gguf"); G._gguf_dequantize_tensor = None; G.GGUFWeightTensor = Weight
        self.ops = types.ModuleType("shared.kernels.ops"); self.ops.mlp = lambda slices, w, dtype: [w.dequantize(dtype=dtype, device="cuda") for _ in range(slices)]
        s, q, k = (types.ModuleType(n) for n in ("shared", "shared.qtypes", "shared.kernels")); s.qtypes, s.kernels, q.gguf, k.ops = q, k, G, self.ops
        self.mods = {"torch": torch, "triton": triton, "triton.language": tl, "shared": s, "shared.qtypes": q, "shared.kernels": k, "shared.qtypes.gguf": G, "shared.kernels.ops": self.ops}

    def test_one_unpack_per_mlp_call(self):
        m = self.load("gguf_triton", self.mods); w = self.Weight(1)
        self.assertEqual(len(set(map(id, self.ops.mlp(16, w, "bf16")))), 1); self.assertEqual(len(self.unpacked), 1); self.assertIsNone(m._memo)
        self.ops.mlp(16, w, "bf16"); self.assertEqual(len(self.unpacked), 2)          # nothing is kept between calls

    def test_dora_gets_its_own_tensor(self):   # MMGP writes into what dequantize() without a dtype returns
        self.load("gguf_triton", self.mods); r = self.ops.mlp(4, self.Weight(1), None); self.assertEqual(len(set(map(id, r))), 4)

    def test_freed_after_an_error(self):
        plain = self.ops.mlp
        def fail(*a): raise ValueError
        self.ops.mlp = fail; m = self.load("gguf_triton", self.mods)
        with self.assertRaises(ValueError): self.ops.mlp(1)
        self.assertIsNone(m._memo); self.ops.mlp = plain

    def test_switch_off(self):
        self.load("gguf_triton", self.mods, {"MORPHEUS_GGUF_MEMO": "0"}); self.ops.mlp(16, self.Weight(1), "bf16"); self.assertEqual(len(self.unpacked), 16)


if __name__ == "__main__": unittest.main()
