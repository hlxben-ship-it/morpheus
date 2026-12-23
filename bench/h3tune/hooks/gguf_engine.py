import sys; sys.path.insert(0, "/mnt/c/dev/morpheus/engine/wsl")
import gguf_triton  # noqa: F401  the production module, with the per-MLP reuse of unpacked weights
