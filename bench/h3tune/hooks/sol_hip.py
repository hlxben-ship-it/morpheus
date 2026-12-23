# The production module (engine/wsl/sol_hip.py), as the warm worker loads it (after sol_kernel). Fails the run when it was not used.
import sol_hip as _sh
def _chk():
    print("## sol_hip used:", _sh.STATE["on"], flush=True)
    if not _sh.STATE["on"]: raise RuntimeError("sol_hip was not used")
after.append(_chk)
