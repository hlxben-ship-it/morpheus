# Loads the speed-night-4 modules exactly like the warm worker, without demanding that they are used.
import sol_hip, h3_decoder  # noqa: F401
after.append(lambda: print("## new_stack: sol_hip on =", sol_hip.STATE["on"], flush=True))
