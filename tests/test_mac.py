"""CSMA/CA contention of the distributed schemes and the conventional cooperative baseline.

    python -I tests/test_mac.py
"""
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from adeco.sim.detector_model import load_detectors
from adeco.sim.simulator import SCHEMES, SimConfig, Simulator

dets = load_detectors(ROOT / "results" / "detectors" / "synth_rayleigh", 0.1)
run = lambda name, seed=1, **kw: Simulator(SimConfig(duration_s=10, **kw), SCHEMES[name](), seed, dets).run()  # noqa: E731

one = run("Non-cooperative", n_su=1, load_pps=25)
assert one["su_collisions"] == 0, "a single SU cannot collide with other SUs"
csma, aloha = run("Non-cooperative"), run("Non-cooperative", cw=1)  # cw = 1: every contender transmits (old model)
assert csma["su_collisions"] < 0.25 * aloha["su_collisions"] and csma["pdr"] > aloha["pdr"]
a, b = run("Cooperative CV"), run("Cooperative CV", cw=1)
assert a == b and a["su_collisions"] == 0, "the fusion centre allocates channels, so cw must not matter"
print("non-cooperative PDR with/without CSMA:", round(csma["pdr"], 3), round(aloha["pdr"], 3),
      "| cooperative CV:", {k: round(a[k], 4) for k in ("pd", "pfa", "pdr", "power_net_mw", "pu_interference")})
print("OK")
