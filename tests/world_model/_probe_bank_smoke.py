"""Contracts for GOV-029 IP-3 / GOV-030 step 0.5: the fixed probe bank (world_model/probe_bank.py, tools/probe_bank.py).

A fixed set of windows recorded once from ANOTHER run's kept replay, scored each segment with fresh_both_ways, so the
world model's error is read on the same held-out data at every age (ASS-033 A-03).

Contracts (CPU, a real ReplayBuffer.save directory and the real WorldModel at a small size):
  A  RECORD: windows of the asked length from a real save; none holds a restart row; the same seed picks the same windows,
     another seed others; uint8 observations are scaled to [0, 1]; the tool writes a loadable file.
  B  SCORING IS MEASUREMENT: two scorings give identical numbers; the global random stream, every parameter and the
     optimiser state are unchanged by scoring.
  C  THE INSTRUMENT MOVES (falsifier for a reading that cannot change): after training on data of the same kind (not the
     bank), the bank's roll error falls.
  D  WIRING (source): the loop loads world_model.probe_bank, prints infra/probe_bank, and never adds the bank to the replay;
     configs/universal.yaml has probe_bank: null.

Run:
    PYTHONPATH=. python tests/world_model/_probe_bank_smoke.py
"""
import copy
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
import torch  # noqa: E402

from developmental_ai.world_model import probe_bank as PB  # noqa: E402
from developmental_ai.world_model.replay_buffer import ReplayBuffer  # noqa: E402
from tools import rssm_size_experiment as X  # noqa: E402

FAILS = []
DEV = torch.device("cpu")
T = 6


def check(tag, ok, msg):
    print(f"  {tag}: {'PASS' if ok else 'FAIL'}  {msg}")
    if not ok:
        FAILS.append(tag)


def scene(n, seed):
    r = np.random.default_rng(seed)
    obs = np.full((n, 3, 32, 32), 0.25, np.float32)
    for t in range(n):
        x = (t * 2 + seed) % 24
        obs[t, :, 10:18, x:x + 8] = 0.9
    return obs + 0.01 * r.random(obs.shape).astype(np.float32)


def main() -> int:
    print("[probe-bank] GOV-029 IP-3")
    td = tempfile.mkdtemp(prefix="probe_bank_smoke_")
    # ---- A: a real save from "another run"
    other = scene(160, seed=7)
    rb = ReplayBuffer(capacity=400, obs_dim=3 * 32 * 32, action_dim=X.ACTION_DIM)
    for t in range(160):
        rb.add(other[t].reshape(-1), t % 4, 0.0, t % 40 == 39, restart=(t == 80)) if "restart" in rb.add.__code__.co_varnames \
            else rb.add(other[t].reshape(-1), t % 4, 0.0, t % 40 == 39)
    d = os.path.join(td, "stream_0")
    rb.save(d)
    b1, b2, b3 = PB.record(d, 16, T, seed=0), PB.record(d, 16, T, seed=0), PB.record(d, 16, T, seed=1)
    rst = np.load(os.path.join(d, "restarts.npy"))
    no_restart = all(not np.any(rst[s + 1:s + T] > 0.5) for s in b1["starts"])
    out = os.path.join(td, "bank.npz")
    rc = subprocess.call([sys.executable, os.path.join(ROOT, "tools", "probe_bank.py"), "record", "--replay", d, "--windows", "16",
                          "--seq", str(T), "--out", out], stdout=subprocess.DEVNULL)
    bank = PB.load(out)
    check("A", b1["observations"].shape == (16, T, 3 * 32 * 32) and no_restart and np.array_equal(b1["starts"], b2["starts"])
          and not np.array_equal(b1["starts"], b3["starts"]) and float(b1["observations"].max()) <= 1.0 and rc == 0
          and tuple(bank["observations"].shape) == (16, T, 3 * 32 * 32),
          "shape %s, no restart inside %s, seeded %s, tool rc %d" % (b1["observations"].shape, no_restart,
                                                                     np.array_equal(b1["starts"], b2["starts"]), rc))
    # ---- B
    m, _, _ = X.build("tiny", 32, DEV, seed=0)
    o, a, r, c = X.make_batch((scene(120, seed=3) * 255).astype(np.uint8), np.zeros(120, np.int64), np.array([0, 50]), T, DEV)
    m.train_step(o, a, r, c)                                   # the optimiser has state to compare
    params = {k: v.detach().clone() for k, v in m.state_dict().items()}
    opt = copy.deepcopy(m.optimizer.state_dict())
    torch.manual_seed(123)
    s1 = PB.score(m, bank)
    after = float(torch.rand(1))
    torch.manual_seed(123)
    s2 = PB.score(m, bank)
    torch.manual_seed(123)
    ref = float(torch.rand(1))
    same_params = all(torch.equal(params[k], v) for k, v in m.state_dict().items())
    o1, o2 = opt["state"], m.optimizer.state_dict()["state"]
    same_opt = all(torch.equal(o1[i][k], o2[i][k]) for i in o1 for k in o1[i] if torch.is_tensor(o1[i][k]))
    check("B", s1 == s2 and after == ref and same_params and same_opt,
          "repeatable %s; RNG untouched %s; params %s; optimiser %s" % (s1 == s2, after == ref, same_params, same_opt))
    # ---- C
    before = s1["roll"]
    data = (scene(200, seed=11) * 255).astype(np.uint8)
    torch.manual_seed(1)
    for step in range(60):
        bo, ba, br, bc = X.make_batch(data, np.zeros(200, np.int64), np.array([(step * 7) % 180, (step * 11 + 60) % 180]), T, DEV)
        m.train_step(bo, ba, br, bc)
    later = PB.score(m, bank)["roll"]
    check("C", later < before, "bank roll error %.5f -> %.5f after 60 steps on other data of the same kind" % (before, later))
    # ---- D
    loop = open(os.path.join(ROOT, "developmental_ai", "core", "developmental_loop.py")).read()
    import yaml
    cfg = yaml.safe_load(open(os.path.join(ROOT, "configs", "universal.yaml")))
    never_added = "add(self._probe_bank" not in loop and "_probe_bank[" not in loop.replace('_probe_bank["', "")
    check("D", 'wm_cfg.get("probe_bank")' in loop and "infra/probe_bank:" in loop and never_added
          and cfg["world_model"]["probe_bank"] is None, "loaded, printed, never added; universal.yaml probe_bank: null")
    print(f"[probe-bank] {'ALL PASS' if not FAILS else str(len(FAILS)) + ' FAIL'}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
