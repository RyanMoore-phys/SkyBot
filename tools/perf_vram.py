"""How much graphics memory one WM2 lesson really needs, how much is only held, and what `wm2.lean` saves and costs (GOV-037 5.7).

Each arm runs alone in its own process, so nothing one arm holds is counted for another; the arms take turns, so a busy card slows them alike.
`need` = the most memory tensors used at once, `held` = the most PyTorch reserved, `process` = what the card reports for the process.

    python tools/perf_vram.py [--batch 4] [--steps 12] [--share 0.2] [--arms plain,lean,record,record+lean]
"""
import argparse
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def lesson(arm: str, batch: int, steps: int, share: float, moments: int = 32) -> dict:
    import numpy as np
    import torch
    from developmental_ai.world_model.wm2 import WM2WorldModel
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda":
        torch.cuda.set_per_process_memory_fraction(share)
    torch.manual_seed(0)
    np.random.seed(0)
    wm = WM2WorldModel(obs_dim=3 * 64 * 64, action_dim=2, image_size=64, proprio_dim=13, record="record" in arm, lean="lean" in arm).to(dev)
    g = torch.Generator().manual_seed(1)
    x = [torch.rand(batch, moments, 3 * 64 * 64, generator=g).to(dev), (torch.rand(batch, moments, 2, generator=g) * 2 - 1).to(dev),
         torch.zeros(batch, moments, device=dev), torch.ones(batch, moments, device=dev)]
    body, ms, loss = torch.zeros(batch, moments, 13, device=dev), [], []
    for _ in range(steps):
        t = time.time()
        loss.append(wm.train_step(*x, proprio=body)["total"])
        ms.append((time.time() - t) * 1000)
    out = {"arm": arm, "batch": batch, "ms": round(float(np.median(ms[2:])), 1), "loss_first": loss[0], "loss_last": loss[-1],
           "weights": round(float(sum(p.detach().double().abs().sum() for p in wm.parameters())), 9)}
    if dev == "cuda":
        pid = [r.split(",") for r in subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"], text=True).splitlines()]
        out.update(need_mb=torch.cuda.max_memory_allocated() >> 20, held_mb=torch.cuda.max_memory_reserved() >> 20,
                   process_mb=next((int(m) for p, m in pid if int(p) == os.getpid()), None))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--share", type=float, default=0.2)
    ap.add_argument("--arms", default="plain,lean,record,record+lean")
    ap.add_argument("--one")
    a = ap.parse_args()
    if a.one:
        print("ROW " + json.dumps(lesson(a.one, a.batch, a.steps, a.share)))
        return 0
    for arm in a.arms.split(","):
        r = subprocess.run([sys.executable, __file__, "--one", arm, "--batch", str(a.batch), "--steps", str(a.steps), "--share", str(a.share)],
                           capture_output=True, text=True)
        row = [x[4:] for x in r.stdout.splitlines() if x.startswith("ROW ")]
        print(row[0] if row else json.dumps({"arm": arm, "failed": r.stderr.strip().splitlines()[-1][:200] if r.stderr.strip() else r.returncode}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
