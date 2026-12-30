"""A world model whose architecture record cannot be written (ASS-049 §2, P1): the last pair stays as it was, the new weights are kept beside it, and the next save mends it. The real loop's own save.

FALSIFIER: an RSSM is known by its weights, so it is saved as before."""
import os
import sys
import tempfile

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(ROOT)
sys.path[:0] = [ROOT, os.path.join(ROOT, "tests", "world_model")]
from _pc_loop_smoke import make  # noqa: E402
from developmental_ai.world_model import growth  # noqa: E402
from developmental_ai.world_model.wm2 import WM2WorldModel  # noqa: E402

torch.set_num_threads(2)
real = growth.save_arch


def fails(*a, **k):
    raise OSError("no room")


for kind in ("wm2", "rssm"):
    with tempfile.TemporaryDirectory() as tmp:
        ai = make("rssm", tmp)
        try:
            if kind == "wm2":
                ai.world_model = WM2WorldModel(obs_dim=3 * 64 * 64, action_dim=2, image_size=64, proprio_dim=4)
            at = lambda f: os.path.join(tmp, "logs", "checkpoints", f)
            weights = lambda f: torch.load(at(f), map_location="cpu", weights_only=False)
            same = lambda a, b: all(torch.equal(a[k], b[k]) for k in b)
            ai._save_checkpoint_locked()
            old, record = weights("world_model.pt"), open(at("world_model_arch.json")).read()
            with torch.no_grad():
                next(ai.world_model.parameters()).add_(1.0)
            new = {k: v.clone() for k, v in ai.world_model.state_dict().items()}
            assert not same(old, new)
            growth.save_arch = fails
            ai._whole = {"ckpt": at(""), "saves": os.path.join(tmp, "saves"), "keep": 2}
            if kind == "wm2":
                ai._save_checkpoint(replay=False)
                assert not os.path.exists(ai._whole["saves"]) or not os.listdir(ai._whole["saves"]), "a folder with a missing record was sealed"
            else:
                ai._save_checkpoint_locked()
            ai._whole = None
            assert open(at("world_model_arch.json")).read() == record
            if kind == "wm2":
                assert same(weights("world_model.pt"), old) and same(weights("world_model_without_record.pt"), new)
            else:
                assert same(weights("world_model.pt"), new) and not os.path.exists(at("world_model_without_record.pt"))
            growth.save_arch = real
            ai._save_checkpoint_locked()
            assert same(weights("world_model.pt"), new) and not os.path.exists(at("world_model_without_record.pt"))
            if kind == "wm2":                                     # any part that is not written keeps the folder unsealed; the next whole one is sealed
                ai._whole = {"ckpt": at(""), "saves": os.path.join(tmp, "saves"), "keep": 2}
                step = ai.policy.optimizer.state_dict
                ai.policy.optimizer.state_dict = fails
                ai._save_checkpoint(replay=False)
                assert not (os.path.isdir(ai._whole["saves"]) and os.listdir(ai._whole["saves"])), "a new policy was sealed with an old optimizer"
                assert ai._unsaved == ["policy_optim, policy_meta or loop_meta"]
                ai.policy.optimizer.state_dict = step
                ai._save_checkpoint(replay=False)
                assert ai._unsaved == [] and os.listdir(ai._whole["saves"]) == ["save_00000001"]
                ai._whole = None
        finally:
            growth.save_arch = real
            ai.close()
    print(f"{kind}: " + ("the last pair stays, nothing learned is lost, the next save is whole" if kind == "wm2" else "saved as before"))
print("[unrecorded_save] ALL PASS")
