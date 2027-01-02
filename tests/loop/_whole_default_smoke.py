"""The whole save as every run gets it: the COMPOSED default (`loop.whole_save: auto`, owner 2026-12-30), a real game, SkyBot studying in the background while it plays.

  A  the composed default is auto, and a run of a game is on; a brain whose world model cannot be saved whole (rssm_v1) lives on with the ordinary save; `true` still refuses background study.
  B  asked to save in the middle of a block of lessons, the save waits: weights, momentum and lesson count are one moment's. FALSIFIER: without the wait they are not.
  C  a new process's brain wakes with the same weights (reward predictor too), momentum and count, and its background trainer goes on from them. FALSIFIER: the ordinary save does not bring them.
  D  a full drive: told, not sealed, life goes on, and a restart wakes from that newest learning, never from the older whole save (FALSIFIER: the strict way's laying-out would). With `true` it stops.
  E  switched off for a while and on again: the same. A replay taken away on purpose stays away; a world model changed by hand is kept; cut off half written, the sealed save is woken from.
  G  cut off again and again: learning that no whole save holds is moved aside, never deleted; a kill while the old copy is being deleted leaves nothing that looks like a brain.
     An unreadable `whole.pt` does not stop an ordinary run. FALSIFIERS: a copy that a whole save does hold is not kept twice; the strict way still refuses.
  H  a step size asked for now is used, not the saved one; the momentum is the saved one.
  F  another seed asked for: the learning comes back, the old luck does not. Another planner, or a world model that was not restored, is told and does not stop an ordinary run.
"""
import logging
import os
import sys
import tempfile
import time

for k, v in dict(PORT_SEG="32", PORT_STREAMS="2", PORT_DEVICE="cpu", PORT_TRAIN_ITERS="6", PORT_WM_EVERY="32", PORT_IMAGE="64", SDL_VIDEODRIVER="dummy").items():
    os.environ.setdefault(k, v)
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(ROOT)
sys.path[:0] = [ROOT, os.path.join(ROOT, "tools")]
import torch  # noqa: E402

import brain_portability as BP  # noqa: E402
from developmental_ai.infra import whole_save as W  # noqa: E402

torch.set_num_threads(2)
logging.disable(logging.CRITICAL)
flat = lambda o: {str(k) + "." + a: b for k, v in o.items() for a, b in flat(v).items()} if isinstance(o, dict) else {"": o}
equal = lambda a, b: torch.equal(torch.as_tensor(a).cpu(), torch.as_tensor(b).cpu())      # a save is read to the processor, a brain may live on the card (job 1612)
same = lambda a, b: all(equal(x, b[k]) for k, x in a.items()) and set(a) == set(b)
momentum = lambda wm: flat({k: v for k, v in wm.optimizer.state_dict()["state"].items()})


def build(home, way=None, seed=1, **more):
    cfg = BP.runnable("cartpole", home, seed=seed)
    cfg["world_model"].update(batch_size=2, sequence_length=8)     # small lessons: the same steps in the same order
    if way is not None:
        cfg["loop"]["whole_save"] = {"enabled": way, "keep": 2}
    for k, v in more.items():
        cfg[k].update(v)
    return BP.build(cfg)


def study(ai):
    """One block handed to the background trainer, as the loop does it; back as soon as it has begun."""
    ai._ensure_wm_trainer()
    done = int(ai._wm_train.updates)
    ai._wm_ticket.put_nowait(1)
    while int(ai._wm_train.updates) == done:
        time.sleep(0.005)


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        home = os.path.join(tmp, "a")
        ai = build(home)
        assert ai.config["loop"]["whole_save"]["enabled"] == "auto" and ai._whole and not ai._whole["strict"] and ai._use_async_wm and ai._wm_kind == "wm2"
        try:
            build(os.path.join(tmp, "s"), True)
            raise AssertionError("the strict way let background study in")
        except ValueError as e:
            assert "async_wm" in str(e)
        old = build(os.path.join(tmp, "o"), world_model={"kind": "rssm_v1"})
        assert old._whole is None
        old._save_checkpoint(replay=False)
        assert not os.path.exists(os.path.join(tmp, "o/logs/saves"))
        old.close()
        print("[A] the composed default is on for a game; the old world model saves as before; the strict way still refuses: PASS")

        ai.run(total_timesteps=256, verbose=0, log_interval=10 ** 9)
        saves, ck = ai._whole["saves"], ai._whole["ckpt"]
        assert W.newest_whole(saves)[0], "a life sealed nothing"
        rest, real = ai._wm_at_rest, type(ai)._wm_at_rest
        for wait in (True, False):
            real(ai)
            study(ai)
            if not wait:
                ai._wm_at_rest = lambda *a: True
            ai._save_checkpoint(replay=False)
            ai.__dict__.pop("_wm_at_rest", None)
            d = torch.load(os.path.join(ck, "whole.pt"), map_location="cpu", weights_only=False)
            real(ai)
            one = same(d["wm"], ai._wm_train.state_dict()) and same(flat(d["wm_opt"]["state"]), momentum(ai._wm_train)) and d["wm_updates"] == int(ai._wm_train.updates)
            assert one is wait, (wait, d["wm_updates"], int(ai._wm_train.updates))
        print("[B] a save in the middle of a block waits for its end, one moment's brain; without the wait it is not: PASS")

        ai._save_checkpoint()
        want, mom, n = {k: v.clone() for k, v in ai._wm_train.state_dict().items()}, momentum(ai._wm_train), int(ai._wm_train.updates)
        assert n > 0 and mom
        mom = {k: torch.as_tensor(v).clone() for k, v in mom.items()}
        ai.close()
        for way in (None, False):
            here = home if way is None else os.path.join(tmp, "ordinary")
            if way is False:                                      # the same folder as the ordinary save would have left it
                import shutil
                shutil.copytree(ck, os.path.join(here, "logs", "checkpoints"), ignore=shutil.ignore_patterns("whole.pt"))
            b = build(here, way)
            got = same(want, b.world_model.state_dict()) and same(mom, momentum(b.world_model)) and int(b.world_model.updates) == n
            assert got is (way is None), way
            if way is None:
                b._ensure_wm_trainer()
                assert same(mom, momentum(b._wm_train)) and int(b._wm_train.updates) == n
                study(b)
                assert b._wm_at_rest() and int(b._wm_train.updates) > n and same(b.world_model.state_dict(), b._wm_train.state_dict())
                ai = b
            else:
                b.close()
        print("[C] woken whole, and its background study goes on from there; the ordinary save loses some: PASS")

        kept, spare, key = W._named(saves), W.SPARE, next(iter(dict(ai.world_model.named_parameters())))
        assert len(kept) == 1, kept
        with torch.no_grad():
            [next(m.parameters()).add_(1.0) for m in (ai.world_model, ai._wm_train)]      # learned since the last whole save
        W.SPARE = 1 << 60
        ai._save_checkpoint(replay=False)                          # no exception
        assert W._named(saves) == kept and not [x for x in os.listdir(saves) if x.startswith(".new_")] and same(torch.load(os.path.join(ck, "world_model.pt"), map_location="cpu"), ai.world_model.state_dict())
        ai._whole["strict"] = True
        try:
            ai._save_checkpoint(replay=False)
            raise AssertionError("the strict way went on without a save")
        except OSError as e:
            assert "GB are free" in str(e)
        ai._whole["strict"], W.SPARE = False, spare
        newest = ai.world_model.state_dict()[key].clone()
        ai.close()
        assert W._marked(ck) == "done" and not equal(torch.load(os.path.join(saves, kept[0], "world_model.pt"), map_location="cpu")[key], newest)
        ai = build(home)
        assert equal(ai.world_model.state_dict()[key], newest), "a restart laid an older whole save over newer learning"
        ai._save_checkpoint(replay=False)
        assert W._named(saves) != kept and W._marked(ck) == ""
        ai.close()
        import shutil
        copy = os.path.join(tmp, "strict_copy")
        shutil.copytree(os.path.join(home, "logs"), copy)
        W._mark(os.path.join(copy, "checkpoints"), "done")
        cs, cc = os.path.join(copy, "saves"), os.path.join(copy, "checkpoints")
        read = lambda d: torch.load(os.path.join(d, "world_model.pt"), map_location="cpu")[key]
        sealed = read(W.newest_whole(cs)[0]).clone()
        w = torch.load(os.path.join(cc, "world_model.pt"), map_location="cpu")
        w[key] = sealed + 5.0
        torch.save(w, os.path.join(cc, "world_model.pt"))
        assert W.wake(cs, cc) and equal(read(cc), sealed) and equal(read(os.path.join(copy, "rescued", "0001_unsealed")), sealed + 5.0)
        print("[D] a full drive is told, and a restart keeps the newest learning; the strict way stops, and moves a newer copy aside: PASS")

        torch.save(w, os.path.join(cc, "world_model.pt"))
        W._mark(cc, "done")
        W.begin(cc, cs, True)                                      # cut off right after it began, over learning that was never sealed
        assert W._marked(cc) == "over" and W.wake(cs, cc, strict=False)
        assert equal(read(cc), sealed) and equal(read(os.path.join(copy, "rescued", "0002_unsealed")), sealed + 5.0)
        W.begin(cc, cs, True)                                      # cut off over a sealed one: nothing of it is new
        assert W._marked(cc) == "half" and W.wake(cs, cc, strict=False) and len(os.listdir(os.path.join(copy, "rescued"))) == 2
        W.begin(cc, cs, True)
        real_rm = shutil.rmtree

        def cut(path, *a, **k):
            if str(path).endswith((".gone", "checkpoints")) and os.path.isdir(path):
                raise KeyboardInterrupt
            return real_rm(path, *a, **k)
        W.shutil.rmtree = cut
        try:
            W.wake(cs, cc, strict=False)
            raise AssertionError("not cut")
        except KeyboardInterrupt:
            pass
        finally:
            W.shutil.rmtree = real_rm
        assert W.wake(cs, cc, strict=False) is None and equal(read(cc), sealed) and not W._marked(cc)
        W.wake(cs, cc)
        assert not os.path.exists(cc + ".gone")

        open(os.path.join(ck, "whole.pt"), "w").close()
        b = build(home)
        assert equal(b.world_model.state_dict()[key], newest)
        try:
            W.give_back(b, os.path.join(ck, "whole.pt"))
            raise AssertionError("the strict way woke from an unreadable save")
        except EOFError:
            pass
        assert int(b.world_model.updates) == 0                     # told in the log: its momentum was in the part that could not be read
        study(b)
        b._save_checkpoint(replay=False)
        b.close()
        print("[G] cut off anywhere: nothing newer is deleted, nothing torn is woken; an unreadable part does not stop an ordinary run: PASS")

        b = build(home, world_model={"wm2": {"lean": True, "learning_rate": 0.000123, "open_eye": True}})
        assert b.world_model.optimizer.param_groups[0]["lr"] == 0.000123 and b.world_model.optimizer.state and int(b.world_model.updates) == int(torch.load(os.path.join(ck, "whole.pt"), map_location="cpu", weights_only=False)["wm_updates"]) > 0
        b.close()
        print("[H] the step size of this run, the momentum of this brain: PASS")

        off = build(home, False)
        with torch.no_grad():
            next(off.world_model.parameters()).add_(1.0)           # what it learned meanwhile
        off._save_checkpoint(replay=False)
        newer = {k: v.clone() for k, v in off.world_model.state_dict().items()}
        off.close()
        on = build(home)
        assert equal(on.world_model.state_dict()[key], newer[key]), "an older whole save was laid over newer learning"
        on._save_checkpoint()
        assert W._marked(ck) == "" and W.faults(W.newest_whole(saves)[0]) == []
        on.close()
        shutil.rmtree(os.path.join(ck, "replay_buffer"))
        w = torch.load(os.path.join(ck, "world_model.pt"), map_location="cpu")
        w[key] = w[key] + 1.0
        torch.save(w, os.path.join(ck, "world_model.pt"))
        b = build(home)
        assert not len(b.replay_buffer) and equal(b.world_model.state_dict()[key], w[key]), "what was changed on purpose was undone"
        b.close()
        open(os.path.join(ck, "world_model.pt"), "w").write("torn"), W._mark(ck, "half")
        b = build(home)
        assert len(b.replay_buffer) and equal(b.world_model.state_dict()[key], newer[key]), "a torn copy was not replaced"
        print("[E] off and on again, or changed on purpose: kept; cut off half written: the sealed save: PASS")

        count, luck = int(b.world_model.updates), b.__dict__.get("_whole_random")
        b.close()
        assert luck is not None
        b = build(home, seed=2)
        assert int(b.world_model.updates) == count and b.__dict__.get("_whole_random") is None, "another seed woke with the old luck"
        b.close()
        b = build(home, loop={"resume_components": ["knowledge_graph"]})
        assert int(b.world_model.updates) == 0
        b.close()
        print("[F] another seed has other luck; a world model not asked for does not stop the run: PASS")
    print("[whole_default] ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
