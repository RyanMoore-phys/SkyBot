"""GOV-039 8.35. Single-process CPU diagnostics on throwaway LB-4 snapshots only."""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch

import lesson_watch as watch
import look_back as lb

STARTS = {"A": 19000, "B": 9500, "C": 15500}
ARMS = ("trusted", "monitor", "moment", "slots", "undo")


def clips(c):
    # Ordinary, disjoint historical clips. No lamp labels or evaluation life.
    at = np.linspace(0, len(c["observations"]) - 8, 16, dtype=int)[:, None] + np.arange(8)
    x, a, f = (torch.as_tensor(c[k][at]) for k in ("observations", "actions", "feel"))
    return x.float() / 255, a, f


@torch.no_grad()
def probe(wm, fixed):
    training = wm.training
    try:
        wm.eval()
        u = wm._unroll(*fixed)
        errors = []
        for key, start in (("post", 0), ("pred", 1)):
            image = wm._drawn(u[key][:, start:].flatten(0, 1))
            errors.append((image - u["tgt"][:, start:].flatten(0, 1)).square().reshape(2, -1).mean(1))
        lengths = (u["post"] - u["pred"]).norm(dim=-1)
        return torch.stack(errors, 1).numpy().copy(), lengths[:len(lengths) // 2]
    finally:
        wm.train(training)


def clear_moment(wm):
    count = 0
    for state in wm.optimizer.state.values():
        if "exp_avg" in state:
            m = state["exp_avg"]
            count += int(torch.count_nonzero(m))
            m.zero_()
    return count


def bound_slots(core, limit):
    attend = core.attend
    count = [0]

    def bounded(f, init):
        post, mass = attend(f, init)
        step = post - init
        length = step.norm(dim=-1, keepdim=True)
        above = length > limit
        if core.training:
            count[0] += int(above.sum())
        return torch.where(above, init + step * (limit / length.clamp_min(1e-12)), post), mass

    core.attend = bounded
    return count


def checkpoint(wm):
    return copy.deepcopy((wm.state_dict(), wm.optimizer.state_dict(), wm.updates))


def restore(wm, saved):
    weights, adam, wm.updates = saved
    wm.load_state_dict(weights)
    wm.optimizer.load_state_dict(adam)
    wm.optimizer.zero_grad(set_to_none=True)


def alarm(error, initial):
    return not np.isfinite(error) or error >= 2 * initial


def experiment(wm, fixed, arm):
    """Wrap only this disposable model. Keep attempted and retained scores separate."""
    entry, lengths = probe(wm, fixed)
    if not (np.isfinite(entry) & (entry > 0)).all():
        raise ValueError("invalid entry probe")
    limit = float(torch.quantile(lengths, .99))
    bounded = bound_slots(wm.rssm, limit) if arm == "slots" else [0]
    step, rows, reset = wm.train_step, [], False

    def train(*args, **kwargs):
        nonlocal reset
        saved = checkpoint(wm) if arm == "undo" else None
        before = bounded[0]
        loss = step(*args, **kwargs)
        raw = wm.last_step_stats["grad_norm"]
        attempted, _ = probe(wm, fixed)
        bad = alarm(attempted[0, 0], entry[0, 0]) or not np.isfinite(raw)
        effect = bounded[0] - before
        kept = attempted
        if arm == "trusted":
            effect = int(wm._part_held.sum()) if wm._part_held is not None else 0
        if arm == "moment" and bad and not reset:
            effect = clear_moment(wm)
            reset = True
        if saved is not None and bad:
            restore(wm, saved)
            kept, _ = probe(wm, fixed)
            expected = rows[-1][5] if rows else entry
            if not np.array_equal(kept, expected):
                raise ValueError("restored probe differs")
            effect = 1
        parts = (wm.last_part_push.numpy().copy() if arm == "trusted" and np.isfinite(raw)
                 else np.full(11, np.nan, np.float32))
        rows.append((raw, loss["kl"], loss["total"], effect, attempted, kept, parts))
        return loss

    wm.train_step = train
    return entry, limit, rows


def replay(root, diary, case, arm, dry):
    first = STARTS[case]
    directory = root / "lb34/s5_d100"
    history = root / "lesson_watch"
    name = "cpu" if case == "C" else case
    path = history / f"snap{name}_s5" / f"snap_{first}.pt"
    snap = torch.load(path, map_location="cpu", weights_only=False)
    # A and B were captured on GPU. Replay uses the CPU and NumPy streams only.
    if snap["lesson"] != first or bool(snap["luck"][2]) != (case != "C"):
        raise ValueError("wrong lesson or snapshot source")
    brain = json.loads((directory / "truth_1.json").read_text().splitlines()[-1])["brain"]
    c = lb.Q.pages(str(diary), brain, 1, 20000)
    truth = lb.Q.truth_of(str(directory / "truth_1.jsonl"), 20000)
    pairs = lb.pairs_of("right", truth, 100, 20000, np.random.default_rng(5))
    quiet = lb.quiet(pairs, truth["lawful"], truth["button"], 20000, np.random.default_rng([5, 2]))
    wm, _ = lb.brain(directory / "wm.pt", "cpu", gap_token=True, record=False,
                     part_limit=5 if arm == "trusted" else 0, trusted_parts=arm == "trusted")
    wm.load_state_dict(snap["wm"])
    wm.optimizer.load_state_dict(snap["adam"])
    entry, limit, rows = experiment(wm, clips(c), arm)
    train, drawn = wm.train_step, 0

    def skip(*args, **kwargs):
        nonlocal drawn
        drawn += 1
        if drawn <= first:
            return dict.fromkeys(watch.KEEP, float("nan"))
        if drawn == first + 1:
            torch.set_rng_state(snap["luck"][0])
            np.random.set_state(snap["luck"][1])
        return train(*args, **kwargs)

    wm.train_step = skip
    stop = first + 3 if dry else min(20000, first + 1500)
    lb.learn(wm, c, pairs, stop, 5, "cpu", calm=quiet)
    data = dict(zip(("push", "kl", "total", "effect", "attempt", "kept", "parts"), map(np.asarray, zip(*rows))))
    data.update(case=case, arm=arm, first=first, entry=entry, limit=limit)
    return data


def frozen_counts(parts):
    # Independent reconstruction from raw pre-clip norms, including skipped steps.
    past = np.full((100, 11), -1, np.float32)
    for row in parts:
        if not np.isfinite(row).all():
            yield 0
            continue
        middle = np.median(past, axis=0)
        held = (past.min(0) >= 0) & (middle > 0) & (row > 5 * middle)
        past[:, ~held] = np.vstack((past[1:], row))[:, ~held]
        yield int(held.sum())


def provenance(d, arm, source):
    """Verify bindings and the full prefix through the step that changed learning."""
    entry, attempted, kept, effect = d["entry"], d["attempt"], d["kept"], d["effect"]
    if (entry.shape != (2, 2) or not (np.isfinite(entry) & (entry > 0)).all()
            or not 0 < float(d["limit"]) < np.inf
            or any(not np.array_equal(d[k], source[k]) for k in ("case", "first", "entry", "limit"))):
        raise ValueError("wrong entry probe or slot threshold")
    if not np.isfinite(effect).all() or (effect < 0).any() or (effect != np.floor(effect)).any():
        raise ValueError("invalid effect")
    bad = (~np.isfinite(d["push"]) | ~np.isfinite(attempted[:, 0, 0])
           | (attempted[:, 0, 0] >= 2 * entry[0, 0]))
    onset = np.flatnonzero(bad)
    if arm == "moment" and not np.array_equal(np.flatnonzero(effect), onset[:1]):
        raise ValueError("wrong reset time")
    if arm == "undo" and not np.array_equal(effect, bad):
        raise ValueError("wrong refusal count")
    expected = attempted.copy()
    if arm == "undo":
        expected[bad] = np.concatenate((entry[None], kept[:-1]))[bad]
    if not np.array_equal(kept, expected, equal_nan=True):
        raise ValueError("retained scores disagree")
    if arm == "slots":
        return 0
    if arm == "trusted":
        return min(100, len(effect))
    return int(onset[0]) + 1 if arm != "monitor" and len(onset) else len(effect)


def check(root, d, case, arm, dry=False, source=None):
    first = STARTS[case]
    n = 3 if dry else min(1500, 20000 - first)
    if (str(d["case"]), str(d["arm"]), int(d["first"])) != (case, arm, first):
        raise ValueError("wrong provenance")
    if any(d[k].shape != (n,) for k in ("push", "kl", "total", "effect")) or any(
            d[k].shape != (n, 2, 2) for k in ("kept", "attempt")):
        raise ValueError("truncated record")
    history = root / "lesson_watch"
    with np.load(history / f"rem_{case}{first}_asis_s5/lessons.npz") as a, np.load(
            history / f"rem_{case}{first}_part_s5/lessons.npz") as b:
        prefix = b["push"][:first]
        rise = watch.collapsed(np.r_[prefix, a["push"][first:]])
        if rise is None or rise < first + 150:
            raise ValueError("missing positive control")
        match = provenance(d, arm, source)
        ref = b if arm == "trusted" else a
        for key in ("push", "kl", "total"):
            if not np.array_equal(d[key][:match].astype("f"), ref[key][first:first+match]):
                raise ValueError(f"{case} {arm} {key} disagrees with reference")
        if arm == "trusted" and not np.array_equal(np.diff(d["effect"], prepend=0), list(frozen_counts(d["parts"]))):
            raise ValueError("trusted history count mismatch")
        if dry:
            if not (np.isfinite(d["kept"]).all() and np.isfinite(d["push"]).all()):
                raise ValueError("nonfinite dry run")
            return
        before = slice(100, rise - first)
        ratio = np.median(d["kl"][before]) / np.median(a["kl"][first+100:rise])
        changed = int(np.count_nonzero(d["push"].astype("f") != ref["push"][first:]))
        old = watch.collapsed(b["push"])
        old_peak = float(b["push"][first:].max())
    effect = d["effect"]
    if arm == "trusted":
        effect = np.diff(effect, prepend=0)
    if (effect < 0).any() or (arm == "monitor" and effect.any()):
        raise ValueError("bad effect count")
    if not all(np.isfinite(d[k]).all() for k in ("push", "kl", "total", "kept", "attempt")):
        return dict(valid=False, reason="nonfinite trace", passes=False, effect=int(effect.sum()))
    relative = d["kept"] / d["entry"]
    collapse = watch.collapsed(np.r_[prefix, d["push"]])
    accepted = n - int(effect.sum()) if arm == "undo" else n
    passed = collapse is None and watch.collapsed(d["push"]) is None and accepted >= .9*n and (relative[-1, 1] <= 2).all()
    return dict(valid=True, passes=bool(passed), rise=rise, collapse=collapse, accepted=accepted,
                changed_pushes=changed, effect=int(effect.sum()), active_lessons=int((effect > 0).sum()), foresight=float(ratio),
                hardest=float(d["push"].max()), old_part_peak=old_peak, old_part_collapse=old,
                peak=relative.max(0).tolist(), final=relative[-1].tolist())


def retained(root):
    """Dry reader on saved CPU failures and the long GPU burst, without retraining."""
    folder = root / "lesson_watch"
    for case, first in STARTS.items():
        with np.load(folder / f"rem_{case}{first}_asis_s5/lessons.npz") as ref:
            raw = {key: ref[key][first:] for key in ("push", "kl", "total")}
        n = len(raw["push"])
        dummy = np.ones((n, 2, 2))
        data = dict(raw, case=case, first=first, arm="monitor", entry=dummy[0], limit=1.,
                    effect=np.zeros(n), attempt=dummy, kept=dummy)
        if check(root, data, case, "monitor", source=data)["collapse"] is None:
            raise ValueError("control should collapse")
        data["push"][0] += 1
        try:
            check(root, data, case, "monitor", source=data)
        except ValueError as exc:
            if "disagrees" not in str(exc):
                raise
        else:
            raise ValueError("corrupt reference passed")
    with np.load(folder / "partB_s5/lessons.npz") as ref:
        parts = ref["part_push"].astype(float)
        windows = np.lib.stride_tricks.sliding_window_view(parts, 100, axis=0)[:-1]
        caps = 5 * np.median(windows, axis=-1)
        if not np.array_equal((parts[100:] > caps).sum(0), ref["part_held"]):
            raise ValueError("cannot reproduce old history")
        raw = np.linalg.norm(np.minimum(parts[100:], caps), axis=1)
        if (raw[12352:12452] >= 100).sum() != 20:
            raise ValueError("wrong global saturation count")
        print("retained controls verified", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("arm", choices=(*ARMS, "dry", "read"))
    ap.add_argument("--case", choices=STARTS)
    ap.add_argument("--diary", default="/mnt/temp_drive/skybot_diary_dev")
    args = ap.parse_args()
    if args.arm == "read":
        result = {}
        for arm in ARMS:
            rows = {}
            for case in STARTS:
                with np.load(args.out / f"{arm}_{case}.npz") as d, np.load(
                        args.out / f"monitor_{case}.npz") as source:
                    rows[case] = check(args.root, d, case, arm, source=source)
            group = list(rows.values())
            passed = (all(r["passes"] for r in group) and any(r["effect"] for r in group)
                      and any(r["changed_pushes"] for r in group)
                      and np.median([r["foresight"] for r in group]) <= 1.10)
            result[arm] = dict(starts=rows, screen=bool(passed) if arm != "monitor" else None)
        with (args.out / "summary.json").open("x") as f:
            json.dump(result, f, indent=2, allow_nan=False)
        print(result)
        return
    dry = args.arm == "dry"
    if dry:
        retained(args.root)
    runs = ([("monitor", case) for case in STARTS] + [(a, "C") for a in ARMS if a != "monitor"]
            if dry else [(args.arm, args.case)])
    for arm, case in runs:
        d = replay(args.root, args.diary, case, arm, dry)
        if dry and arm == "monitor":
            check(args.root, d, case, arm, dry, d)
        else:
            with np.load(args.out / f"dry_monitor_{case}.npz") as source:
                check(args.root, d, case, arm, dry, source)
        with (args.out / f"{'dry_' if dry else ''}{arm}_{case}.npz").open("xb") as f:
            np.savez_compressed(f, **d)
        print("checked", arm, case, flush=True)


if __name__ == "__main__":
    main()
