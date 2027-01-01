"""Registered Slurm readers, GOV-039 8.23, 8.24 and GOV-038 3.14, 3.15. Read-only except for the requested report.
Run with PYTHONPATH=.:tools python tools/devworld/learning_checks.py STAGE RUNS --out REPORT.
A closed prerequisite exits 1. A missing or corrupt record exits 2. A valid negative is still a result.
"""
import argparse
import json
import math
from pathlib import Path
import sys
import zipfile
import zlib

import numpy as np

from lesson_watch import collapsed
from play_life import save

ERRORS = (OSError, KeyError, TypeError, ValueError, EOFError, zipfile.BadZipFile, zlib.error)
CAP = ("capA_s5", "capB_s5", "capC_s5", "cap_s6", "cap_s7")
ROUND = {"A19000": 19000, "B9500": 9500, "C15500": 15500}          # the starts that count (GOV-039 8.22)
SMALL = ("lrA_s5", "lrB_s5", "lrC_s5", "lr_s6", "lr_s7")
FULL = ("roundA_s5", "roundB_s5", "roundC_s5", "round_s6", "round_s7")
SOURCES = {
    "control_p9": ("watched_reach/plain_s9", 10000),
    "blind_w6": ("watched_reach/plain_s6", 20000),
    "blind_y6": ("reach_young/plain_s6", 0),
    "blind_s4": ("reach_seen_keep_s4/seen_s4", 0),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def metric(x):
    require(type(x) in (int, float) and math.isfinite(x), "missing or nonfinite metric")
    return x


def history(folder, n, capped=False, study=False):
    with np.load(folder / "lessons.npz") as log:
        require(not int(log.get("resume", 0)), f"{folder}: resumed")
        g = log["push"]
        require(g.shape == (n,), f"{folder}: expected {n} lessons")
        out = {"lessons": n, "collapse": collapsed(g), "finite": bool(np.isfinite(g).all())}
        fields = ("total", "reconstruction", "kl") + (() if study else ("horizon", "step_size", "clock"))
        for field in fields:
            values = log[field]
            require(values.shape == g.shape, f"{folder}: truncated {field}")
            out["finite"] &= bool(np.isfinite(values).all())
        if study:
            return out
        moves = log["moved"].astype(float)
        told = moves if capped else moves[::10]                    # without a cap the recorder measures every tenth lesson's move
        require(moves.shape == g.shape and np.isfinite(told).all() and (told >= 0).all(), f"{folder}: invalid moves")
        if "cap" in log:
            require(float(log["cap"]) == (3 if capped else 0), f"{folder}: wrong treatment")
        if capped:
            # The original trials saved float32 post-cap lengths, without a hit counter.
            early = [np.median(moves[:i]) for i in range(50, min(200, n))]
            late = np.median(np.lib.stride_tricks.sliding_window_view(moves[:-1], 200), axis=1)
            bound = 3 * np.r_[early, late]
            require((moves[50:] <= bound * (1 + 1e-6)).all(), f"{folder}: step exceeded cap")
            out["at_bound_estimate"] = int(np.isclose(moves[50:], bound, rtol=1e-6, atol=0).sum())
        if "shortened" in log:
            out["shortened"] = int(log["shortened"])
            require(0 <= out["shortened"] <= out.get("at_bound_estimate", 0), f"{folder}: inconsistent cap counter")  # lint: key-ok (local summary)
    return out


def stability(root, names=CAP, capped=True):
    rows = {}
    for name in names:
        d = root / "lesson_watch" / name
        lamp, exam = read(d / "sees.json"), read(d / "foresee.json")
        require(Path(lamp["brain"]) == d / "wm.pt" and lamp["cases"] == 40, f"{name}: wrong lamp exam")
        for field in ("right_memory", "quiet_memory", "wrong_memory"):
            require(exam[field]["cases"] > 0, f"{name}: empty {field}")
            for key in ("lamp_foreseen", "middle", "error"):
                metric(exam[field][key])
        link = round(exam["right_memory"]["lamp_foreseen"] - exam["quiet_memory"]["lamp_foreseen"], 4)
        require(link == exam["link"], f"{name}: inconsistent link")
        rows[name] = dict(history(d, 20000, capped), lamp_seen=metric(lamp["lamp_seen"]), link=metric(exam["link"]))
    passed = all(x["lamp_seen"] >= .8 and (k.endswith("_s5") or x["link"] >= .5) for k, x in rows.items())
    return {"open": passed and all(x["finite"] for x in rows.values()), "meets_bars": passed, "trials": rows}


def one_round(log):
    return bool(log.get("last_round", False))


OTHERS = ("part_give", "trusted_parts", "calm_sort", "part_limit", "open_eye", "stay_self", "look_harder", "scene_token", "occlusion_p", "inverse_weight")


def only(log, switch, value, beside=()):
    """Studied with this one switch of WM2 at this value and nothing else: another limit, floor, step, cap or switch beside it would be another cure. A record without its settings (before 8.27) is an untouched one.
    `beside`: switches that belong to the same cure, each of them on; or {switch: value}."""
    if "how" not in log:
        return False
    beside = beside if isinstance(beside, dict) else dict.fromkeys(beside, True)
    how = json.loads(str(log["how"]))
    model, first = how.get("model", {}), int(log["resume"])
    if not model.get(switch):
        return False
    alone = model[switch] == value and all(type(model.get(k)) is type(v) and model[k] == v for k, v in beside.items()) and not (one_round(log) or float(log["cap"]) or int(log["shortened"]) or any(model.get(k) for k in OTHERS if k != switch and k not in beside))
    require(alone and how["grad_clip"] == 100.0 and [g["eps"] for g in how["adam"]] == [1e-8] and np.allclose(log["step_size"][first:], 3e-4, rtol=1e-6), f"{switch} was not the only thing changed")
    return True


def calmly(log):
    return only(log, "calm_sort", True)


def held_by_hand(push, limit=5.0, window=100):
    """In how many lessons each part's push passed `limit` times the middle of its own last `window` ones: from the written pushes, not from WM2's own count."""
    push = push[np.isfinite(push).all(1)].astype(float)           # a refused lesson is not remembered
    if len(push) <= window:
        return np.zeros(push.shape[1], int)
    middle = np.median(np.lib.stride_tricks.sliding_window_view(push, window, axis=0)[:-1], axis=-1)
    return ((push[window:] > limit * middle) & (middle > 0)).sum(0)


def held_by_trust(push, limit=5.0, window=100, give=0.0):
    """The same with wm2.trusted_parts (GOV-039 8.35): a push that was held is not remembered, so each part has its own last `window` ones. `give`: wm2.part_give (8.38), it is remembered as so many times the middle."""
    past, held = np.full((window, push.shape[1]), -1.0), np.zeros(push.shape[1], int)
    for row in push[np.isfinite(push).all(1)].astype(float):
        middle = np.median(past, axis=0)
        over = (past.min(0) >= 0) & (middle > 0) & (row > limit * middle)
        held += over
        past = np.where(over & (not give), past, np.vstack((past[1:], np.where(over, give * middle, row))))
    return held


def limited(log, beside=()):
    """GOV-039 8.33: studied with wm2.part_limit 5 and nothing else, and the limit did what it says: the lessons it counts as held are those the written pushes call for."""
    if not only(log, "part_limit", 5.0, beside):
        return False
    first, held, own = int(log["resume"]), log["part_held"], log["part_push"][int(log["resume"]):]
    hand = held_by_trust(own, give=beside["part_give"] if "part_give" in beside else 0.0) if "trusted_parts" in beside else held_by_hand(own)
    require(len(log["part_push"]) == len(log["push"]) and np.isnan(log["part_push"][:first]).all(), "the parts' pushes are not whole")
    require((np.abs(held - hand) <= 1 + .01 * hand).all(), f"held {held.tolist()}, but the pushes call for {hand.tolist()} (a study gone on from a state that already had the limit cannot be counted again)")      # 1 %: the push is written in single precision
    return True


def last_round(root, way="round", on=one_round, most=10):
    """GOV-039 8.24: from three states kept just before a collapse, the very same lessons with wm2.last_round beside the untouched ones."""
    rows = {}
    for name, first in ROUND.items():
        logs = {}
        for arm in ("asis", way):
            with np.load(root / "lesson_watch" / f"rem_{name}_{arm}_s5" / "lessons.npz") as log:
                logs[arm] = {k: log[k].astype(float) for k in ("push", "kl", "total", "moved")}
                require(on(log) == (arm == way) and (arm == way or not one_round(log)), f"{name}: {arm} studied the wrong way")
        a, b = logs["asis"], logs[way]
        n = len(b["kl"])
        require(n == len(a["kl"]) == min(first + 1500, 20000) and np.isfinite(a["total"][first:]).any(), f"{name}: truncated")
        require(math.isclose(a["total"][first], b["total"][first], rel_tol=1e-5), f"{name}: not the same brain and lesson")
        own = b["push"][first:]
        rise = collapsed(np.concatenate((b["push"][:first], a["push"][-(n - first):])))
        require(rise is not None and rise >= first + 150, f"{name}: the untouched study does not rise")
        calm = bool(np.isfinite(own).all()) and collapsed(b["push"]) is None and collapsed(own) is None and bool(own.max() < most)
        before = slice(first + 100, rise)
        worse = float(np.median(b["kl"][before]) / np.median(a["kl"][before]))
        step = [float(np.nanmedian(x["moved"][before])) for x in (b, a)]
        rows[name] = {"untouched_rises": rise, "calm": calm, "hardest": float(own.max()),
                      "push_middle": [float(np.median(b["push"][before])), float(np.median(a["push"][-(n - first):][100:rise - first]))],
                      "foresight_error_ratio": worse, "step_ratio": step[0] / step[1]}
    learns = float(np.median([x["foresight_error_ratio"] for x in rows.values()])) <= 1.10
    return {"open": learns and all(x["calm"] for x in rows.values()), "learns": learns, "starts": rows}


def calm_sort(root):
    """GOV-039 8.32: the same three states and the same bars for wm2.calm_sort."""
    return last_round(root, "calm", calmly)


def part_limit(root):
    """GOV-039 8.33: the same three states for wm2.part_limit 5: no collapse, and foresees no worse. A push is told as it was BEFORE the limit, so one hard push that was held is no miss (`hardest` tells it); twenty in a row are."""
    return dict(last_round(root, "part", limited, math.inf), held=held_in(root, [f"rem_{k}_part_s5" for k in ROUND], True))


def held_in(root, names, each=False):
    """In what share of its lessons each part was held: told, not judged. But a limit that never acted at all (`each`: in one of them) leaves nothing to read."""
    out, acted = {}, []
    for name in names:
        with np.load(root / "lesson_watch" / name / "lessons.npz") as log:
            n = len(log["push"]) - int(log["resume"])
            out[name] = {k: round(int(v) / n, 4) for k, v in zip(log["part_names"].tolist(), log["part_held"].tolist())}
            acted.append(int(log["part_held"].sum()) > 0)
    require(all(acted) if each else any(acted), "the limit never acted: these are untouched studies")
    return out


def round_study(root):
    """GOV-039 8.24, the full studies: the bars of 8.22 step 4, and no collapse."""
    for name in FULL:
        with np.load(root / "lesson_watch" / name / "lessons.npz") as log:
            require(bool(log.get("last_round", False)), f"{name}: studied without the switch")
    got = stability(root, FULL, False)
    got["open"] = got["open"] and all(x["collapse"] is None for x in got["trials"].values())
    return got


def small_step(root, names=None, step=1e-4, on=lambda log: not one_round(log), what="the small step alone"):
    """GOV-039 8.27: five full studies with a third of the usual step size and nothing else changed. The bars of 8.22 step 4, and no collapse."""
    broke, names = {}, names or SMALL
    for name in names:                                            # every record first: a missing one is told whatever the others say
        lamp, exam = (read(root / "lesson_watch" / name / f) for f in ("sees.json", "foresee.json"))
        require(Path(lamp["brain"]) == root / "lesson_watch" / name / "wm.pt" and lamp["cases"] == 40 and type(lamp["lamp_seen"]) in (int, float) and "link" in exam, f"{name}: wrong exam")
        with np.load(root / "lesson_watch" / name / "lessons.npz") as log:
            require(len(log["push"]) == 20000 and np.allclose(log["step_size"], step, rtol=1e-6) and on(log), f"{name}: not studied with {what}")
            whole = all(np.isfinite(log[k]).all() for k in ("push", "total", "reconstruction", "kl", "horizon")) and np.isfinite(log["moved"][::10]).all()
            fell = collapsed(log["push"])
        if not (whole and math.isfinite(lamp["lamp_seen"])):      # an outcome, not a damaged record
            broke[name] = {"collapse": fell}
    if broke:
        return {"open": True, "complete": True, "verdict": "fails", "advance": False, "broke_down": broke}
    got = stability(root, names, False)
    passed = got["open"] and all(x["collapse"] is None for x in got["trials"].values())
    return dict(got, open=True, complete=True, verdict="passes" if passed else "fails", advance=passed)


CALM = ("calmA_s5", "calmB_s5", "calmC_s5", "calm_s6", "calm_s7")


PART = ("partA_s5", "partB_s5", "partC_s5", "part_s6", "part_s7")


def full_cure(root, names, on, what):
    """Five full studies at the usual step. The bars of 8.22 step 4, no collapse, and the link in two of seed 5's three:
    seeds 6 and 7 are calm without a cure, so only seed 5 shows whether this one leaves the learning whole."""
    got = small_step(root, names, 3e-4, on, what)
    if "trials" in got:
        got["seed_5_linked"] = sum(x["link"] >= .5 for k, x in got["trials"].items() if k.endswith("_s5"))
        got["advance"] = got["advance"] and got["seed_5_linked"] >= 2
        got["verdict"] = "passes" if got["advance"] else "fails"
    return got


def calm_study(root):
    """GOV-039 8.32: with wm2.calm_sort."""
    return full_cure(root, CALM, calmly, "calm_sort alone")


def part_study(root):
    """GOV-039 8.33: with wm2.part_limit 5."""
    return dict(full_cure(root, PART, limited, "part_limit 5 alone"), held=held_in(root, PART))


BOTH = ("bothA_s5", "bothB_s5", "bothC_s5", "both_s6", "both_s7")


def both_study(root):
    """GOV-039 8.34: with wm2.part_limit 5 AND wm2.calm_sort."""
    return dict(full_cure(root, BOTH, lambda log: limited(log, ("calm_sort",)), "part_limit 5 and calm_sort together"), held=held_in(root, BOTH))


SAFE = ("safeD_s5", "safeE_s5", "safeF_s5")                       # three new studies of the fragile brain


def worst(x, row=20, before=300):
    """How many times worse than usual a series got and stayed: the largest middle of `row` lessons beside the middle of the `before` just before them. -> (times, the lesson it began)."""
    x = np.nan_to_num(np.asarray(x, float), nan=1e30, posinf=1e30)
    window = np.lib.stride_tricks.sliding_window_view
    times = np.median(window(x, row), 1)[before:] / np.maximum(np.median(window(x, before), 1)[:len(x) - row - before + 1], 1e-30)
    return float(times.max()), int(times.argmax()) + before


def harm(log):
    """GOV-039 8.36, written down before the studies it judges: was the brain hurt while it studied? Its drawing got five times worse for some 20 lessons, or ten lessons pushed 10 or more
    (after the first 100), or a number was no number. Whether it still sees and links is asked of the brain itself."""
    push = np.nan_to_num(np.asarray(log["push"], float), nan=1e30, posinf=1e30)[100:]
    drawn, at = worst(log["reconstruction"])
    whole = all(np.isfinite(log[k]).all() for k in ("push", "total", "reconstruction", "kl", "horizon"))
    out = {"drawing_worst": drawn, "at": at, "hardest_push": float(push.max()), "pushes_of_10": int((push >= 10).sum()), "whole": bool(whole), "collapse_by_8.22": collapsed(log["push"])}
    return dict(out, harmed=bool(drawn >= 5 or out["pushes_of_10"] >= 10 or not whole))


def new_brains(root, wanted=3, first=8, last=20):
    """The first three newborns, from seed 8 on, that see the lamp before any cure touches them. A blind one is told and passed over: its study could say nothing."""
    born, seeing = {}, []
    for s in range(first, last + 1):
        d = root / "lb34" / f"s{s}_d100"
        lamp = read(d / "birth_sees.json")
        require(Path(lamp["brain"]) == d / "wm.pt" and lamp["cases"] == 40 and type(lamp["lamp_seen"]) in (int, float), f"seed {s}: wrong lamp exam after birth")
        with np.load(d / "birth.npz") as log:
            how = json.loads(str(log["how"]))
            require(len(log["push"]) == 20000 and not int(log["resume"]) and not any(how["model"].get(k) for k in OTHERS) and np.allclose(log["step_size"], 3e-4, rtol=1e-6), f"seed {s}: not an ordinary birth")
            x = harm(log)                                         # a newborn's first lessons all push hard: only the drawing tells anything here
            born[s] = {"lamp_seen": lamp["lamp_seen"], "drawing_worst": x["drawing_worst"], "at": x["at"], "collapse_by_8.22": x["collapse_by_8.22"]}
        if math.isfinite(lamp["lamp_seen"]) and lamp["lamp_seen"] >= .8:
            seeing.append(s)
        if len(seeing) == wanted:
            return seeing, born
    raise ValueError("too few newborns that see")


def safe_study(root):
    """GOV-039 8.36: calm_sort, part_limit 5 and the trusted history together. Three new studies of seed 5's brain, three brains never tried. None harmed, all six see, five of six link."""
    seeds, born = new_brains(root)
    names, rows = SAFE + tuple(f"safe_s{s}" for s in seeds), {}
    for name in names:
        d = root / "lesson_watch" / name
        lamp = read(d / "sees.json")
        require(Path(lamp["brain"]) == d / "wm.pt" and lamp["cases"] == 40 and type(lamp["lamp_seen"]) in (int, float), f"{name}: wrong lamp exam")
        with np.load(d / "lessons.npz") as log:
            require(len(log["push"]) == 20000 and not int(log["resume"]) and limited(log, ("calm_sort", "trusted_parts")), f"{name}: not studied with the three together")
            x = harm(log)
        link, sees = lamp_link(d / "foresee.json", name), lamp["lamp_seen"]
        rows[name] = dict(x, lamp_seen=sees, link=link, sees=bool(math.isfinite(sees) and sees >= .8), linked=bool(math.isfinite(link) and link >= .5))
    linked = sum(x["linked"] for x in rows.values())
    passed = linked >= 5 and all(x["sees"] and not x["harmed"] for x in rows.values())
    return {"open": True, "complete": True, "verdict": "passes" if passed else "fails", "advance": passed, "harmed": [k for k, x in rows.items() if x["harmed"]], "linked": linked,
            "studies": rows, "births": born, "held": held_in(root, names)}


def ball(row, life):
    require(Path(row["life"]) == life and row["thing"] == "ball" and row["moments"] == 90, f"{life}: wrong sight exam")
    value = metric(row["seen"])
    require(type(row["blind"]) is bool and (value == .25 or row["blind"] == (value < .25)), "inconsistent sight")
    return value, row["blind"]


def series(d, life, first, last):
    readings = []
    for i in range(first, last + 1, 1000):
        x, = read(d / f"snap_{i}.json")
        require(x["lesson"] == i, f"{d}: wrong checkpoint {i}")
        readings.append(ball(x, life))
    return readings


def vision(root):
    rows = {}
    for name, (source, first) in SOURCES.items():
        d = root / "study_on" / name
        seen = series(d, root / source, first, first + 20000)
        rows[name] = dict(history(d, 20000, study=True), initial=seen[0][0], peak_later=max(x for x, _ in seen[1:]), final=seen[-1][0],
                          always_blind=all(blind for _, blind in seen[1:]))
    usable = rows["control_p9"]["peak_later"] >= .5 and all(x["finite"] for x in rows.values())  # lint: key-ok (local summary)
    peaks = [x["peak_later"] for k, x in rows.items() if k != "control_p9"]  # lint: key-ok (local summary)
    verdict = "slow" if sum(x >= .5 for x in peaks) >= 2 else "stuck" if sum(x["always_blind"] for k, x in rows.items() if k != "control_p9") >= 2 else "mixed"  # lint: key-ok (local summary)
    return {"open": usable, "diagnosis": verdict if usable else "inconclusive", "studies": rows}


def harder(root):
    """GOV-038 3.15: the same four studies again, window for window, with wm2.look_harder. Each beside its own untouched twin."""
    rows = {}
    for name, (source, first) in SOURCES.items():
        pair = {}
        for arm, folder in (("plain", name), ("harder", "hard_" + name)):
            d = root / "study_on" / folder
            seen = [x for x, _ in series(d, root / source, first, first + 20000)]
            with np.load(d / "lessons.npz") as log:
                drawing = float(np.median(log["reconstruction"][-500:]))
                ratio = float(np.median(log["look"] / log["reconstruction"])) if "look" in log else 1.0
            require((ratio > 1.0) == (arm == "harder"), f"{d}: the switch had no effect, or was on in the untouched study")
            pair[arm] = dict(history(d, 20000, study=True), sees_after=next((i * 1000 for i, x in enumerate(seen) if i and x >= .5), None),
                             final=seen[-1], drawing=drawing, look_over_drawing=ratio)
        a, b = pair["plain"], pair["harder"]
        sooner = b["sees_after"] is not None and (a["sees_after"] is None or a["sees_after"] - b["sees_after"] >= 5000)
        rows[name] = dict(pair, sooner=sooner, sound=b["finite"] and b["collapse"] is None and b["drawing"] <= 1.10 * a["drawing"])
    blind = [k for k in SOURCES if k != "control_p9"]
    helps = sum(rows[k]["sooner"] and rows[k]["harder"]["final"] >= .5 for k in blind) >= 2 and all(x["sound"] for x in rows.values()) and rows["control_p9"]["harder"]["final"] >= .5
    return {"open": True, "helps": helps, "studies": rows}


def eye(root):
    """GOV-038 3.17: do the two closed eyes open with wm2.open_eye, and does a newborn see sooner with it than its twin without?"""
    def study(folder, source, first, n, on, newborn, seed=1):
        d = root / "study_on" / folder
        with np.load(d / "lessons.npz") as log:
            require(bool(log.get("open_eye", False)) == on and bool(log.get("newborn", False)) == newborn and int(log["seed"]) == seed
                    and Path(str(log["life"])).parts[-2:] == Path(source).parts[-2:] and not float(log["harder"]), f"{d}: not the study it is taken for")
            drawing, ahead = (float(np.median(log[k][-500:])) for k in ("reconstruction", "kl"))
        seen = [x for x, _ in series(d, root / source, first, first + n)]
        return dict(history(d, n, study=True), sees_after=next((i * 1000 for i, x in enumerate(seen) if i and x >= .5), None), final=seen[-1], drawing=drawing, ahead=ahead, seen=seen)

    sound = lambda x: x["finite"] and x["collapse"] is None
    stuck = {k: study("eye_" + k, *SOURCES[k], 20000, True, False) for k in ("blind_w6", "blind_y6")}
    for x in stuck.values():
        x["opened"] = sound(x) and x["final"] >= .5
    born = {}
    for s in (1, 2, 3):
        a, b = (study(f"born_{arm}_{s}", "watched_reach/plain_s6", 0, 12000, arm == "open", True, s) for arm in ("plain", "open"))
        require(sound(a), f"seed {s}: the twin without the switch broke down, so it compares nothing")
        early = b["sees_after"] is not None and b["sees_after"] <= 6000
        sooner = early and (a["sees_after"] is None or a["sees_after"] - b["sees_after"] >= 3000)
        born[str(s)] = {"plain": a, "open": b, "sooner": sooner, "as_good": sound(b) and b["final"] >= .5 and all(b[k] <= 1.10 * a[k] for k in ("drawing", "ahead"))}
    return {"open": True, "opens_closed_eyes": all(x["opened"] for x in stuck.values()), "newborns_see_sooner": all(x["sooner"] and x["as_good"] for x in born.values()), "stuck": stuck, "born": born}


def curiosity(root):
    """The rich world alone (GOV-038 3.15): the easy one can no longer teach us anything."""
    x = read(root / "play_rich4/score.json")
    require(x["version"] == 3 and x["toys"] == "rich" and x["seeds"] == ["11", "12", "13"]
            and x["valid"] is True and not x["ceiling"] and not x["void"], "rich: inconclusive")
    require(x["disposition"] == ("pass" if x["steers"] and x["pays_off"] else "fail"), "rich: inconsistent result")
    return {"open": True, "results": {"rich": x["disposition"]}}


def reach_life(d, capped, seed, dry):
    exam = read(d / "young.json")
    n = 24 if dry else 120
    require(Path(exam["life"]) == d and exam["seed"] == 30 and exam["raised"] is False and exam["of"] == len(exam["each"]) == n,
            f"{d}: wrong reach exam")
    run = read(d / "treatment.json")
    require(run == dict(seed=seed, cap=3 if capped else 0, dry=dry, decisions=2560 if dry else 10240), f"{d}: treatment mismatch")
    lessons = exam["lessons"]
    require(lessons == (624 if dry else 20352), f"{d}: wrong lesson count")
    with np.load(d / "lessons.npz") as log:
        require("shortened" in log and "cap" in log, f"{d}: missing treatment record")
    rec = history(d, lessons, capped)
    seen = series(d / "snaps", d, 0, lessons)
    final = read(d / "sight.json")
    seen.append(ball(final, d))
    acquired = next((i for i, (_, blind) in enumerate(seen) if not blind), None)
    lost = acquired is not None and any(blind for _, blind in seen[acquired:])
    ok = rec["finite"] and rec["collapse"] is None and not final["blind"] and acquired is not None and not lost
    each = [metric(x) for x in exam["each"]]
    require(min(each) >= 0 and sum(x <= .1 for x in each) == exam["within_0.10"], f"{d}: inconsistent distances")
    require(type(exam["touched"]) is int and 0 <= exam["touched"] <= run["decisions"], f"{d}: invalid touches")
    require(round(float(np.mean(each)), 4) == exam["final_m"], f"{d}: inconsistent mean")
    return dict(rec, eligible=ok, seen=seen[-1][0], lost=lost, first_seen=None if acquired is None else min(acquired * 1000, lessons),
                distance_m=float(np.mean(each)), within=exam["within_0.10"] / n, touches=exam["touched"])


def reach(root, dry=False):
    rows, void = {}, {}
    for s in ((6,) if dry else (5, 6, 7)):
        pair = {}
        for arm in ("plain", "cap"):
            d = root / ("reach_cap_dry" if dry else "reach_cap") / arm / f"plain_s{s}"
            try:
                pair[arm] = reach_life(d, arm == "cap", s, dry)
            except ERRORS as exc:
                pair[arm] = {"eligible": False, "error": str(exc)}
        rows[str(s)] = pair
        excluded = [k for k, v in pair.items() if not v["eligible"]]
        if excluded:
            void[str(s)] = excluded
    if dry:
        complete = all(x.get("finite") and x["collapse"] is None for x in rows["6"].values())
        return {"open": complete and rows["6"]["cap"]["shortened"] > 0, "dry_only": rows}
    valid = not void
    gains = [p["plain"]["distance_m"] - p["cap"]["distance_m"] for s, p in rows.items() if s not in void]  # lint: key-ok (local summary)
    costs = {arm: sum(arm in arms for arms in void.values()) for arm in ("plain", "cap")}
    reaches = sum(p["cap"]["distance_m"] <= .1 for s, p in rows.items() if s not in void)  # lint: key-ok (local summary)
    favourable = reaches >= 2 and sum(x > 0 for x in gains) >= 2 and sum(gains) > 0
    return {"open": valid, "void": void, "pairs": rows, "void_counts": costs, "ties": gains.count(0), "favourable": favourable if valid else None,
            "mean_gain_m": float(np.mean(gains)) if valid else None}


def one_life(d, arm, seed, dry=False):
    """One reaching life of GOV-038 3.18, read in two halves (ASS-049): what it came to SEE, and how far its hand ended. Raises when the record is not the life it is taken for,
    or did not run to its end. A final sight that is no number is an outcome: such a brain does not see. It never takes a good reaching exam away, and a missing distance is never filled in."""
    born = read(d / "out/brain/logs/checkpoints/world_model_arch.json")
    require(born["open_eye"] is (arm == "open"), f"{d}: born with the wrong eye")
    asked = dict(seed=seed, cap=0, dry=dry, decisions=2560 if dry else 10240)
    require(read(d / "treatment.json") == asked, f"{d}: treatment mismatch")
    lessons, n = (624, 24) if dry else (20352, 120)
    with np.load(d / "lessons.npz") as log:
        require(not int(log["resume"]) if "resume" in log else True, f"{d}: resumed")
        require(float(log["cap"]) == 0 and not int(log["shortened"]) and not bool(log.get("last_round", False)), f"{d}: another treatment")
        series_ = {k: log[k] for k in ("push", "total", "reconstruction", "kl", "horizon", "moved")}
        require(all(v.shape == (lessons,) for v in series_.values()), f"{d}: expected {lessons} lessons")
        fell, skipped = collapsed(series_["push"]), int((~np.all([np.isfinite(v) for v in series_.values()], 0)).sum())
    last = read(d / "sight.json")
    require(Path(last["life"]) == d and last["thing"] == "ball" and last["moments"] == 90 and type(last["seen"]) in (int, float), f"{d}: wrong sight exam")
    seen = None
    if math.isfinite(last["seen"]):
        got, shown = last["seen_raw"]
        require(shown > 0 and round(got / shown, 4) == last["seen"], f"{d}: the rounded sight is not the raw one's")
        seen = got / shown                                        # the bar is asked of the unrounded number
    out = {"lessons": lessons, "collapse": fell, "seen": seen, "broke_down": seen is None or fell is not None, "lessons_without_a_number": skipped}      # WM2 refuses a lesson whose push is no number and stays whole: told, decides nothing
    out["sees"] = seen is not None and seen >= .5
    exam = read(d / "young.json")
    require(Path(exam["life"]) == d and exam["seed"] == 30 and exam["raised"] is False and exam["of"] == len(exam["each"]) == n and exam["lessons"] == lessons, f"{d}: wrong reach exam")
    good = all(type(x) in (int, float) and math.isfinite(x) and x >= 0 for x in exam["each"])
    out["distance_m"] = math.fsum(exam["each"]) / n if good else None
    if not good:
        out["no_distance"] = f"{sum(not (type(x) in (int, float) and math.isfinite(x) and x >= 0) for x in exam['each'])} of {n} distances are no numbers"
    return out


def reaches(pairs, names):
    """How much farther the second of each pair ended, pair by pair. One missing distance and nothing is said."""
    farther = {s: None if a["distance_m"] is None or b["distance_m"] is None else b["distance_m"] - a["distance_m"] for s, (a, b) in pairs.items()}
    missing = {s: {k: x["no_distance"] for k, x in zip(names, p) if "no_distance" in x} for s, p in pairs.items() if farther[s] is None}
    mean = None if missing else math.fsum(farther.values()) / len(farther)
    return dict(reach="indeterminate" if missing else "as well" if mean <= .02 + 1e-12 else "worse", farther_with_it_m=farther, mean_farther_m=mean, pairs_counted=len(farther) - len(missing), no_distance=missing)


def made_of(log):
    """Everything a life wrote down about how WM2 was made and taught, but where it was kept and its step size."""
    how = json.loads(str(log["how"]))
    require(len(how["adam"]) == 1 and how["model"] and how["code"], "the record does not say how the brain was made")
    argv = how["argv"]
    drop = {i for i, x in enumerate(argv) if x == "--out" or i and argv[i - 1] == "--out"}
    return dict(how, argv=[x for i, x in enumerate(argv) if i not in drop], adam={k: v for k, v in how["adam"][0].items() if k != "lr"}, model={k: v for k, v in how["model"].items() if k != "learning_rate"})


def first_seen(d):
    """The first of the brains kept every 1,000 lessons that sees; None = none did. Told, decides nothing."""
    asked = {}
    for f in (d / "snaps").glob("snap_*.json"):
        x, = read(f)
        asked[x["lesson"]] = x["seen"]
    require(sorted(asked) == list(range(0, 20001, 1000)), f"{d}: its sight was not asked every 1,000 lessons")
    return min((n for n, x in asked.items() if x >= .5), default=None)


def small_life(root):
    """GOV-039 8.28: five whole lives with WM2's step at 1e-4, each beside the life of the same seed at 3e-4 that GOV-038 3.18 lived, born with the eye that test chose."""
    chose = read(root / "eye_life_read/eye_life.json")
    require(chose["complete"] is True and type(chose["advance"]) is bool, "3.18 is not read whole")
    eye = "open" if chose["advance"] else "plain"
    rows, wrong, made = {}, {}, {}
    for s in (21, 22, 23, 24, 25):
        for arm, folder, step in (("usual", root / "eye_life" / eye, 3e-4), ("small", root / "small_life", 1e-4)):
            d = folder / f"plain_s{s}"
            try:
                rows.setdefault(str(s), {})[arm] = one_life(d, eye, s)
                with np.load(d / "lessons.npz") as log:
                    require(len(log["step_size"]) == 20352 and np.allclose(log["step_size"], step, rtol=1e-6), f"{d}: another step size")
                    made[arm, s] = made_of(log)
                rows[str(s)][arm]["first_seen"] = first_seen(d)
            except ERRORS as exc:
                wrong[f"{arm}_{s}"] = f"{type(exc).__name__}: {exc}"
        if ("usual", s) in made and ("small", s) in made and made["usual", s] != made["small", s]:
            wrong[f"pair_{s}"] = "the two differ in more than the step: " + ", ".join(k for k in made["usual", s] if made["usual", s][k] != made["small", s].get(k))
    out = {"complete": not wrong, "wrong": wrong, "eye": eye, "lives": rows}
    if wrong:
        return dict(out, open=False, verdict="inconclusive: records missing or not what they say", reach="indeterminate", advance=False)
    pairs = {s: (p["usual"], p["small"]) for s, p in rows.items()}
    sees = {k: sum(p[k]["sees"] for p in rows.values()) for k in ("usual", "small")}
    reach = reaches(pairs, ("usual", "small"))
    sound = not any(b["broke_down"] for _, b in pairs.values())
    sight = sound and sees["small"] >= sees["usual"] - 1  # lint: key-ok (local summary)
    passes = sight and reach["reach"] == "as well"  # lint: key-ok (local summary)
    return dict(out, open=True, verdict="as good" if passes else "undecided: a distance is missing" if sight and reach["reach"] == "indeterminate" else "not as good", advance=passes, ends_seeing=sees, sound=sound, **reach)


TRIO = {"calm_sort": True, "part_limit": 5.0, "trusted_parts": True}


def same_life(root):
    """GOV-039 8.40: do today's code without the cure and the twins' own code live the same life? The short life on the processor, which repeats: the old code twice, the new code without the cure (the same to the
    last bit), and the new code as it is (must differ, or the comparison could not see a difference)."""
    def lived(name):
        d = root / "same_life" / name / "plain_s20"
        with np.load(d / "lessons.npz") as log:
            return {k: log[k] for k in ("total", "reconstruction", "kl", "horizon", "push")}, [[x["return"], x["len"], x["steps"]] for x in map(json.loads, (d / "returns.jsonl").read_text().splitlines())], json.loads(str(log["how"]))["model"]
    old, new = lived("old"), lived("new")
    def same(a, b):
        return len(a[0]["push"]) == len(b[0]["push"]) == 624 and len(a[1]) > 0 and a[1] == b[1] and all(np.array_equal(a[0][k], b[0][k], equal_nan=True) for k in a[0])
    require(not any(new[2].get(k) for k in TRIO) and all(lived("cure")[2].get(k) == v for k, v in TRIO.items()), "the lives are not what they are named after")
    repeats, equal, notices = same(old, lived("again")), same(old, new), not same(new, lived("cure"))
    return {"open": True, "repeats": repeats, "same": repeats and equal and notices, "new_is_old": equal, "the_cure_shows": notices, "advance": repeats and equal and notices}


def safe_life(root):
    """GOV-039 8.40: five whole lives as SkyBot is born today (the cure is the default), each beside the life of the same seed that GOV-038 3.18 lived without it. Is anything lost for good? None of
    the twins was ever upset, so this can show harm and no help. Upsets that heal are told and decide nothing."""
    rows, wrong = {}, {}
    try:
        require(read(root / "safe_life_read/same_life.json")["same"] is True, "the twins' code and today's do not live the same life without the cure")
    except ERRORS as exc:
        wrong["same_life"] = f"{type(exc).__name__}: {exc}"
    for s in (21, 22, 23, 24, 25):
        made = {}
        for arm, folder in (("usual", root / "eye_life/plain"), ("cure", root / "safe_life")):
            d = folder / f"plain_s{s}"
            try:
                x = rows.setdefault(str(s), {})[arm] = one_life(d, "plain", s)
                with np.load(d / "lessons.npz") as log:
                    require(len(log["step_size"]) == 20352 and np.allclose(log["step_size"], 3e-4, rtol=1e-6), f"{d}: another step size")
                    require(limited(log, ("calm_sort", "trusted_parts")) is (arm == "cure"), f"{d}: with the wrong settings")
                    require(arm == "cure" or not any(json.loads(str(log["how"]))["model"].get(k) for k in TRIO), f"{d}: a twin with part of the cure")
                    made[arm] = made_of(log)
                    x["drawing_worst"], x["at"] = worst(log["reconstruction"])
                    if arm == "cure":
                        x["longest_hold"], x["held"] = longest(log), dict(zip(log["part_names"].tolist(), (log["part_held"] / 20352).round(4).tolist()))
                x["first_seen"] = first_seen(d)
                x["lost_sight"] = x["first_seen"] is not None and not x["sees"]
            except ERRORS as exc:
                wrong[f"{arm}_{s}"] = f"{type(exc).__name__}: {exc}"
        if len(made) == 2:                                        # another code folder (that is what same_life is for), switches the older code did not know yet, all off: nothing else
            a, b = ({**m, "code": None, "model": {k: v for k, v in m["model"].items() if k not in TRIO and v not in (0, False)}} for m in (made["usual"], made["cure"]))
            if a != b:
                wrong[f"pair_{s}"] = "the two differ in more than the cure: " + ", ".join(k for k in a if a[k] != b.get(k))
    out = {"complete": not wrong, "wrong": wrong, "lives": rows}
    if wrong:
        return dict(out, open=False, verdict="inconclusive: records missing or not what they say", advance=False)
    pairs = {s: (p["usual"], p["cure"]) for s, p in rows.items()}
    sees = {k: sum(p[k]["sees"] for p in rows.values()) for k in ("usual", "cure")}
    reach = reaches(pairs, ("usual", "cure"))
    far = reach["mean_farther_m"]
    lost = [s for s, p in rows.items() if p["cure"]["lost_sight"] or p["cure"]["seen"] is None]
    harms = bool(lost) or sees["cure"] < sees["usual"] - 1 or (far is not None and far > .06 + 1e-12)  # lint: key-ok (local summary)
    calm = not harms and reach["reach"] == "as well"
    both = [b["distance_m"] - a["distance_m"] for a, b in pairs.values() if a["sees"] and b["sees"]] if far is not None else []
    return dict(out, open=True, verdict="harm" if harms else "no harm seen" if calm else "unclear: five more seeds, both ways, on one code", advance=calm, ends_seeing=sees, sight_lost=lost,
                farther_where_both_see_m=math.fsum(both) / len(both) if both else None, **reach)


def eye_life(root, dry=False):
    """GOV-038 3.18: whole reaching lives born with wm2.open_eye and their twins without. Does it END seeing? `complete`: every record is there and is what it says.
    `verdict`: what the test found. `advance`: the only field that may release anything (--decide)."""
    rows, wrong = {}, {}
    for s in ((20,) if dry else (21, 22, 23, 24, 25)):
        for arm in (("open",) if dry else ("plain", "open")):
            try:
                rows.setdefault(str(s), {})[arm] = one_life(root / ("eye_life_dry" if dry else "eye_life") / arm / f"plain_s{s}", arm, s, dry)
            except ERRORS as exc:
                wrong[f"{arm}_{s}"] = f"{type(exc).__name__}: {exc}"
    out = {"complete": not wrong, "wrong": wrong, "lives": rows}
    if dry:
        x = rows.get("20", {}).get("open")
        ready = bool(x) and not x["broke_down"] and x["distance_m"] is not None
        return dict(out, open=not wrong, verdict="ready" if ready else "not ready", advance=ready)
    if wrong:                                                     # five matched pairs were registered: nothing is said on fewer
        return dict(out, open=False, verdict="inconclusive: records missing or not what they say", reach="indeterminate", advance=False)
    pairs = {s: (p["plain"], p["open"]) for s, p in rows.items()}
    sees = {"plain": sum(a["sees"] for a, _ in pairs.values()), "open": sum(b["sees"] for _, b in pairs.values())}
    only = {"open": [s for s, (a, b) in pairs.items() if b["sees"] and not a["sees"]], "plain": [s for s, (a, b) in pairs.items() if a["sees"] and not b["sees"]]}
    sound = not any(b["broke_down"] for _, b in pairs.values())
    helps = sound and sees["open"] >= 4 and sees["open"] - sees["plain"] >= 2  # lint: key-ok (local summary)
    reach = reaches(pairs, ("plain", "open"))
    verdict = "ceiling: the twins see by themselves" if sees["plain"] >= 4 else "helps" if helps else "does not help"  # lint: key-ok (local summary)
    return dict(out, open=True, verdict=verdict, helps=helps, advance=helps and reach["reach"] == "as well", ends_seeing=sees, sees_only_with=only, sound=sound, **reach)


def stay_pick(root, n=12000):
    """GOV-038 3.20.1, development: the smallest strength of `stay_self` whose newborn shares the scene out between its slots and still sees. Never a result."""
    rows = {}
    for w in (0, .01, .1, 1):
        d = root / f"w{w}"
        rows[w] = history(d, n, study=True)
        with np.load(d / "lessons.npz") as log:
            require(math.isclose(float(log["stay_self"]), w) and bool(log["open_eye"]) and bool(log["newborn"]), f"{d}: not the study it is named after")
            rows[w].update(seed=int(log["seed"]), life=str(log["life"]))
        asked = read(d / f"snap_{n}.slots.json")
        require(len(asked) == 1 and asked[0]["lesson"] == n and Path(asked[0]["brain"]).parent.name == d.name, f"{d}: another brain was asked")
        require((asked[0].get("moments"), asked[0].get("stretch")) == (150, 25), f"{d}: asked in another way")
        rows[w].update({k: metric(asked[0][k]) for k in ("seen", "seen_arm", "alone", "divided", "needs", "apart_last")})
    require(len({(x["seed"], x["life"]) for x in rows.values()}) == 1, "the four are not the same newborn in the same life")
    good = [w for w, x in rows.items() if w and x["divided"] >= .1 and x["seen"] >= max(.5, round(rows[0]["seen"] - .1, 6)) and x["finite"] and x["collapse"] is None]
    return {"open": True, "strengths": rows, "pick": good[0] if good else None, "advance": bool(good)}


def stay_long(root, n=12000):
    """GOV-038 3.20.3, development: three of `stay_pick`'s brains (beside it, in stay_card) taken up again for `n` lessons more. The same bars at the end; never a result."""
    rows, first = {}, root.parent / "stay_card"
    for w in (0, .01, .1):
        d, old = root / f"w{w}", first / f"w{w}"
        rows[w] = history(d, n, study=True)
        with np.load(d / "lessons.npz") as log, np.load(old / "lessons.npz") as born:
            require(math.isclose(float(log["stay_self"]), w) and bool(log["open_eye"]) and not bool(log["newborn"]), f"{d}: not the study it is named after")
            require(math.isclose(float(born["stay_self"]), w) and bool(born["newborn"]) and born["push"].shape == (n,) and str(born["life"]) == str(log["life"]), f"{old}: not the first half of {d}")
            rows[w].update(collapse=collapsed(np.concatenate((born["push"], log["push"]))), finite=rows[w]["finite"] and bool(np.isfinite(born["push"]).all()), seed=int(log["seed"]), life=str(log["life"]))

        def asked(folder, at):
            x = read(folder / f"snap_{at}.slots.json")
            require(len(x) == 1 and x[0]["lesson"] == at and Path(x[0]["brain"]) == folder / f"snap_{at}.pt" and (x[0].get("moments"), x[0].get("stretch")) == (150, 25), f"{folder}: another brain, or asked in another way")
            return {k: metric(x[0][k]) for k in ("seen", "seen_arm", "alone", "divided", "needs", "apart_last")}
        was, now = asked(old, n), asked(d, n)                     # asked again before its first lesson: is it the same brain?
        require(all(abs(was[k] - now[k]) <= .005 for k in was), f"{d}: did not begin as the brain that {old} ended as")
        rows[w].update(asked(d, 2 * n))
    require(len({(x["seed"], x["life"]) for x in rows.values()}) == 1, "the three were not studied alike")
    good = [w for w, x in rows.items() if w and x["divided"] >= .1 and x["seen"] >= max(.5, round(rows[0]["seen"] - .1, 6)) and x["finite"] and x["collapse"] is None]
    return {"open": True, "strengths": rows, "pick": good[0] if good else None, "advance": bool(good)}


def stay_after(root, n=12000):
    """GOV-038 3.20.4, development: the brain of strength 0 (stay_card/w0) that already sees, taught `stay_self` 0.01 for its second `n` lessons, beside its own second half without it (stay_long/w0)."""
    d, plain, first = root / "w0.01", root.parent / "stay_long/w0", root.parent / "stay_card/w0"
    logs = {}
    for name, f, w, newborn in (("first", first, 0, True), ("plain", plain, 0, False), ("after", d, .01, False)):
        with np.load(f / "lessons.npz") as log:
            require(math.isclose(float(log["stay_self"]), w) and bool(log["open_eye"]) and bool(log["newborn"]) == newborn and log["push"].shape == (n,), f"{f}: not the study it is taken for")
            logs[name] = {"push": log["push"], "from": (int(log["seed"]), str(log["life"]))}
    require(logs["plain"]["from"] == logs["after"]["from"] and logs["first"]["from"][1] == logs["after"]["from"][1], "the two halves were not studied alike")

    def asked(folder, at):
        x = read(folder / f"snap_{at}.slots.json")
        require(len(x) == 1 and x[0]["lesson"] == at and Path(x[0]["brain"]) == folder / f"snap_{at}.pt" and (x[0].get("moments"), x[0].get("stretch")) == (150, 25), f"{folder}: another brain, or asked in another way")
        return {k: metric(x[0][k]) for k in ("seen", "seen_arm", "alone", "divided", "needs", "apart_last")}
    was = asked(first, n)
    require(all(abs(was[k] - x[k]) <= .005 for x in (asked(d, n), asked(plain, n)) for k in was), "the three did not meet in one brain")
    end, control, push = asked(d, 2 * n), asked(plain, 2 * n), np.concatenate((logs["first"]["push"], logs["after"]["push"]))
    study = history(d, n, study=True)
    study["finite"] = study["finite"] and bool(np.isfinite(push).all())
    fell = collapsed(push)
    between = {str(at): asked(d, at) if (d / f"snap_{at}.slots.json").exists() else "not asked" for at in range(n + n // 4, 2 * n, n // 4)}      # told, decides nothing
    good = end["divided"] >= .1 and end["seen"] >= max(.5, round(control["seen"] - .1, 6)) and study["finite"] and fell is None
    return {"open": True, "after": end, "control": control, "between": between, "collapse": fell, "finite": study["finite"], "hardest_push": float(push[n:].max()), "pushes_above_10": int((push[n:] > 10).sum()), "advance": bool(good)}


USUAL = {"birth": 3e-4, "right": 3e-4}
SLOW = ("slowA_s5", "slowB_s5", "slowC_s5", "slow_s6", "slow_s7")
EYES = ("eyeA_s5", "eyeB_s5", "eyeC_s5", "eye_s6", "eye_s7")


def lamp_link(path, name):
    exam = read(path)
    for field in ("right_memory", "quiet_memory", "wrong_memory"):
        require(exam[field]["cases"] > 0, f"{name}: empty {field}")
    a, b = (exam[k]["lamp_foreseen"] for k in ("right_memory", "quiet_memory"))
    require(type(a) in (int, float) and type(b) in (int, float), f"{name}: no link")
    require(not math.isfinite(a - b) or abs(a - b - exam["link"]) <= .0002, f"{name}: inconsistent link")
    return round(a - b, 4)


def lamp_brain(root, name, eye, steps):
    """One brain's two studies in the lamp room and what it can do after them. `steps`: the step size of every lesson of each study."""
    d, out = root / name, {}
    for part, words in (("birth", "study"), ("right", "learn")):
        lamp = read(d / f"{part}_sees.json")
        require(Path(lamp["brain"]) == d / f"{part}.pt" and lamp["cases"] == 40 and type(lamp["lamp_seen"]) in (int, float), f"{name}: wrong lamp exam after {part}")
        with np.load(d / f"{part}.npz") as log:
            how, g = json.loads(str(log["how"])), log["push"]
            require(len(g) == 20000 and not int(log["resume"]) and float(log["cap"]) == 0 and not bool(log["last_round"]) and np.allclose(log["step_size"], steps[part], rtol=1e-6), f"{name}: {part} is another study")
            require(how["model"]["open_eye"] is eye and how["grad_clip"] == 100 and words in how["argv"], f"{name}: {part} was taught in another way")
            told = how["argv"][how["argv"].index(words):]
            given = {k: told[told.index(k) + 1] if k in told else None for k in ("--seed", "--moments", "--steps", "--out", "--batch", "--session", "--way", "--wm", "--delay")}
            meant = {"--seed": name[-1], "--moments": "20000", "--steps": "20000", "--out": str(d / f"{part}.pt"), "--batch": None, "--session": "1" if part == "birth" else None,
                     "--way": None if part == "birth" else "right", "--wm": None if part == "birth" else str(d / "birth.pt"), "--delay": None if part == "birth" else "100"}
            require(given == meant and how["model"].get("record") is True, f"{name}: {part} was another lesson: " + ", ".join(k for k in meant if given[k] != meant[k]))
            whole = all(np.isfinite(log[k]).all() for k in ("push", "total", "reconstruction", "kl", "horizon")) and bool(np.isfinite(log["moved"][::10]).all())
        g = np.nan_to_num(g, nan=1e30, posinf=1e30)
        out[part] = {"collapse": collapsed(g), "whole": bool(whole), "lamp_seen": lamp["lamp_seen"], "hardest_push": float(g.max()), "pushes_above_10": int((g > 10).sum())}
    link = lamp_link(d / "foresee.json", name)
    sees = out["right"]["lamp_seen"]                            # no finite number is an outcome here: such a brain does not see, or has no link
    out.update(link=link, calm=all(out[p]["whole"] and out[p]["collapse"] is None for p in ("birth", "right")), sees=bool(math.isfinite(sees) and sees >= .8), linked=bool(math.isfinite(link) and link >= .5))
    return out


def lamp_eye(root):
    """GOV-039 8.29: five brains born in the lamp room with the opened eye, then the `right` study, both at the usual step. Every bar is asked of both studies of a brain.
    `control`: one more birth of seed 5 with the usual eye, told beside, deciding nothing."""
    rows, wrong, control = {}, {}, None
    for name in EYES:
        try:
            rows[name] = lamp_brain(root, name, True, USUAL)
        except ERRORS as exc:
            wrong[name] = f"{type(exc).__name__}: {exc}"
    try:
        control = lamp_brain(root, "usual_s5", False, USUAL)
    except ERRORS as exc:
        control = {"missing": f"{type(exc).__name__}: {exc}"}
    missed = [k for k, x in rows.items() if not (x["calm"] and x["sees"] and (x["linked"] or k.endswith("_s5")))]
    verdict = "fails" if missed else "inconclusive: records missing or not what they say" if wrong else "passes"
    return {"open": bool(missed) or not wrong, "complete": not wrong, "wrong": wrong, "verdict": verdict, "advance": verdict == "passes", "missed": missed, "brains": rows, "control": control}


CURED = ("safeA_s5", "safeB_s5", "safeC_s5", "safe_s6", "safe_s7")


def longest(log, give=0.0, limit=5.0, window=100):
    """The most lessons in a row one part was held for, and which: from the written pushes, by the trusted rule."""
    push = log["part_push"][int(log["resume"]):]
    past, now, best = np.full((window, push.shape[1]), -1.0), np.zeros(push.shape[1], int), np.zeros(push.shape[1], int)
    for row in push[np.isfinite(push).all(1)].astype(float):
        middle = np.median(past, axis=0)
        over = (past.min(0) >= 0) & (middle > 0) & (row > limit * middle)
        now = np.where(over, now + 1, 0)
        best = np.maximum(best, now)
        past = np.where(over & (not give), past, np.vstack((past[1:], np.where(over, give * middle, row))))
    return [int(best.max()), str(log["part_names"][int(best.argmax())])]


def lamp_safe(root):
    """GOV-039 8.37: five brains born with calm_sort, part_limit 5 and the trusted history, then the `right` study with the same three. A newborn's pushes are all hard, so its birth is asked by its drawing,
    its numbers and its sight; the study after it by 8.36's whole bar on harm. At least four of the five link."""
    rows, wrong = {}, {}
    for name in CURED:
        try:
            x = lamp_brain(root, name, False, USUAL)
            for part in ("birth", "right"):
                with np.load(root / name / f"{part}.npz") as log:
                    require(limited(log, ("calm_sort", "trusted_parts")), f"{name}: {part} without the three")
                    h, n = harm(log), len(log["push"])
                    x[part].update(drawing_worst=h["drawing_worst"], at=h["at"], pushes_of_10=h["pushes_of_10"], longest_hold=longest(log),
                                   harmed=h["harmed"] if part == "right" else bool(h["drawing_worst"] >= 5 or not h["whole"]), held={k: round(int(v) / n, 4) for k, v in zip(log["part_names"].tolist(), log["part_held"].tolist())})
            seen = x["birth"]["lamp_seen"]
            x["born_seeing"] = bool(math.isfinite(seen) and seen >= .8)
            rows[name] = x
        except ERRORS as exc:
            wrong[name] = f"{type(exc).__name__}: {exc}"
    missed = [k for k, x in rows.items() if x["birth"]["harmed"] or x["right"]["harmed"] or not (x["born_seeing"] and x["sees"])]
    unlinked = [k for k, x in rows.items() if not x["linked"]]
    failed = bool(missed) or len(unlinked) > 1
    verdict = "fails" if failed else "inconclusive: records missing or not what they say" if wrong else "passes"
    return {"open": failed or not wrong, "complete": not wrong, "wrong": wrong, "verdict": verdict, "advance": verdict == "passes", "missed": missed, "unlinked": unlinked, "brains": rows}


def lamp_slow(root):
    """GOV-039 8.30: 8.29's five brains again, the usual step for their first 10,000 lessons and 1e-4 for every one after, the whole `right` study included. The untouched brains beside them are 8.29's own.
    The bars of 8.29, and one for learning something new when slowed: the link, in at least two of seed 5's three brains as well."""
    steps = {"birth": np.where(np.arange(20000) < 10000, 3e-4, 1e-4), "right": 1e-4}
    rows, wrong = {}, {}
    for name in SLOW:
        try:
            x = rows[name] = lamp_brain(root, name, True, steps)  # kept at once: what follows is told only and must not hide a miss
            fell = x["birth"]["collapse"]
            x["fell"] = [w for w, yes in (("birth, before the change", fell is not None and fell < 10000), ("birth, after the change", fell is not None and fell >= 10000), ("right", x["right"]["collapse"] is not None)) if yes]
            with np.load(root / name / "birth.npz") as log:
                m = log["moved"][::10]                            # did the smaller step reach WM2? how far a lesson moved it, just before and just after
            x["moved"] = [float(np.median(m[900:1000])), float(np.median(m[1000:1100]))]
            x["link_before"] = lamp_link(root / name / "foresee_birth.json", name)
        except ERRORS as exc:
            wrong[name] = f"{type(exc).__name__}: {exc}"
    missed = [k for k, x in rows.items() if not (x["calm"] and x["sees"] and (x["linked"] or k.endswith("_s5")))]
    unlinked = [k for k, x in rows.items() if k.endswith("_s5") and not x["linked"]]
    if len(unlinked) > 1:
        missed += [k for k in unlinked if k not in missed]
    verdict = "fails" if missed else "inconclusive: records missing or not what they say" if wrong else "passes"
    return {"open": bool(missed) or not wrong, "complete": not wrong, "wrong": wrong, "verdict": verdict, "advance": verdict == "passes", "missed": missed,
            "calm_births": sum(x["birth"]["collapse"] is None and x["birth"]["whole"] for x in rows.values()), "brains": rows}


def finite(x):
    """A number that is none (an exploded push) is written as null. The verdicts beside it were made on the number itself."""
    if isinstance(x, dict):
        return {k: finite(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [finite(v) for v in x]
    return None if isinstance(x, float) and not math.isfinite(x) else x


def main():
    stages = dict(stay_pick=stay_pick, stay_long=stay_long, stay_after=stay_after, lamp_eye=lamp_eye, lamp_slow=lamp_slow, stability=stability, last_round=last_round, calm_sort=calm_sort, calm_study=calm_study, part_limit=part_limit, lamp_safe=lamp_safe, part_study=part_study, both_study=both_study, safe_study=safe_study, round_study=round_study, vision=vision, harder=harder, eye=eye, small_step=small_step, eye_life=eye_life, small_life=small_life, safe_life=safe_life, same_life=same_life, eye_dry=lambda root: eye_life(root, True), curiosity=curiosity, dry=lambda root: reach(root, True), reach=reach)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=stages)
    ap.add_argument("root", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--decide", action="store_true", help="exit 0 only when the result allows the next step (`advance`). Without it exit 0 says that the report is whole, and nothing about what it found")
    a = ap.parse_args()
    try:
        result = stages[a.stage](a.root.resolve())
    except ERRORS as exc:
        result = {"open": False, "error": str(exc)}
    result = finite(result)
    save(a.out, dict(result, stage=a.stage))
    print(a.stage, json.dumps(result), flush=True)
    if "error" in result:
        return 2
    if a.decide:
        return int(result.get("advance") is not True)             # a stage that knows no `advance` releases nothing
    return int(not result["open"])


if __name__ == "__main__":
    sys.exit(main())
