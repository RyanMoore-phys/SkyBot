"""GOV-039 8.23, GOV-038 3.14. A failed study must not release another wave. Test the recorded shapes and falsify each gate."""
import json
from pathlib import Path
import sys
import tempfile
import numpy as np

sys.path[:0] = [".", "tools", "tools/devworld"]
import learning_checks as C  # noqa: E402


def write(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(data))


def history(d, n, cap, step=None):
    d.mkdir(exist_ok=True, parents=True)
    v = np.ones(n)
    v[234] = 3 if cap else 5
    if step is not None:
        v[234] = step
    fields = {k: np.ones(n) for k in ("total", "reconstruction", "kl", "horizon", "step_size", "clock", "push")}
    np.savez(d / "lessons.npz", **fields, moved=v, cap=3 if cap else 0, shortened=int(cap and v[234] == 3))


def pushes(n, first=0, held=None, quiet=False):
    """What the recorder writes with wm2.part_limit on: here three lessons that push the eye 50 times too hard, and a refused one (no numbers) in the hundred before them. `held` = what WM2 is made to claim instead."""
    x = np.full((n, 11), np.nan, np.float32)
    x[first:] = 1.0
    x[[first + 300, first + 310, first + 320], 0] = 1.0 if quiet else 50.0
    x[first + 250] = np.nan
    count = np.zeros(11, int)
    count[0] = held if held is not None else 3 * int(not quiet)
    return dict(part_push=x, part_held=count, part_names=("eye", "eye_out", "sort", "sort_gru", "sort_mlp", "start", "predict", "told", "draw", "scene", "heads"))


def sight(life, value):
    return dict(life=str(life), moments=90, thing="ball", seen=value, seen_raw=[value * 520.0, 520.0], blind=value < .25)


def series(d, life, start, peak):
    for i in range(start, start + 20001, 1000):
        write(d / f"snap_{i}.json", [dict(sight(life, 1.0 if i == start else peak), lesson=i)])


with tempfile.TemporaryDirectory() as td:
    root = Path(td)
    for name in C.CAP:
        d = root / "lesson_watch" / name
        history(d, 20000, True)
        write(d / "sees.json", dict(brain=str(d / "wm.pt"), cases=40, lamp_seen=.8))
        mem = dict(cases=136, lamp_foreseen=.2, middle=.1, error=.001)
        link = -.1 if name.endswith("s5") else .5
        exam = dict(right_memory=dict(mem, lamp_foreseen=.2+link), quiet_memory=mem, wrong_memory=mem, link=link)
        write(d / "foresee.json", exam)
    score = C.stability(root)
    assert score["open"] and score["trials"]["cap_s6"]["at_bound_estimate"] == 1
    write(d / "foresee.json", dict(exam, link=.4999))
    with np.testing.assert_raises(ValueError):
        C.stability(root)
    write(d / "foresee.json", dict(exam, right_memory=dict(mem, lamp_foreseen=.6999), link=.4999))
    assert not C.stability(root)["open"]
    write(d / "foresee.json", exam)
    write(d / "sees.json", dict(brain=str(d / "wm.pt"), cases=40, lamp_seen=.7999))
    assert not C.stability(root)["open"]
    history(d, 20000, True, 3.01)
    with np.testing.assert_raises_regex(ValueError, "step exceeded"):
        C.stability(root)
    print("A  all five lamp exams, both link controls, actual step bound")
    def study(name, peak):
        path, first = C.SOURCES[name]
        d = root / "study_on" / name
        history(d, 20000, False)
        series(d, root / path, first, peak)
    for name in C.SOURCES:
        study(name, .1)
    assert not C.vision(root)["open"]
    study("control_p9", .5)
    assert C.vision(root)["diagnosis"] == "stuck"
    study("blind_s4", .5)
    study("blind_w6", .25)
    assert C.vision(root)["diagnosis"] == "mixed"
    study("blind_w6", .5)
    assert C.vision(root)["diagnosis"] == "slow"
    def twin(name, sees_at, look=1.4, drawing=1.0, last=.8):
        path, first = C.SOURCES[name]
        d = root / "study_on" / ("hard_" + name)
        history(d, 20000, False)
        with np.load(d / "lessons.npz") as log:
            np.savez(d / "lessons.npz", **{**log, "look": np.full(20000, look * drawing), "reconstruction": np.full(20000, drawing)})
        series(d, root / path, first, .1)
        for i in range(sees_at, 20001, 1000):
            write(d / f"snap_{first + i}.json", [dict(sight(root / path, last if i == 20000 else .8), lesson=first + i)])
    for name in C.SOURCES:                                        # the untouched studies: only the control comes to see
        study(name, .5 if name == "control_p9" else .1)
        twin(name, 6000)
    assert C.harder(root)["helps"] and C.harder(root)["studies"]["blind_s4"]["harder"]["sees_after"] == 6000
    twin("blind_s4", 21000); assert C.harder(root)["helps"]       # 2 of 3 are enough
    twin("blind_y6", 21000); assert not C.harder(root)["helps"]
    twin("blind_y6", 6000, last=.4); assert not C.harder(root)["helps"]      # it saw, and lost it again
    twin("blind_y6", 6000); twin("control_p9", 6000, drawing=1.11); assert not C.harder(root)["helps"]
    twin("control_p9", 6000, drawing=1.10); assert C.harder(root)["helps"]
    study("blind_y6", .5); assert not C.harder(root)["helps"]     # its untouched twin sees at once: nothing gained
    twin("control_p9", 6000, look=1.0)
    with np.testing.assert_raises_regex(ValueError, "no effect"):
        C.harder(root)
    print("B2 looking harder: sooner than its own twin in 2 of 3, kept to the end, no worse drawing, and the switch must have worked")
    (root / "study_on/blind_w6/snap_39000.json").unlink()
    with np.testing.assert_raises(FileNotFoundError):
        C.vision(root)
    print("B  initial sight cannot pass the control, boundaries, missing later checkpoint")
    bad = dict(version=3, toys="rich", valid=True, seeds=["11", "12", "13"], void={}, ceiling=[], steers=False, pays_off=False, disposition="fail")
    rich = root / "play_rich4/score.json"
    with np.testing.assert_raises(FileNotFoundError):
        C.curiosity(root)
    for wrong in (dict(ceiling=["11"]), dict(version=2), dict(toys="lamps"), dict(steers=True, pays_off=True)):
        write(rich, dict(bad, **wrong))
        with np.testing.assert_raises(ValueError):
            C.curiosity(root)
    write(rich, dict(bad, steers=True))
    assert C.curiosity(root) == {"open": True, "results": {"rich": "fail"}}
    print("C  valid negative, absent result and inconclusive ceiling differ")
    for seed in (5, 6, 7):
        for arm in ("plain", "cap"):
            d = root / "reach_cap" / arm / f"plain_s{seed}"
            cap = arm == "cap"
            history(d, 20352, cap)
            series(d / "snaps", d, 0, .6)
            write(d / "sight.json", sight(d, .6))
            write(d / "treatment.json", dict(seed=seed, cap=3 if cap else 0, dry=False, decisions=10240))
            write(d / "young.json", dict(life=str(d), seed=30, raised=False, of=120, each=[.08 if cap else .15]*120,
                                         final_m=.08 if cap else .15, lessons=20352, touched=100, **{"within_0.10": 120 if cap else 0}))
    assert C.reach(root)["favourable"]
    write(d / "snaps/snap_4000.json", [dict(sight(d, .25), blind=True, lesson=4000)])
    r = C.reach(root)
    assert r["void"] == {"7": ["cap"]} and r["favourable"] is None
    (d / "young.json").unlink()
    r = C.reach(root)
    assert not r["open"] and r["void_counts"] == {"plain": 0, "cap": 1} and "error" in r["pairs"]["7"]["cap"]
    print("D  losing sight and regaining it still voids the pair")
    for arm in ("plain", "cap"):
        d = root / "reach_cap_dry" / arm / "plain_s6"
        history(d, 624, arm == "cap")
        write(d / "snaps/snap_0.json", [dict(sight(d, 0), lesson=0)])
        write(d / "sight.json", sight(d, 0))
        write(d / "treatment.json", dict(seed=6, cap=3 if arm == "cap" else 0, dry=True, decisions=2560))
        write(d / "young.json", dict(life=str(d), seed=30, raised=False, of=24, each=[.2]*24,
                                     final_m=.2, lessons=624, touched=20, **{"within_0.10": 0}))
    assert C.reach(root, True)["open"]
    history(d, 624, True, 1)
    assert not C.reach(root, True)["open"]
    print("E  the dry arm must shorten a step, sight at birth is descriptive")
with tempfile.TemporaryDirectory() as td:
    root, rng = Path(td), np.random.default_rng(0)
    def trial(name, way, kl=1.0, jump=0.0, at=600, long=40, total=1.0, on=None, first=None):
        first = C.ROUND[name] if first is None else first
        n = min(C.ROUND[name] + 1500, 20000)
        g, blank = rng.uniform(.4, .6, n), np.full(n, np.nan)
        if jump:
            g[first + at:first + at + long] = jump
        if way == "asis":
            g[:first] = np.nan                                    # the older recorder kept no history of the parent
        def late(v):
            x = blank.copy(); x[first:] = v
            return x
        d = root / "lesson_watch" / f"rem_{name}_{way}_s5"
        d.mkdir(parents=True, exist_ok=True)
        np.savez(d / "lessons.npz", push=g, kl=late(kl), total=late(total), moved=late(.02), **({} if way == "asis" else {"last_round": way == "round" if on is None else on}))
    for k in C.ROUND:
        trial(k, "asis", jump=50.0), trial(k, "round")
    assert C.last_round(root)["open"]
    trial("B9500", "round", jump=5.0); assert not C.last_round(root)["open"]          # one collapse is enough to close it
    trial("B9500", "round", jump=12.0, at=100); assert not C.last_round(root)["open"]
    trial("B9500", "round", kl=1.3); assert C.last_round(root)["open"]                # one noisy start of three
    trial("A19000", "round", kl=1.3); assert not C.last_round(root)["open"]           # calm, but it learns worse
    trial("A19000", "round")
    for bad in (dict(on=False), dict(total=2.0)):                 # the switch was off; not the same brain and lesson
        trial("B9500", "round", **bad)
        with np.testing.assert_raises(ValueError):
            C.last_round(root)
    trial("B9500", "round"); trial("B9500", "asis")
    with np.testing.assert_raises(ValueError):                    # an untouched study that stays calm tells nothing
        C.last_round(root)
    json.dumps((trial("B9500", "asis", jump=50.0), C.last_round(root))[1])
    def calm(name, on=True, also=False, more=None, model=None, clip=100.0, eps=1e-8, **k):                     # GOV-039 8.32: the same bars, and the switch is read from the study's own settings
        trial(name, "calm", on=also, **k)
        f = root / "lesson_watch" / f"rem_{name}_calm_s5" / "lessons.npz"
        with np.load(f) as log:
            z = dict(log)
        np.savez(f, **{**z, **dict(resume=C.ROUND[name], cap=0, shortened=0, step_size=np.full(len(z["push"]), 3e-4)), **(more or {})},
                 how=json.dumps({"model": {"calm_sort": on, **(model or {})}, "grad_clip": clip, "adam": [{"eps": eps}]}))
    for k in C.ROUND:
        calm(k)
    assert C.calm_sort(root)["open"]
    calm("C15500", jump=50.0); assert not C.calm_sort(root)["open"]
    for bad in (dict(on=False), dict(also=True), dict(total=2.0), dict(more={"cap": 3.0}), dict(more={"step_size": np.full(17000, 1e-4)}), dict(clip=2.0), dict(eps=1e-6), dict(model={"open_eye": True})):
        calm("C15500", **bad)
        with np.testing.assert_raises(ValueError):
            C.calm_sort(root)
    with np.load(root / "lesson_watch" / "rem_A19000_asis_s5" / "lessons.npz") as log:
        assert not C.limited(log) and not C.calmly(log)           # an untouched record is untouched for both
    def part(name, model=None, held=None, more=None, clip=100.0, quiet=False, **k):        # GOV-039 8.33: the same bars; the switch, its value and that it acted are read from the study's own record
        trial(name, "part", on=False, **k)
        f = root / "lesson_watch" / f"rem_{name}_part_s5" / "lessons.npz"
        with np.load(f) as log:
            z = dict(log)
        np.savez(f, **{**z, **pushes(len(z["push"]), C.ROUND[name], held, quiet), **dict(resume=C.ROUND[name], cap=0, shortened=0, step_size=np.full(len(z["push"]), 3e-4)), **(more or {})},
                 how=json.dumps({"model": {"part_limit": 5.0, **(model or {})}, "grad_clip": clip, "adam": [{"eps": 1e-8}]}))
    for k in C.ROUND:
        part(k)
    r = C.part_limit(root); assert r["open"] and r["held"]["rem_B9500_part_s5"]["eye"] == round(3 / 1500, 4) and r["held"]["rem_B9500_part_s5"]["draw"] == 0, r
    part("B9500", jump=50.0, long=3); r = C.part_limit(root); assert r["open"] and r["starts"]["B9500"]["hardest"] == 50, "a hard push that was held is no miss"
    trial("B9500", "round", jump=50.0, long=3); assert not C.last_round(root)["open"]; trial("B9500", "round")      # FALSIFIER: without a limit for the parts it is one
    for bad in (dict(jump=50.0), dict(kl=1.3)):
        for k in C.ROUND:
            part(k, **bad)
        assert not C.part_limit(root)["open"], bad
    for k in C.ROUND:
        part(k)
    for bad in (dict(model={"trusted_parts": True}), dict(model={"part_limit": 0.0}), dict(model={"part_limit": 10.0}), dict(model={"calm_sort": True}), dict(held=7), dict(quiet=True), dict(more={"cap": 3.0}), dict(clip=2.0), dict(total=2.0)):
        part("C15500", **bad)
        with np.testing.assert_raises(ValueError):
            C.part_limit(root)
    print("E  the last round: calm AND no worse at foreseeing, the switch on, the same brain, a start that does collapse")
with tempfile.TemporaryDirectory() as td:
    root = Path(td)
    def full(name, on=True, seen=.8, link=.5, push=None):
        d = root / "lesson_watch" / name
        history(d, 20000, False)
        with np.load(d / "lessons.npz") as log:
            z = dict(log)
        z["moved"] = np.where(np.arange(20000) % 10 == 0, 1.0, np.nan)        # as the recorder writes it without a cap
        if push:
            z["push"][9000:9040] = push
        np.savez(d / "lessons.npz", **{**z, "last_round": on})
        write(d / "sees.json", dict(brain=str(d / "wm.pt"), cases=40, lamp_seen=seen))
        mem = dict(cases=136, lamp_foreseen=.2, middle=.1, error=.001)
        write(d / "foresee.json", dict(right_memory=dict(mem, lamp_foreseen=.2 + link), quiet_memory=mem, wrong_memory=mem, link=link))
    for k in C.FULL:
        full(k)
    assert C.round_study(root)["open"]
    for bad in (dict(seen=.79), dict(link=.49), dict(push=50.0)):  # blind; calm, but the link was not learned; a collapse
        full("round_s7", **bad); assert not C.round_study(root)["open"], bad
    full("round_s7", on=False)
    with np.testing.assert_raises_regex(ValueError, "without the switch"):
        C.round_study(root)
    print("F  the last round's full studies: the recorder's own shape, the switch on, no collapse, the lamp seen, the link learned")
with tempfile.TemporaryDirectory() as td:
    root = Path(td)
    def eye(folder, source, first, n, sees_at, on, newborn, last=.8, drawing=1.0, push=None, seed=1):
        d = root / "study_on" / folder
        history(d, n, False)
        with np.load(d / "lessons.npz") as log:
            z = dict(log)
        z["reconstruction"] = np.full(n, drawing)
        if push:
            z["push"][9000:9040] = push
        np.savez(d / "lessons.npz", **z, open_eye=on, newborn=newborn, seed=seed, life="/lab/runs/" + source, harder=0.0)
        for i in range(0, n + 1, 1000):
            v = 0.0 if sees_at is None or i < sees_at else last if i == n else .8
            write(d / f"snap_{first + i}.json", [dict(sight(root / source, v), lesson=first + i)])
    for k in ("blind_w6", "blind_y6"):
        eye("eye_" + k, *C.SOURCES[k], 20000, 4000, True, False)
    def twins(s, plain=9000, opened=2000, broke=None, **k):
        k.setdefault("seed", s)
        eye(f"born_plain_{s}", "watched_reach/plain_s6", 0, 12000, plain, False, True, seed=s, push=broke)
        eye(f"born_open_{s}", "watched_reach/plain_s6", 0, 12000, opened, k.pop("on", True), True, **k)
    for s in (1, 2, 3):
        twins(s)
    r = C.eye(root); assert r["opens_closed_eyes"] and r["newborns_see_sooner"]
    twins(2, plain=None); assert C.eye(root)["newborns_see_sooner"]
    for bad in (dict(plain=4000), dict(opened=7000, plain=None), dict(opened=None), dict(last=.4), dict(drawing=1.2), dict(push=50.0)):
        twins(2, **bad); assert not C.eye(root)["newborns_see_sooner"], bad
    for wrong, why in ((dict(on=False), "not the study"), (dict(seed=1), "not the study"), (dict(broke=50.0, plain=None), "compares nothing")):
        twins(2, **wrong)
        with np.testing.assert_raises_regex(ValueError, why):
            C.eye(root)
    twins(2); eye("eye_blind_y6", *C.SOURCES["blind_y6"], 20000, None, True, False)
    r = C.eye(root); assert not r["opens_closed_eyes"] and r["newborns_see_sooner"]
    json.dumps(r)
    print("G  the opened eye: both closed eyes, sooner than its twin in 3 of 3, kept to the end, no worse, no collapse, the switch on")
with tempfile.TemporaryDirectory() as td:
    root = Path(td).resolve()                                     # the command line resolves it too
    def small(name, link=.6, lamp=.9, step=1e-4, push=None, last_round=False, calm=False, clip=100.0, part=0.0, held=None, quiet=False, trusted=False, drawn=None):
        d = root / "lesson_watch" / name
        history(d, 20000, False)
        with np.load(d / "lessons.npz") as log:
            z = dict(log)
        z["step_size"] = np.full(20000, step)
        z.update(resume=z.get("resume", 0), cap=z.get("cap", 0), shortened=z.get("shortened", 0))   # the recorder always writes them
        if push:
            z["push"][15000:15040] = push
        if drawn:
            z["reconstruction"] = np.array(z["reconstruction"], float); z["reconstruction"][15000:15000 + drawn[1]] *= drawn[0]
        np.savez(d / "lessons.npz", **z, last_round=last_round, **(pushes(20000, 0, held, quiet) if part else {}), how=json.dumps({"model": {"calm_sort": calm, "part_limit": part, **({"trusted_parts": True} if trusted else {})}, "grad_clip": clip, "adam": [{"eps": 1e-8}]}))
        write(d / "sees.json", dict(brain=str(d / "wm.pt"), cases=40, lamp_seen=lamp))
        mem = dict(cases=136, lamp_foreseen=.2, middle=.1, error=.001)
        write(d / "foresee.json", dict(right_memory=dict(mem, lamp_foreseen=.2 + link), quiet_memory=mem, wrong_memory=mem, link=round(link, 4)))
    for name in C.SMALL:
        small(name, link=.6 if name in ("lr_s6", "lr_s7") else .1)
    assert C.small_step(root)["advance"]
    import shutil
    small("lrA_s5", push=float("nan")); shutil.move(root / "lesson_watch/lr_s7", root / "aside")
    try:
        C.small_step(root); raise SystemExit("a missing study was not told")
    except FileNotFoundError:
        pass
    shutil.move(root / "aside", root / "lesson_watch/lr_s7"); r = C.small_step(root); assert r["verdict"] == "fails" and list(r["broke_down"]) == ["lrA_s5"]
    small("lrA_s5", link=.1)
    for bad in (dict(link=.4), dict(lamp=.7), dict(push=50.0), dict(push=float("nan")), dict(lamp=float("nan"))):
        small("lr_s7", **bad); r = C.small_step(root); assert r["complete"] and r["verdict"] == "fails" and not r["advance"], bad
    for wrong in (dict(step=3e-4), dict(last_round=True)):
        small("lr_s7", **wrong)
        with np.testing.assert_raises_regex(ValueError, "small step alone"):
            C.small_step(root)
    for name in C.CALM:
        small(name, link=.1 if name == "calmA_s5" else .6, step=3e-4, calm=True)
    r = C.calm_study(root); assert r["advance"] and r["seed_5_linked"] == 2, r
    small("calmB_s5", link=.1, step=3e-4, calm=True)
    r = C.calm_study(root); assert not r["advance"] and r["verdict"] == "fails", "calm, and seed 5 no longer learns the link"
    small("calmB_s5", step=3e-4, calm=True)
    for bad in (dict(link=.4), dict(lamp=.7), dict(push=50.0), dict(push=float("nan"))):
        small("calm_s7", **{**dict(step=3e-4, calm=True), **bad}); assert not C.calm_study(root)["advance"], bad
    for wrong in (dict(step=1e-4, calm=True), dict(step=3e-4), dict(step=3e-4, calm=True, last_round=True)):
        small("calm_s7", **wrong)
        with np.testing.assert_raises_regex(ValueError, "calm_sort"):
            C.calm_study(root)
    small("calm_s7", step=3e-4, calm=True, clip=2.0)
    with np.testing.assert_raises_regex(ValueError, "only thing changed"):
        C.calm_study(root)
    for name in C.PART:
        small(name, step=3e-4, part=5.0)
    r = C.part_study(root); assert r["advance"] and r["held"]["part_s6"]["eye"] == round(3 / 20000, 4), r
    small("part_s6", step=3e-4, part=5.0, quiet=True); assert C.part_study(root)["advance"], "a brain that never needed the limit is a result, not a fault"
    for name in C.PART:
        small(name, step=3e-4, part=5.0, quiet=True)
    with np.testing.assert_raises_regex(ValueError, "never acted"):
        C.part_study(root)
    for name in C.PART:
        small(name, step=3e-4, part=5.0)
    small("partC_s5", step=3e-4, part=5.0, link=.1); assert C.part_study(root)["advance"]
    small("partB_s5", step=3e-4, part=5.0, link=.1); assert C.part_study(root)["verdict"] == "fails"
    small("partB_s5", step=3e-4, part=5.0)
    for bad in (dict(link=.4), dict(lamp=.7), dict(push=50.0), dict(push=float("nan"))):
        small("part_s7", **{**dict(step=3e-4, part=5.0), **bad}); assert not C.part_study(root)["advance"], bad
    for wrong in (dict(step=3e-4), dict(step=3e-4, part=10.0), dict(step=3e-4, part=5.0, calm=True), dict(step=1e-4, part=5.0), dict(step=3e-4, part=5.0, held=9)):
        small("part_s7", **wrong)
        with np.testing.assert_raises(ValueError):
            C.part_study(root)
    for name in C.BOTH:                                           # GOV-039 8.34: the two together; either alone is another cure
        small(name, step=3e-4, part=5.0, calm=True)
    r = C.both_study(root); assert r["advance"] and r["held"]["both_s6"]["eye"] > 0, r
    small("bothA_s5", step=3e-4, part=5.0, calm=True, push=50.0); assert not C.both_study(root)["advance"]
    small("bothA_s5", step=3e-4, part=5.0, calm=True)
    for wrong in (dict(calm=True), dict(part=5.0), dict(part=5.0, calm=True, last_round=True), dict(part=5.0, calm=True, held=9)):
        small("both_s7", **{"step": 3e-4, **wrong})
        with np.testing.assert_raises(ValueError):
            C.both_study(root)
    x = np.ones(20000); x[9000:9040] = 4.0; assert C.worst(x) == (4.0, 8991) or C.worst(x)[0] == 4.0
    x[9000:9040] = 1; x[9000:9008] = 1e9; assert C.worst(x)[0] == 1.0, "a few hard lessons are not a lasting harm"
    def born(s, sees=.95, model=None):
        d = root / "lb34" / f"s{s}_d100"; d.mkdir(parents=True, exist_ok=True)
        one = np.ones(20000)
        np.savez(d / "birth.npz", push=one, total=one, reconstruction=one, kl=one, horizon=one, step_size=one * 3e-4, resume=0, how=json.dumps({"model": model or {}}))
        write(d / "birth_sees.json", dict(brain=str(d / "wm.pt"), cases=40, lamp_seen=sees))
    three = dict(step=3e-4, part=5.0, calm=True, trusted=True)
    for s in (8, 9, 10):
        born(s), small(f"safe_s{s}", **three)
    for name in C.SAFE:
        small(name, **three)
    r = C.safe_study(root); assert r["advance"] and r["linked"] == 6 and r["harmed"] == [] and list(r["births"]) == [8, 9, 10], r
    small("safeD_s5", **three, push=8.0); assert C.safe_study(root)["advance"], "8.22's rule fires on a mild upset; the bar on harm does not"
    small("safeD_s5", **three, link=.1); assert C.safe_study(root)["advance"]                                   # one link of six may be missing
    small("safe_s9", **three, link=.1); r = C.safe_study(root); assert not r["advance"] and r["verdict"] == "fails" and r["linked"] == 4
    small("safe_s9", **three); small("safeD_s5", **three)
    for bad in (dict(lamp=.7), dict(lamp=float("nan")), dict(push=10.0), dict(push=float("nan")), dict(drawn=(6.0, 40))):
        small("safeE_s5", **three, **bad); r = C.safe_study(root); assert r["verdict"] == "fails" and not r["advance"], bad
    small("safeE_s5", **three, drawn=(4.0, 40)); assert C.safe_study(root)["advance"]
    for wrong in (dict(three, trusted=False), dict(three, calm=False), dict(three, step=1e-4), dict(three, held=9), dict(three, last_round=True)):
        small("safeE_s5", **wrong)
        with np.testing.assert_raises(ValueError):
            C.safe_study(root)
    small("safeE_s5", **three)
    born(9, .1)                                                   # a blind newborn is passed over, and the next one must be there
    with np.testing.assert_raises(FileNotFoundError):
        C.safe_study(root)
    born(11), small("safe_s11", **three); r = C.safe_study(root); assert r["advance"] and "safe_s9" not in r["studies"] and r["births"][9]["lamp_seen"] == .1
    born(10, model={"calm_sort": True})
    with np.testing.assert_raises_regex(ValueError, "ordinary birth"):
        C.safe_study(root)
    print("H2 the bar on harm: a mild upset passes, a worse drawing, exploded pushes, no number, lost sight and two lost links do not; blind newborns are passed over and told")
    print("H  the small step's full studies: its own step size, nothing else switched on, the bars of the cap")

    def life(arm, s, seen=.8, metres=.08, born=None, push=None, base="eye_life", n=20352):
        d, dry = root / base / arm / f"plain_s{s}", base.endswith("dry")
        history(d, n, False)
        with np.load(d / "lessons.npz") as log:
            z = dict(log)
        if push:
            z["push"][9000:9040] = push
        np.savez(d / "lessons.npz", **z)
        for i in range(0, n + 1, 1000):
            write(d / f"snaps/snap_{i}.json", [dict(sight(d, seen if i > 9000 else 0.0), lesson=i)])
        write(d / "sight.json", sight(d, seen))
        write(d / "treatment.json", dict(seed=s, cap=0, dry=dry, decisions=2560 if dry else 10240))
        k = 24 if dry else 120
        write(d / "young.json", dict(life=str(d), seed=30, raised=False, of=k, each=[metres] * k, final_m=metres, lessons=n, touched=100, **{"within_0.10": k if metres <= .1 else 0}))
        write(d / "out/brain/logs/checkpoints/world_model_arch.json", dict(kind="wm2", open_eye=(arm == "open") if born is None else born))
    def ten(plain=(.8, .8, .8, 0.0, 0.0), opened=(.8,) * 5, **k):
        for s, p, o in zip(range(21, 26), plain, opened):
            life("plain", s, p); life("open", s, o, **k)
        return C.eye_life(root)
    def at(arm, s):
        return root / "eye_life" / arm / f"plain_s{s}"
    def cli(stage):
        import subprocess
        (root / "r.json").unlink(missing_ok=True)
        rc = subprocess.run([sys.executable, C.__file__, stage, str(root), "--out", str(root / "r.json")], capture_output=True).returncode
        return rc, C.read(root / "r.json")["verdict"]
    def tear(path):                                               # a compressed record with a damaged middle
        with np.load(path) as log:
            np.savez_compressed(path, **dict(log))
        b = bytearray(path.read_bytes()); at_ = b.index(b"total.npy") + 40
        b[at_:at_ + 30] = b"\xff" * 30; path.write_bytes(bytes(b))
    def redo(path, **k):
        write(path, {**C.read(path), **k})
    r = ten(); assert r["verdict"] == "helps" and r["reach"] == "as well" and r["advance"] and r["ends_seeing"] == {"plain": 3, "open": 5} and r["sees_only_with"] == {"open": ["24", "25"], "plain": []}
    assert ten(plain=(.8, .8, 0.0, 0.0, 0.0), opened=(.8, .8, .8, .8, .49))["helps"]
    r = ten(plain=(.8, 0.0, 0.0, 0.0, 0.0), opened=(.8, .8, .8, 0.0, 0.0)); assert r["verdict"] == "does not help" and not r["advance"]      # 3 of 5 are too few, however blind the twins
    r = ten(plain=(.8,) * 4 + (0.0,)); assert not r["helps"] and r["verdict"].startswith("ceiling") and not r["advance"]
    for metres, says in ((.1, "as well"), (.1001, "worse"), (.06, "as well")):                  # the twins end at 0.08; 0.0200 m more is still as well
        r = ten(metres=metres); assert r["helps"] and r["reach"] == says and r["advance"] == (says == "as well"), (metres, r["mean_farther_m"])
    ten(); life("open", 23, push=50.0); assert not C.eye_life(root)["helps"]                    # a collapse, though it sees at the end
    ten(); life("plain", 23, 0.0, push=50.0); assert C.eye_life(root)["helps"]                  # a twin's collapse is what happens without the switch
    nan = float("nan")
    ten()                                                         # ASS-049: five broken twins with good exams once stood for one metre each
    for s in range(21, 26):
        redo(at("plain", s) / "sight.json", seen=nan, seen_raw=[nan, 520.0], blind=False)
    assert cli("eye_life") == (0, "helps")                         # such a report must also be WRITTEN: the raw numbers of a broken brain once stopped it
    r = C.eye_life(root); assert r["helps"] and r["pairs_counted"] == 5 and abs(r["mean_farther_m"]) < 1e-9 and r["ends_seeing"]["plain"] == 0
    for lost in ((("plain", 21),), tuple(("plain", s) for s in range(21, 26)), (("open", 22),), tuple(("open", s) for s in range(21, 26)), (("plain", 21), ("open", 24))):
        ten()
        for arm, s in lost:
            redo(at(arm, s) / "young.json", each=[nan] + [.08] * 119)
        r = C.eye_life(root); assert r["reach"] == "indeterminate" and r["mean_farther_m"] is None and not r["advance"] and r["helps"] and r["pairs_counted"] == 5 - len({s for _, s in lost}), lost
        json.dumps(r, allow_nan=False)
    ten(); redo(at("open", 23) / "sight.json", seen=nan, seen_raw=[nan, 520.0], blind=False); r = C.eye_life(root); assert not r["helps"] and not r["lives"]["23"]["open"]["sees"] and r["reach"] == "as well"
    def skip(arm, s):                                             # one lesson WM2 refused because its push was no number: the brain is whole
        with np.load(at(arm, s) / "lessons.npz") as log:
            z = dict(log)
        z["push"][12000] = float("inf"); np.savez(at(arm, s) / "lessons.npz", **z)
    ten(plain=(.9,) * 4 + (0.0,)); skip("plain", 24); r = C.eye_life(root); assert r["verdict"].startswith("ceiling") and not r["advance"] and r["lives"]["24"]["plain"]["lessons_without_a_number"] == 1
    ten(plain=(.9, .9, 0.0, 0.0, 0.0), opened=(.9,) * 4 + (0.0,)); skip("open", 25); assert C.eye_life(root)["helps"]
    for raw, sees in ((.49996, 3), (.5, 4)):                       # the bar is asked of the unrounded number
        ten(plain=(.8, .8, 0.0, 0.0, 0.0), opened=(.8, .8, .8, .5, 0.0)); redo(at("open", 24) / "sight.json", seen=round(raw, 4), seen_raw=[raw * 520, 520.0])
        r = C.eye_life(root); assert r["ends_seeing"]["open"] == sees and r["helps"] == (sees == 4), r
    for spoil in (lambda: (at("plain", 22) / "treatment.json").unlink(), lambda: redo(at("plain", 22) / "treatment.json", seed=21), lambda: redo(at("open", 22) / "young.json", life="/elsewhere"),
                  lambda: redo(at("open", 22) / "sight.json", life=str(at("open", 21))), lambda: life("open", 22, born=False), lambda: life("open", 22, born="true"),
                  lambda: redo(at("open", 22) / "sight.json", seen=None), lambda: redo(at("open", 22) / "sight.json", seen=.7), lambda: tear(at("open", 22) / "lessons.npz"),
                  lambda: history(at("open", 22), 20000, False), lambda: (at("open", 22) / "young.json").unlink()):
        ten(); assert C.eye_life(root)["advance"]
        spoil(); r = C.eye_life(root)
        assert not r["complete"] and not r["open"] and not r["advance"] and r["verdict"].startswith("inconclusive") and len(r["wrong"]) == 1 and len(r["lives"]) == 5, r
    def code(stage, *more):
        import subprocess
        return subprocess.run([sys.executable, C.__file__, stage, str(root), "--out", str(root / "r.json"), *more], capture_output=True).returncode
    dry = lambda **k: life("open", 20, 0.0, base="eye_life_dry", n=624, **k)
    dry(); assert C.eye_life(root, True)["advance"] and (code("eye_dry"), code("eye_dry", "--decide")) == (0, 0)
    with np.load(root / "eye_life_dry/open/plain_s20/lessons.npz") as log:
        z = dict(log)
    z["push"][350:370] = 6; np.savez(root / "eye_life_dry/open/plain_s20/lessons.npz", **z)
    r = C.eye_life(root, True); assert r["lives"]["20"]["open"]["collapse"] == 350 and not r["advance"] and (code("eye_dry"), code("eye_dry", "--decide")) == (0, 1)
    dry(born=False); assert not C.eye_life(root, True)["advance"] and code("eye_dry", "--decide") == 1
    ten(opened=(0.0,) * 5); assert (code("eye_life"), code("eye_life", "--decide")) == (0, 1)     # a good report of a failed test releases nothing
    print("I  whole lives: 4 of 5 end seeing and 2 more than their twins, no collapse with the switch, each born with the eye it is taken for")

    def step(d, x, **other):
        how = {"argv": ["tour", "--seed", d.name[-2:], "--out", str(d / "out"), "--keep"], "code": "tree", "grad_clip": 100.0, "adam": [{"lr": x, "eps": 1e-8}], "model": {"learning_rate": x, "scene_token": False}}
        with np.load(d / "lessons.npz") as log:
            z = dict(log)
        np.savez(d / "lessons.npz", **{**z, "resume": 0, "step_size": np.full(20352, x, np.float32), "how": json.dumps({**how, **other})})
    def five(eye="plain", small=(.8, .8, .8, 0.0, 0.0), metres=.08, lr=1e-4, **k):
        ten()                                                     # 3 of the plain twins see, 5 of the open ones; all end at 0.08 m
        write(root / "eye_life_read/eye_life.json", dict(complete=True, advance=eye == "open"))
        for s, x in zip(range(21, 26), small):
            step(root / "eye_life" / eye / f"plain_s{s}", 3e-4)
            life("small_life", s, x, metres, base=".", born=eye == "open", **k); step(root / f"small_life/plain_s{s}", lr)
        return C.small_life(root)
    r = five(); assert r["verdict"] == "as good" and r["advance"] and r["eye"] == "plain" and r["ends_seeing"] == {"usual": 3, "small": 3}
    assert five(small=(.8, .8, 0.0, 0.0, 0.0))["advance"] and not five(small=(.8, 0.0, 0.0, 0.0, 0.0))["advance"]      # one brain fewer may see, not two
    assert five("open", (.8,) * 4 + (0.0,))["advance"] and not five("open")["advance"]          # beside the winning eye's own five
    assert five(metres=.1)["advance"] and not five(metres=.1001)["advance"] and five(metres=.03)["advance"]
    r = five(push=50.0); assert r["verdict"] == "not as good" and not r["sound"]
    r = five(lr=3e-4); assert not r["complete"] and not r["advance"] and len(r["wrong"]) == 5   # the switch did nothing
    five(); step(root / "eye_life/plain/plain_s23", 1e-4); assert list(C.small_life(root)["wrong"]) == ["usual_23"]
    five(); write(root / "small_life/plain_s22/out/brain/logs/checkpoints/world_model_arch.json", dict(kind="wm2", open_eye=True)); assert list(C.small_life(root)["wrong"]) == ["small_22"]
    five(); redo(root / "small_life/plain_s22/young.json", each=[nan] + [.08] * 119); r = C.small_life(root); assert r["verdict"].startswith("undecided") and not r["advance"] and r["reach"] == "indeterminate"
    five(); assert (code("small_life"), code("small_life", "--decide")) == (0, 0)
    five(small=(0.0,) * 5); redo(root / "small_life/plain_s22/young.json", each=[nan] + [.08] * 119); assert C.small_life(root)["verdict"] == "not as good"     # sight has failed already: no distance can undo it
    r = five(); assert {p[k]["first_seen"] for p in r["lives"].values() for k in p} == {10000, None}
    for other in (dict(code="another"), dict(grad_clip=2.0), dict(model=dict(learning_rate=1e-4, scene_token=True)), dict(adam=[dict(lr=1e-4, eps=1e-6)]), dict(argv=["tour", "--seed", "21"])):
        five(); step(root / "small_life/plain_s23", 1e-4, **other); r = C.small_life(root); assert list(r["wrong"]) == ["pair_23"] and not r["advance"] and r["verdict"].startswith("inconclusive"), other
    five(); step(root / "small_life/plain_s23", 1e-4, how_not="told", adam=[]); assert list(C.small_life(root)["wrong"]) == ["small_23"]
    five(); (root / "small_life/plain_s24/snaps/snap_3000.json").unlink(); assert list(C.small_life(root)["wrong"]) == ["small_24"]
    five()
    write(root / "eye_life_read/eye_life.json", dict(complete=False, advance=False)); assert code("small_life") == 2

    # K: GOV-039 8.40, five lives as SkyBot is born today beside the twins without the cure
    def cured(s, held=0, **model):
        d = root / f"safe_life/plain_s{s}"
        with np.load(d / "lessons.npz") as log:
            z = dict(log)
        how = json.loads(str(z["how"]))
        how["model"].update({"calm_sort": True, "part_limit": 5.0, "trusted_parts": True, "stay_self": 0.0, **model}); how["code"] = "another tree"
        push = np.ones((20352, 11), np.float32); push[15000:15000 + held, 10] = 50
        np.savez(d / "lessons.npz", **{**z, "how": json.dumps(how), "part_push": push, "part_held": np.array([0] * 10 + [held]), "part_names": np.array([f"p{i}" for i in range(10)] + ["heads"])})
    real, known = (C.longest, C.held_by_trust), {}                # each different record is counted once, by the real count; the same one again is looked up
    def once(f):
        def g(x, **k):
            key = (f.__name__, (x["part_push"] if "part_push" in getattr(x, "files", ()) else np.asarray(x)).tobytes(), tuple(k.items()))
            if key not in known:
                known[key] = f(x, **k)
            return known[key]
        return g
    C.longest, C.held_by_trust = map(once, real)
    def today(seen=(.8, .8, .8, 0.0, 0.0), metres=.08, same=True, held=0, model=None, **k):
        ten(); write(root / "safe_life_read/same_life.json", dict(same=same))
        for s, x in zip(range(21, 26), seen):
            step(root / f"eye_life/plain/plain_s{s}", 3e-4)
            life("safe_life", s, x, metres, base=".", born=False, **k); step(root / f"safe_life/plain_s{s}", 3e-4); cured(s, held, **(model or {}))
        return C.safe_life(root)
    r = today(held=70); assert r["verdict"] == "no harm seen" and r["advance"] and r["ends_seeing"] == {"usual": 3, "cure": 3} and r["lives"]["21"]["cure"]["longest_hold"] == [70, "heads"] and abs(r["farther_where_both_see_m"]) < 1e-9, r
    for metres, says in ((.1, "no harm seen"), (.1001, "unclear"), (.14, "unclear"), (.1401, "harm"), (.03, "no harm seen")):       # the twins end at 0.08 m
        r = today(metres=metres); assert r["verdict"].startswith(says) and r["advance"] == (says == "no harm seen"), (metres, r["verdict"])
    assert today(seen=(.8, .8, 0.0, 0.0, 0.0))["sight_lost"] == [] and today(seen=(.8, .8, 0.0, 0.0, 0.0))["verdict"] == "no harm seen" and today(seen=(.8, 0.0, 0.0, 0.0, 0.0))["verdict"] == "harm"       # one brain fewer may see, not two
    today(); write(root / "safe_life/plain_s24/snaps/snap_9000.json", [dict(sight(root / "safe_life/plain_s24", .8), lesson=9000)]); r = C.safe_life(root); assert r["verdict"] == "harm" and r["sight_lost"] == ["24"]      # it saw, and ends blind
    today(); redo(root / "safe_life/plain_s22/sight.json", seen=nan, seen_raw=[nan, 520.0], blind=False); assert C.safe_life(root)["verdict"] == "harm"
    r = today(push=50.0); assert r["verdict"] == "no harm seen" and r["lives"]["21"]["cure"]["collapse"] == 9000       # an upset that leaves nothing behind is told
    today(); redo(root / "safe_life/plain_s22/young.json", each=[nan] + [.08] * 119); r = C.safe_life(root); assert r["verdict"].startswith("unclear") and not r["advance"]
    for k in (dict(same=False), dict(model={"calm_sort": False}), dict(model={"trusted_parts": False}), dict(model={"part_give": 1.1}), dict(model={"hidden_dim": 99})):
        r = today(**k); assert r["verdict"].startswith("inconclusive") and not r["advance"] and not r["open"], k
    today(); step(root / "eye_life/plain/plain_s23", 3e-4, model={"learning_rate": 3e-4, "scene_token": False, "calm_sort": True}); assert list(C.safe_life(root)["wrong"]) == ["usual_23"]
    today(); step(root / "safe_life/plain_s23", 3e-4); assert list(C.safe_life(root)["wrong"]) == ["cure_23"]       # born without it
    today(); assert (code("safe_life"), code("safe_life", "--decide")) == (0, 0)
    C.longest, C.held_by_trust = real
    def short(name, bump=0.0, score=1.0, **model):
        d = root / "same_life" / name / "plain_s20"; d.mkdir(parents=True, exist_ok=True)
        np.savez(d / "lessons.npz", **{k: np.arange(624.0) + bump for k in ("total", "reconstruction", "kl", "horizon", "push")}, how=json.dumps({"model": model}))
        (d / "returns.jsonl").write_text(json.dumps({"t": hash(name), "return": score, "len": 5, "steps": 9}) + "\n")
    def four(again=0.0, new=0.0, cure=1.0, score=1.0, **born):
        short("old"); short("again", again); short("new", new, score, **born); short("cure", cure, **C.TRIO); return C.same_life(root)
    assert four()["same"] and not four(new=1e-9)["same"] and not four(again=1e-9)["same"] and not four(cure=0.0)["same"] and not four(score=2.0)["same"]
    with np.testing.assert_raises_regex(ValueError, "named after"):
        four(calm_sort=True)
    print("K  lives with the cure as the default: lost sight, two fewer that see or 0.06 m farther is harm; up to 0.02 m is none; a healed upset is told; twins must share everything else")
    print("J  the smaller step in lives: beside the same seeds at the usual step, with the eye that was chosen, each at the step it is taken for")
assert C.finite({"hardest": float("inf"), "a": [1.5, float("nan"), None, "x"], "ok": True, "n": 3}) == {"hardest": None, "a": [1.5, None, None, "x"], "ok": True, "n": 3}
with tempfile.TemporaryDirectory() as td:
    out, keep, say = Path(td) / "r.json", C.last_round, sys.argv
    C.last_round, sys.argv = lambda root: {"open": False, "starts": {"s5": {"calm": False, "hardest": float("inf")}}}, ["x", "last_round", td, "--out", str(out)]
    try:
        assert C.main() == 1 and json.loads(out.read_text())["starts"]["s5"] == {"calm": False, "hardest": None}
    finally:
        C.last_round, sys.argv = keep, say
print("K  an exploded push is written as null and its no stands")
print("[learning_checks] ALL PASS")
