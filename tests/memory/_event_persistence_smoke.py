"""Contracts for GOV-030 AF-13: the event store saved with the brain and carried across lives, relaunches and games
(developmental_ai/memory/event_store.py `save` / `load`; loop: affect.events_store; harness: leg info "events").

  A  BIT-IDENTICAL: a saved store loads into a new store with equal records and an equal digest (floats of every size and sign).
  B  CARRIED: a store carried through three "lives" (save, new store, load, add, save) keeps every earlier record unchanged and in
     order, and the loaded digest equals the digest the previous life saved.
  C  A CHANGED WIDTH REFUSES CLEANLY: a file saved with another latent width raises nothing, loads nothing, counts one refusal,
     is moved aside (never overwritten), and a second refusal does not overwrite the first; a fresh save then works.
  D  FALSIFIER: a lossy save (records rounded to float32) is caught by the digest; a truncated file is refused, not crashed on.
  E  ATOMIC: a save that dies mid-write leaves the old store intact and loadable.
  F  NO FRAMES ON DISK EITHER: a stored file holding an image-like payload is refused at load.
  G  BOUND: loading more records than the store holds keeps the newest.
  I  THE CARRY CHECK (tools/event_carry_check.py) passes a synthetic carried tour and FAILS when one leg loaded a different digest
     (falsifier), when a leg did not train, or when every carry was of an empty store.
  H  WIRING: the loop builds the store with `events_store` and the latent width, saves it at every report and at close; the
     harness saves it at the end of a leg; the config default is null (not kept, as before).

Run:
    PYTHONPATH=. python tests/memory/_event_persistence_smoke.py
"""
import json
import os
import random
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
import numpy as np  # noqa: E402

from developmental_ai.memory import event_store as ES  # noqa: E402

FAILS = []


def check(tag, ok, msg):
    print(f"  {tag}: {'PASS' if ok else 'FAIL'}  {msg}")
    if not ok:
        FAILS.append(tag)


def rec(rng, i, dim=64):
    v = lambda: [rng.choice([-1, 1]) * rng.random() * 10 ** rng.randint(-12, 3) for _ in range(dim)]  # noqa: E731
    return {"stream": i % 4, "step": i, "game": "", "z": rng.random() * 5,
            "moments": [{"step": i - 1, "age": 1, "weight": 0.8, "action": 3}, {"step": i, "age": 0, "weight": None, "action": 1}],
            "context": v(), "cause": {"own_actions": {"3": 0.8}, "other_object": None},
            "effect": {"latent_change": v(), "consequence": rng.random() - 0.5},
            "feeling": {"S": rng.random(), "K": rng.random(), "C": -rng.random(), "N": None}}


def main() -> int:
    print("[event-persistence] GOV-030 AF-13")
    rng = random.Random(7)
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "brain", "event_store.json")
        a = ES.EventStore(path=p, latent_dim=1088)
        for i in range(300):
            a.add(rec(rng, i))
        a.save()
        b = ES.EventStore(path=p, latent_dim=1088)
        check("A", list(b.records) == list(a.records) and b.digest() == a.digest() and b.loaded == 300,
              f"loaded {b.loaded}; digests equal {b.digest() == a.digest()}")

        first = list(a.records)
        prev = a.digest()
        ok = True
        for life in range(3):
            s = ES.EventStore(path=p, latent_dim=1088)
            ok &= s.loaded_digest == prev and list(s.records)[:300] == first
            for i in range(50):
                s.add(rec(rng, 1000 * (life + 1) + i))
            s.save()
            prev = s.digest()
        last = ES.EventStore(path=p, latent_dim=1088)
        check("B", ok and len(last) == 450 and list(last.records)[:300] == first,
              f"after three lives {len(last)} records; the first 300 unchanged {list(last.records)[:300] == first}")

        before = open(p).read()
        c = ES.EventStore(path=p, latent_dim=2176)
        moved = os.path.join(td, "brain", "event_store.json.refused.0")
        ok1 = len(c) == 0 and c.load_refused == 1 and not os.path.exists(p) and open(moved).read() == before
        c.add(rec(rng, 5))
        c.save()
        c2 = ES.EventStore(path=p, latent_dim=1088)
        ok2 = c2.load_refused == 1 and os.path.exists(p + ".refused.1") and open(moved).read() == before
        c3 = ES.EventStore(path=p, latent_dim=1088)
        c3.add(rec(rng, 6))
        c3.save()
        ok3 = ES.EventStore(path=p, latent_dim=1088).loaded == 1
        check("C", ok1 and ok2 and ok3, f"refused cleanly {ok1} ({c.refuse_reason}); second refusal kept apart {ok2}; fresh save {ok3}")

        q = os.path.join(td, "lossy.json")
        good = ES.EventStore(path=q, latent_dim=8)
        for i in range(20):
            good.add(rec(rng, i))
        good.save()
        data = json.load(open(q))
        r32 = lambda x: [float(np.float32(v)) for v in x]  # noqa: E731
        for r in data["records"]:
            r["context"] = r32(r["context"])
        json.dump(data, open(q, "w"))
        lossy = ES.EventStore(path=q, latent_dim=8)
        t = os.path.join(td, "trunc.json")
        good.save(t)
        open(t, "w").write(open(t).read()[:500])
        tr = ES.EventStore(path=t, latent_dim=8)
        check("D", lossy.loaded == 20 and lossy.digest() != good.digest() and len(tr) == 0 and tr.load_refused == 1,
              f"float32 copy caught {lossy.digest() != good.digest()}; truncated refused {tr.load_refused == 1}")

        e = os.path.join(td, "atomic.json")
        s1 = ES.EventStore(path=e, latent_dim=8)
        s1.add(rec(rng, 1))
        s1.save()
        d1 = s1.digest()
        s1.add(rec(rng, 2))
        real = ES.json.dump

        def boom(obj, fh, **kw):
            fh.write('{"format": 1, "rec')
            raise OSError("disk gone")
        ES.json.dump = boom
        died = False
        try:
            s1.save()
        except OSError:
            died = True
        finally:
            ES.json.dump = real
        s2 = ES.EventStore(path=e, latent_dim=8)
        check("E", died and s2.loaded == 1 and s2.digest() == d1, f"crash mid-save raised {died}; old store intact {s2.digest() == d1}")

        f = os.path.join(td, "frames.json")
        json.dump({"format": 1, "latent_dim": 8, "records": [{"context": [[0.1] * 4] * 4}]}, open(f, "w"))
        fs = ES.EventStore(path=f, latent_dim=8)
        check("F", len(fs) == 0 and fs.load_refused == 1 and "image-like" in (fs.refuse_reason or ""), f"refused: {fs.refuse_reason}")

        g = os.path.join(td, "bound.json")
        big = ES.EventStore(path=g, latent_dim=8)
        for i in range(100):
            big.add({"step": i})
        big.save()
        small = ES.EventStore(max_records=10, path=g, latent_dim=8)
        check("G", [r["step"] for r in small.records] == list(range(90, 100)), f"kept {[r['step'] for r in small.records][:3]}...")

    sys.path.insert(0, os.path.join(ROOT, "tools"))
    import event_carry_check as CC
    with tempfile.TemporaryDirectory() as td:
        st = os.path.join(td, "s.json")
        s0 = ES.EventStore(path=st, latent_dim=16)
        s0.add({"step": 1})
        s0.save()
        d0 = s0.digest()
        s1 = ES.EventStore(path=st, latent_dim=16)
        s1.add({"step": 2})
        s1.save()
        legs = [{"game": "hazard", "trained": True, "events": dict(s0.summary())},
                {"game": "door", "trained": True, "events": dict(s1.summary())}]
        good = CC.check({"legs": legs}, st)["pass"]
        bad_legs = json.loads(json.dumps(legs))
        bad_legs[1]["events"]["loaded_digest"] = "0" * 64
        bad = CC.check({"legs": bad_legs}, st)["pass"]
        un = json.loads(json.dumps(legs))
        un[1]["trained"] = False
        untrained = CC.check({"legs": un}, st)["pass"]
        e0 = ES.EventStore(latent_dim=16)
        emp = [{"game": "hazard", "trained": True, "events": dict(e0.summary())},
               {"game": "door", "trained": True, "events": dict(e0.summary(), loaded=0, loaded_digest=e0.digest())}]
        empty_only = CC.check({"legs": emp}, st)["pass"]
        check("I", good and not bad and not untrained and not empty_only and d0 == legs[1]["events"]["loaded_digest"],
              f"carried passes {good}; wrong digest passes {bad}; untrained passes {untrained}; only empty carries pass {empty_only}")

    loop = open(os.path.join(ROOT, "developmental_ai", "core", "developmental_loop.py")).read()
    harness = open(os.path.join(ROOT, "tools", "brain_portability.py")).read()
    cfg = open(os.path.join(ROOT, "configs", "universal.yaml")).read()
    import yaml
    aff = (yaml.safe_load(cfg) or {}).get("affect", {})
    ok = (loop.count('path=ev_c.get("events_store")') == 1 and "latent_dim=int(latent.shape[-1])" in loop
          and loop.count("self._aff_store.save()") == 2 and '"events": (_events_save(ai)' in harness
          and "events_store" in aff and aff["events_store"] is None)
    check("H", ok, "loop builds, saves at report and close; harness saves per leg; default null")
    print(f"[event-persistence] {'ALL PASS' if not FAILS else str(len(FAILS)) + ' FAIL'}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
