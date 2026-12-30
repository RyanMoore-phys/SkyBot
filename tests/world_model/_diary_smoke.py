"""The diary (GOV-039 LB-1, world_model/diary.py): the life is kept exactly, and what is missing is told as missing.

  A  every moment comes back byte for byte: picture, movement, feeling, surprise, over chunk borders; reward is not in it.
  B  killed without warning (SIGKILL) and woken again: everything on disk before the kill is still exact, at most one unfinished page a
     stream is gone, and the new session never continues the old one.
  C  a gap is never joined: moments lost while the disk was behind, a page gone, a page damaged (left in place, not deleted).
     FALSIFIER: the same clips read without the numbers would join moments that did not follow each other.
  D  no body reading is "not felt" (NaN), never zeros.
  E  another brain's diary is refused, a page of another's life too; the tool deletes only an agreed diary of a brain that lives no more.
  F  living pays little: under 0.2 ms a moment on the acting thread. Off by default.
"""
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, ".")
from developmental_ai.world_model import diary as M  # noqa: E402
from developmental_ai.world_model.diary import Diary  # noqa: E402

D = 64 * 64 * 3


def moment(k, e):
    r = np.random.default_rng(1000 * e + k)
    return r.integers(0, 256, D, dtype=np.uint8), r.normal(size=2).astype(np.float32), r.normal(size=50).astype(np.float32), float(r.random())


def live(d, first, last, streams=2):
    for k in range(first, last):
        for e in range(streams):
            x, a, f, s = moment(k, e)
            d.surprise[e] = s
            d.observe(e, x.astype(np.float32) / 255.0 if k % 2 else x, a, 123.0, k % 50 == 49, proprio=f)


def exact(c, first, e):
    for i in range(len(c["t"])):
        x, a, f, s = moment(first + i, e)
        assert (c["observations"][i] == x).all() and (c["actions"][i] == a).all() and (c["feel"][i] == f).all()
        assert c["felt"][i] and c["surprise"][i] == np.float32(s) and c["done"][i] == ((first + i) % 50 == 49)


def child(root):
    d = Diary(root, "brain-one", 2, min_free_gb=0)
    live(d, 0, 400)
    d._q.join()
    print("lived", flush=True)
    time.sleep(60)


def refused(f, *a, **k):
    try:
        f(*a, **k)
    except (ValueError, OSError):
        return True
    return False


def main() -> int:
    root = tempfile.mkdtemp(prefix="diary_")
    try:
        d = Diary(root, "brain-one", 2, min_free_gb=0)
        live(d, 0, 300)
        d.close()
        for e in (0, 1):
            exact(d.clip(1, e, 0, 300), 0, e)
            exact(d.clip(1, e, 60, 32), 60, e)
        assert "rewards" not in d.clip(1, 0, 0, 1) and d.count["lost"] == 0 and d.count["kept"] == 600
        assert d.clip(1, 0, 290, 32) is None, "a clip past the end of the life"
        print("[A] 600 moments, exact in every column, over page borders; no reward kept: PASS")

        two = os.path.join(root, "killed")
        p = subprocess.Popen([sys.executable, __file__, "child", two], stdout=subprocess.PIPE, text=True)
        assert p.stdout.readline().strip() == "lived"
        p.send_signal(signal.SIGKILL)
        p.wait()
        d = Diary(two, "brain-one", 2, min_free_gb=0)
        assert d.session == 2 and d.spans()[(1, 0)] == [(0, 384)], d.spans()
        exact(d.clip(1, 1, 0, 384), 0, 1)
        live(d, 0, 70)
        d.close()
        assert d.spans()[(2, 0)] == [(0, 70)] and d.clip(1, 0, 380, 8) is None
        print("[B] killed at moment 400: 384 kept and exact, the unfinished page is gone and known to be; the next waking is its own session: PASS")

        d = Diary(os.path.join(root, "gaps"), "brain-one", 1, min_free_gb=0)
        live(d, 0, 128, 1)
        d._q.join()
        real, d.min_free = d.min_free, 1e30                       # the drive is full for one page
        live(d, 128, 192, 1)
        d._q.join()
        d.min_free = real
        live(d, 192, 384, 1)
        d.close()
        assert d.count["lost"] == 64 and d.spans()[(1, 0)] == [(0, 128), (192, 384)], d.spans()
        assert d.clip(1, 0, 120, 16) is None and d.clip(1, 0, 184, 16) is None
        exact(d.clip(1, 0, 192, 64), 192, 0)
        pages = [x[2] for x in d._index[(1, 0)]]
        blind = np.concatenate([d._chunk(q)["t"] for q in pages])
        assert (np.diff(blind) != 1).any(), "the falsifier found nothing to join"
        with open(pages[-1], "r+b") as f:
            f.seek(-40, 2)
            f.write(b"\0" * 40)
        os.remove(pages[-2])
        d = Diary(os.path.join(root, "gaps"), "brain-one", 1, min_free_gb=0, write=False)
        assert d.clip(1, 0, 330, 16) is None and d.count["unreadable"] == 1 and os.path.exists(pages[-1])
        assert d.clip(1, 0, 250, 16) is None
        with open(pages[-1], "r+b") as f:
            f.truncate(6)                                         # cut off inside its first bytes
        d = Diary(os.path.join(root, "gaps"), "brain-one", 1, min_free_gb=0, write=False)
        assert d.clip(1, 0, 330, 16) is None and d.count["unreadable"] == 1
        assert refused(Diary, os.path.join(root, "full"), "brain-one", 1, min_free_gb=1e9), "a life that cannot be kept was begun"
        print("[C] a full drive at birth is refused; lost, missing and damaged pages are gaps and never joined; the damaged page is left in place: PASS")

        d = Diary(os.path.join(root, "felt"), "brain-one", 1, min_free_gb=0)
        for k in range(130):
            x, a, f, s = moment(k, 0)
            d.observe(0, x, a, 0.0, False, proprio=None if k < 64 or k == 70 else f)
        d.close()
        c = d.clip(1, 0, 0, 130)
        assert not c["felt"][:64].any() and np.isnan(c["feel"][:64]).all() and np.isnan(c["feel"][70]).all() and c["felt"][71:].all()
        assert np.isnan(c["surprise"]).all()
        print("[D] no body reading is not felt, and an unmeasured surprise is not zero: PASS")

        three = os.path.join(root, "whose")
        d = Diary(three, "brain-one", 1, min_free_gb=0, home=os.path.join(root, "home"))
        live(d, 0, 64, 1)
        d.close()
        shutil.copytree(os.path.join(three, "brain-one"), os.path.join(three, "brain-two"))
        assert refused(Diary, three, "brain-two", 1) and refused(Diary, three, "../x", 1) and refused(Diary, three, "brain-six", 1, write=False)
        with open(os.path.join(three, "brain-two", "brain.json"), "w") as f:
            json.dump({"brain": "brain-two"}, f)
        d = Diary(three, "brain-two", 1, min_free_gb=0, write=False)
        assert d.clip(1, 0, 0, 8) is None, "a page of another's life was read"
        tool = lambda *a: subprocess.run([sys.executable, "tools/diaries.py", *a], capture_output=True, text=True)  # noqa: E731
        os.makedirs(os.path.join(root, "home"))
        with open(os.path.join(root, "home", "loop_meta.json"), "w") as f:
            json.dump({"brain_id": "brain-one"}, f)
        for b, keep in (("brain-old", False), ("brain-life", True)):
            shutil.copytree(os.path.join(three, "brain-two"), os.path.join(three, b))
            with open(os.path.join(three, b, "brain.json"), "w") as f:
                json.dump({"brain": b, "keep": keep}, f)
        for q in [os.path.join(w, x) for w, _, fs in os.walk(three) for x in fs]:
            os.utime(q, (time.time() - 3 * 86400,) * 2)
        said = tool("list", three).stdout
        assert "living" in said and "KEPT FOR LIFE" in said and "ask the owner" in said, said
        for a in (("brain-one", "--owner-agreed"), ("brain-life", "--owner-agreed"), ("brain-old",), ("brain-none", "--owner-agreed")):
            assert tool("delete", three, *a).returncode == 2, a
        assert tool("delete", three, "brain-old", "--owner-agreed").returncode == 0 and sorted(os.listdir(three)) == ["brain-life", "brain-one", "brain-two"]
        print("[E] another's diary and another's page are refused; only an agreed diary of a brain that lives no more is deleted: PASS")

        d = Diary(os.path.join(root, "fast"), "brain-one", 1, min_free_gb=0)
        xs = [moment(k, 0) for k in range(32)]
        took = []
        for k in range(1600):
            x, a, f, s = xs[k % 32]
            t0 = time.perf_counter()
            d.observe(0, x, a, 0.0, False, proprio=f)
            took.append(time.perf_counter() - t0)
            if k % 64 == 63:
                d._q.join()
        d.close()
        ms = 1000 * float(np.median(took))
        assert ms < 0.2 and d.count["lost"] == 0, ms
        import yaml
        assert yaml.safe_load(open("configs/universal.yaml"))["diary"]["enabled"] is False
        print(f"[F] {ms:.3f} ms a moment for the acting thread; off by default: PASS")
    finally:
        shutil.rmtree(root, ignore_errors=True)
    print("[diary] ALL PASS")
    return 0


if __name__ == "__main__":
    if sys.argv[1:2] == ["child"]:
        child(sys.argv[2])
    else:
        sys.exit(main())
