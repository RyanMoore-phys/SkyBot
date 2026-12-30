"""Contracts of tools/devworld/gates.py: every gate opens on what its rule asks for and stays shut on each thing it was written against."""
import sys

sys.path[:0] = [".", "tools/devworld"]
import gates as G  # noqa: E402


def main() -> int:
    o = lambda r, w: G.lb4_gate({"link": r}, {"link": w})
    assert o(0.3, 0.1) and not o(0.2, 0.0) and not o(0.6, 0.55)
    f = lambda ok: {"found": ok, "looking_first": 0.9}
    link = lambda r, w, o, n: {"right": r, "wrong": w, "ordinary": o, "own": n}
    good = {s: link(.9, .1, .0, .7) for s in "567"}
    r = G.lb34({s: f(True) for s in "567"}, good)
    assert r["LB-3"]["passes"] and r["LB-4a"]["passes"] and r["LB-4b"]["passes"]
    r = G.lb34({"5": f(True), "6": f(False), "7": f(False)}, {s: link(.9, .8, .0, .4) for s in "567"})      # any memory teaches it; its own is too weak
    assert not any(r[k]["passes"] for k in ("LB-3", "LB-4a", "LB-4b")) and all(r[k]["valid"] for k in ("LB-3", "LB-4a", "LB-4b"))
    r = G.lb34({"5": f(True), "6": f(True)}, {"5": good["5"], "6": good["6"], "7": {"right": .9}})
    assert not any(r[k]["valid"] or r[k]["passes"] for k in ("LB-3", "LB-4a", "LB-4b"))
    y, n = {"5": .05, "6": .09, "7": .2}, {"5": .15, "6": .2, "7": .2}
    assert G.kind(y, n) == "young" and G.kind(n, y) == "plain" and G.kind(n, n) is None and G.kind(y, y) == "young" and G.kind({"5": .01, "6": .01}, n) is None
    print("[gates] each opens on its rule and stays shut on a weak link, any memory, a missing seed, brains that do not reach: ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
