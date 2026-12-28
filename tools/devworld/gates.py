"""The gates between queued tests, and LB-3 and LB-4's score: each reads results that exist and applies a rule written down before them. Exit 0 = the next test may run.

    lb4    PILOT_DIR                    GOV-039 8.16: the pilot's `link` in `right` at least 0.25, and at least 0.1 above `wrong`
    lb34   RUNS --seeds 5 6 7           GOV-039 8.16: LB-3 and LB-4 read (always exit 0)
    reach  RUNS --seeds 5 6 7 --out F   GOV-038 3.12, 3.13: which kept brains reach. F gets one word, young or plain
    steers SCORE                        GOV-038 3.11: only if ASS-047 5.3's drive steers
"""
import argparse
import json
import os
import sys

BAR, LINK, LEAD = 0.10, 0.5, 0.25                                # metres; of the lamp foreseen because of the memory; above the controls


def lb4_gate(right: dict, wrong: dict) -> bool:
    return right["link"] >= 0.25 and right["link"] >= wrong["link"] + 0.10


def lb34(finds: dict, links: dict) -> dict:
    """finds[seed]: `find`'s record in the 600-moment room; links[seed][way]: `foresee`'s `link`."""
    win = {w: {s: bool(x[w] >= LINK and x[w] >= max(x["wrong"], x["ordinary"]) + LEAD) for s, x in links.items() if {w, "wrong", "ordinary"} <= set(x)} for w in ("right", "own")}
    return {"LB-3": {"valid": len(finds) >= 3, "passes": len(finds) >= 3 and sum(bool(f["found"]) for f in finds.values()) >= 2,
                     "first": {s: {k: f.get(k + "_first") for k in ("looking", "newest", "surprising", "random")} for s, f in finds.items()}},
            **{f"LB-4{n}": {"valid": len(win[w]) >= 3, "passes": len(win[w]) >= 3 and sum(win[w].values()) >= 2, "each": win[w]} for n, w in (("a", "right"), ("b", "own"))},
            "links": links}


def kind(young: dict, plain: dict):
    """Final metres a seed. The young reader's brains if at least 2 of 3 reach, and as many as the plain ones'; else the plain ones if 2 of 3; else None."""
    n = {k: sum(m <= BAR for m in v.values()) if len(v) >= 3 else -1 for k, v in (("young", young), ("plain", plain))}
    return "young" if n["young"] >= 2 and n["young"] >= n["plain"] else "plain" if n["plain"] >= 2 else "young" if n["young"] >= 2 else None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("lb4", "lb34", "reach", "steers"))
    ap.add_argument("path")
    ap.add_argument("--seeds", nargs="+", default=["5", "6", "7"])
    ap.add_argument("--out")
    a = ap.parse_args()
    get = lambda f: json.load(open(f))
    if a.what == "lb4":
        r, w = (get(f"{a.path}/p2_{x}.json") for x in ("right", "wrong"))
        ok, said = lb4_gate(r, w), {"right": r["link"], "wrong": w["link"]}
    elif a.what == "lb34":
        finds = {s: get(f) for s in a.seeds if os.path.exists(f := f"{a.path}/s{s}_d600/find.json")}
        links = {s: {w: get(f)["link"] for w in ("ordinary", "right", "wrong", "own") if os.path.exists(f := f"{a.path}/s{s}_d100/foresee_{w}.json")} for s in a.seeds}
        ok, said = True, lb34(finds, links)
        json.dump(said, open(f"{a.path}/score.json", "w"), indent=1)
    elif a.what == "reach":
        got = {k: {s: get(f)["final_m"] for s in a.seeds if os.path.exists(f := f"{a.path}/{k}_s{s}/young.json")} for k in ("young", "plain")}
        k = kind(got["young"], got["plain"])
        ok, said = k is not None, {**got, "taken": k}
        if ok:
            open(a.out, "w").write(k + "\n")
    else:
        said = get(a.path)
        ok = bool(said.get("version") == 2 and said.get("toys") == "lamps" and said["valid"] and said["steers"])
    print("GATE " + a.what + " " + ("OPEN " if ok else "CLOSED ") + json.dumps(said))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
