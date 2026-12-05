"""ASS-043. A false +1 from a third stream, wrong variant, or damaged action audit must fail."""
import json
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/reftest"))
from forced_check import read_run


def main():
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        (d / "tour").mkdir()
        (d / "tour/result.json").write_text(json.dumps({
            "pass": True, "seed": 1, "streams": 2, "order": ["ref_cue"], "seg": 60, "segs": 1,
            "legs": [{"steps": 120}]}))
        counts = {f"{e}/{c}/{t}/{2 if t < 5 else 4}": 5
                  for e in (0, 1) for c in ("red", "blue") for t in range(6)}
        rows = [{"stream": e, "len": 6, "steps": k, "return": -1} for k in range(6, 61, 6) for e in (0, 1)]

        def plant(values, variant, stream_rows):
            (d / "forced_actions.json").write_text(json.dumps({"counts": values, "variant": variant}))
            (d / "forced_returns.jsonl").write_text("\n".join(json.dumps(r) for r in stream_rows))

        plant(counts, "forced", rows)
        assert read_run(d, 60, 1)[0]["last"] == -1
        damaged = dict(counts)
        damaged["0/red/0/2"] -= 4
        damaged["0/red/1/2"] += 4
        for case in ((counts, "forced_visible", rows), (damaged, "forced", rows),
                     (counts, "forced", rows[:-1]), (counts, "forced", rows + [dict(rows[-1], stream=2, **{"return": 1})])):
            plant(*case)
            try:
                read_run(d, 60, 1)
            except ValueError:
                continue
            raise AssertionError("invalid evidence accepted")
    print("[forced-walk-score] ALL PASS")


if __name__ == "__main__":
    main()
