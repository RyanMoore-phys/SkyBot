"""ASS-043 diagnostic entry point. Install the forced controller before the normal tour starts."""
import collections
import json
import os
from pathlib import Path
import runpy
import sys

import numpy as np

from cue_hprobe import find_maze


def allowed_slots(t, wait=0):
    """Controller slots allowed at maze step t: no-op (slot 1) during the `wait` forced waits (GOV-036 L5b), up (slot 2)
    for the 5 forced steps after them, then left/right (4, 5) at the junction. wait=0 is the original maze."""
    return (1,) if t < wait else (2,) if t < wait + 5 else (4, 5)


def require_action(row, selected):
    if row[selected] != 1 or np.count_nonzero(row) != 1:
        raise ValueError(f"RSSM received a different action than controller slot {selected}")


def install(ai):
    executor = ai.option_executor
    original_mask = executor._and_stream
    original_before = ai._lt_pre_step
    original_observe = ai.world_model.rssm.observe_step
    original_run = ai.run
    original_embed = ai.world_model.embed
    last_input = []
    junction_h = collections.deque(maxlen=400)
    junction_y = collections.deque(maxlen=400)
    mazes = []
    pending = []
    counts = collections.Counter()
    outcomes = []
    ticks = [0, 0]
    native = {}

    def trace_maze(maze, e):
        step = maze.step

        def traced(action):
            t = maze.t
            result = step(action)
            native[e] = int(action)
            ticks[e] += 1
            if result[2] or result[3]:
                outcomes.append({"stream": e, "steps": ticks[e], "len": t + 1, "return": float(result[1])})
            return result
        maze.step = traced

    def mask(base, stream):
        if not mazes:
            mazes.extend(find_maze(env) for env in ai._parallel_envs)
            if len(mazes) != 2 or any(m.variant not in ("forced", "forced_visible") for m in mazes):
                raise ValueError("forced controller requires the two forced-maze streams")
            for e, maze in enumerate(mazes):
                trace_maze(maze, e)
        normal = original_mask(base, stream)
        slots = list(allowed_slots(mazes[stream].t, mazes[stream].wait))
        if not normal[slots].all():
            raise ValueError(f"controller lacks required slots {slots}")
        result = np.zeros_like(normal)
        result[slots] = True
        return result

    def before(actions, n, dream):
        if dream or len(mazes) != n or pending:
            raise ValueError("missing forced decision or RSSM observation")
        for e, (mz, action) in enumerate(zip(mazes, actions)):
            if action not in allowed_slots(mz.t, mz.wait) or executor.runtimes[e].active:
                raise ValueError(f"unexpected controller action {action} at step {mz.t}")
            native.pop(e, None)
            pending.append((e, mz.cue, mz.t, int(action)))
        return original_before(actions, n, dream)

    def embed(pixels, *args, **kwargs):
        features = original_embed(pixels, *args, **kwargs)
        if pending:
            last_input[:] = [(pixels, features)]
        return features

    def observe(state, actions, features, *args, **kwargs):
        if pending:
            if not last_input or last_input[0][1] is not features:
                raise ValueError("RSSM input did not come from the inspected encoder")
            pixels = last_input.pop()[0].reshape(len(pending), 3, -1)
            colours = (pixels[:, 0, -1] - pixels[:, 2, -1]).detach().cpu().numpy()
            rows = actions.detach().cpu().numpy()
            if len(rows) != len(pending):
                raise ValueError("RSSM stream count changed")
            for row, (e, cue, step, slot) in zip(rows, pending):
                junction = mazes[e].wait + 5
                if step < junction:
                    expected = cue if step == 0 or mazes[e].variant == "forced_visible" else "grey"
                    observed = "red" if colours[e] > 0.2 else "blue" if colours[e] < -0.2 else "grey"
                    if observed != expected:
                        raise ValueError(f"encoder saw {observed}, expected {expected} after step {step}")
                if step == junction:
                    junction_h.append(state["h"][e].detach().float().cpu().numpy().copy())
                    junction_y.append(int(cue == "red"))
                if native.get(e) != slot - 1:
                    raise ValueError("native action disagrees with selected controller slot")
                require_action(row, slot)
                counts[f"{e}/{cue}/{step}/{slot}"] += 1
            pending.clear()
        return original_observe(state, actions, features, *args, **kwargs)

    def run(*args, **kwargs):
        value = original_run(*args, **kwargs)
        if pending or not counts:
            raise ValueError("missing forced-walk observation")
        output = Path(os.environ["PROBE_OUT"]).with_name("forced_actions.json")
        output.write_text(json.dumps({"variant": mazes[0].variant, "wait": mazes[0].wait, "counts": dict(counts)},
                                     indent=1))
        np.savez_compressed(output.with_name("live_junction.npz"), h=np.asarray(junction_h), y=np.asarray(junction_y))
        with output.with_name("forced_returns.jsonl").open("w") as f:
            for outcome in outcomes:
                f.write(json.dumps(outcome) + "\n")
        return value

    executor._and_stream = mask
    ai._lt_pre_step = before
    ai.world_model.embed = embed
    ai.world_model.rssm.observe_step = observe
    ai.run = run


def main():
    import brain_portability as bp
    build = bp.build

    def build_forced(cfg):
        ai = build(cfg)
        install(ai)
        return ai

    bp.build = build_forced
    driver = sys.argv.pop(1)
    runpy.run_path(driver, run_name="__main__")


if __name__ == "__main__":
    main()
