# Entropy and exit-gate diagnostics, 2026-10-31

Analysis only, never evidence for a decision. Findings: docs/assurance/ass-003-policy-learning.md (Result of 2026-10-31) and docs/assurance/ass-024-descriptive-rescoring-of-completed-ab-runs.md section 11.

The scripts take a scratch directory holding copies of kept run logs (`ab_data/`), `rssmfast/data.npz` and a world-model checkpoint (`entropy/ckpt/`).

| Script | Question |
|---|---|
| parse.py, analyze.py | Entropy, KL, EV and reward by segment, from kept logs. analyze.py's target-phase rows include the rotated source log; the reported target figures use only rows after KL-from-first resets |
| live_actions.py | How action shares moved, from learning.jsonl |
| exit_test.py | Does the real adapter count a real level exit? |
| novelty.py | Real novelty pay on real frames. Its action table has the one-frame misalignment; the reported figures come from replica3.py |
| replica3.py | Correctly aligned pay by action, and whether two rollouts' updates agree, with planted-reward controls |
| ladder.py | Reachable criteria and their noise, A/A runs only |
