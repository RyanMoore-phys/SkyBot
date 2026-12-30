#!/bin/bash
#SBATCH --job-name=look_pre
#SBATCH --nodelist=main
#SBATCH --cpus-per-task=6
#SBATCH --mem=6000
#SBATCH --gres=vram:2200
#SBATCH --time=7-00:00:00
#SBATCH --output=/srv/openmc/skybot/reftest_20261123/slurm/look_pre_%j.out
# GOV-038 3.15: the suites on the card, then 100 lessons of the same study without and with wm2.look_harder: the switch must act, and the first lesson must be the same one.
set -uo pipefail
B=/srv/openmc/skybot/reftest_20261123; T=${TREE:?}; PY=/workspace/devai/venv_py315/bin/python; cd "$T" || exit 1
export PYTHONPATH=.:tools:tools/devworld PYTHONDONTWRITEBYTECODE=1 MUJOCO_GL=egl OMP_NUM_THREADS=4
for t in world_model/_look_harder world_model/_wm2 world_model/_wm2_speed world_model/_scene_token devworld/_study_on devworld/_play_life devworld/_learning_checks devworld/_gates devworld/_sight; do
  $PY tests/${t}_smoke.py > /tmp/look_$$.txt 2>&1 && tail -n 1 /tmp/look_$$.txt || { echo "FAIL $t"; tail -n 15 /tmp/look_$$.txt; exit 1; }
done
L=$B/runs/watched_reach/plain_s9
for h in 0 8; do TREE=$T LIFE=$L NAME=dry_look$h START=$L/snaps/snap_10000.pt LESSONS=100 EVERY=100 HARDER=$h bash tools/devworld/study_on.sbatch || exit 1; done
$PY - "$B/runs/study_on" <<'P' || exit 1
import sys, numpy as np
a, b = (np.load(f"{sys.argv[1]}/dry_look{h}/lessons.npz") for h in (0, 8))
r = [float(np.median(x["look"] / x["reconstruction"])) for x in (a, b)]
print("LOOK", r, "first lesson", float(a["reconstruction"][0]), float(b["reconstruction"][0]), "push", float(np.median(a["push"])), float(np.median(b["push"])), float(b["push"].max()))
assert r[0] == 1.0 and r[1] > 1.05 and np.isclose(a["reconstruction"][0], b["reconstruction"][0], rtol=1e-4) and float(b["harder"]) == 8 and np.isfinite(b["push"]).all()
P
echo LOOK_PREFLIGHT_PASS
