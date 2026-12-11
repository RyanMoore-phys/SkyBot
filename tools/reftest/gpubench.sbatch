#!/bin/bash
#SBATCH --job-name=gpubench
#SBATCH --nodelist=main
#SBATCH --cpus-per-task=12
#SBATCH --mem=12900
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=7-00:00:00
#SBATCH --output=/srv/openmc/skybot/reftest_20261123/slurm/gpubench_%j.out
# GPU throughput measurement (owner, 2026-11-30: "yes look into the GPU after this screen"). MEASURES ONLY; changes nothing.
# Finding that motivates it: developmental_loop.py picks CUDA whenever one exists (PORT_DEVICE is not honoured by the loop),
# so every reftest run on `main` already uses the RTX 5050; skybot/node1 run on CPU. Question: how many runs can share it?
# Levels: GPU with k = 1, 2, 3 concurrent copies (posctl harness, basic, hybrid, paid), and CPU-forced k = 1 for the cost ratio.
# Reads: per copy, decisions/s from returns.jsonl (first to last row, so start-up is excluded), wall time, peak RSS, peak VRAM.
set -uo pipefail
B=/srv/openmc/skybot/reftest_20261123
CODE=${CODE:-dl_20261129_code}
OUT=$B/runs/gpubench_$(date -u +%Y%m%dT%H%M); mkdir -p $OUT
PY=/workspace/devai/venv_py315/bin/python
W=$(mktemp -d /tmp/gpub_XXXX); cp -r /srv/openmc/skybot/code/$CODE $W/code
find $W/code -name __pycache__ -type d -prune -exec rm -r {} +
cp $W/code/tools/reftest/ref_gym_adapter.py $W/code/tools/reftest/vizdoom_scenario_env.py $B/ladder/probe.py $W/
OVL='{"diagnostic":{"enabled":true,"label":"gpubench"},"policy":{"extrinsic_reward_weight":1.0,"intrinsic_reward_weight":0.0,"arch":"hybrid","hybrid":{"latent":true,"latent_dropout":0.0}}}'
CTRL="  - {}"; for k in 0 1 2 3; do CTRL="$CTRL
  - {A$k: 1}"; done; CTRL=$(printf "$CTRL")
one() {  # one copy: $1 tag, $2 segs, $3 cuda-visible ("" = CPU)
  local tag=$1 segs=$2 cvd=$3 d=$OUT/$1; mkdir -p $d/games
  cat > $d/games/ref_basic.yaml <<EOG
game:
  name: ref_basic
  env_name: Gym-RefDoom-basic-v0
  backend: plugin
  adapter: ref_gym_adapter:RefGymAdapter
  gym_id: "vizdoom_scenario_env:RefDoom-basic-v0"
  timing: synchronous
  streams: 2
  death: info
  audio: {enabled: false, sample_rate: 22050}
  controller:
$CTRL
  diagnostic_reward: {native: 0.01}
  return_log: $d/returns.jsonl
primary: {}
EOG
  ( cd $W/code; t0=$(date +%s)
    PROBE_OUT=$d/probe.jsonl CUDA_VISIBLE_DEVICES=$cvd PYTHONPATH=$W/code:$W:$W/code/tools PORT_GAMES_DIR=$d/games PORT_SEG=256 PORT_SEGS=$segs PORT_STREAMS=2 \
    PORT_TRAIN_ITERS=16 PORT_WM_EVERY=32 PORT_ASYNC_WM=0 PORT_THREADS=4 PORT_LOG_LEVEL=INFO PORT_OVERLAY="$OVL" \
    /usr/bin/time -v $PY $W/probe.py tour --order ref_basic --seed 1 --out $d/tour > $d/stdout.txt 2> $d/time.txt
    echo "rc=$? wall=$(( $(date +%s) - t0 ))" > $d/wall.txt; gzip -f $d/tour/run.log 2>/dev/null ) &
  PIDS="$PIDS $!"
}
level() {  # $1 name, $2 k, $3 segs, $4 cvd
  echo "LEVEL $1 k=$2 segs=$3 start $(date -u +%T)"
  ( while sleep 5; do nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits; done ) > $OUT/$1.smi & sp=$!
  PIDS=""; for i in $(seq 1 $2); do one $1_c$i $3 "$4"; done; wait $PIDS
  kill $sp 2>/dev/null; echo "LEVEL $1 end $(date -u +%T)"
}
level gpu_k1 1 8 0
level gpu_k2 2 8 0
level gpu_k3 3 8 0
level cpu_k1 1 4 ""
$PY - "$OUT" <<'EOP'
import json, os, sys, glob, re
out = sys.argv[1]; res = {}
for d in sorted(glob.glob(out + "/*_c*")):
    rows = [json.loads(l) for l in open(d + "/returns.jsonl")] if os.path.exists(d + "/returns.jsonl") else []
    rate = None
    if len(rows) > 2 and rows[-1]["t"] > rows[0]["t"]:
        rate = (rows[-1]["steps"] - rows[0]["steps"]) / (rows[-1]["t"] - rows[0]["t"])
    tv = open(d + "/time.txt").read() if os.path.exists(d + "/time.txt") else ""
    m = re.search(r"Maximum resident set size \(kbytes\): (\d+)", tv)
    w = open(d + "/wall.txt").read().strip() if os.path.exists(d + "/wall.txt") else ""
    res[os.path.basename(d)] = {"decisions_per_s": rate and round(rate, 2), "last_steps": rows[-1]["steps"] if rows else 0,
                                "peak_rss_gb": m and round(int(m.group(1)) / 1e6, 2), "wall": w}
for f in sorted(glob.glob(out + "/*.smi")):
    v = [l.split(",") for l in open(f) if "," in l]
    res[os.path.basename(f)] = {"peak_vram_mib": max((int(a) for a, b in v), default=None),
                                "mean_util": round(sum(int(b) for a, b in v) / len(v), 1) if v else None}
json.dump(res, open(out + "/bench.json", "w"), indent=1); print(json.dumps(res, indent=1))
EOP
rm -rf $W
