#!/bin/bash
# GOV-038 3.15 (owner 2026-12-28: "yes go ahead ... make sure we are not queuing tests that give unnecessary results"): only WAITING jobs are touched.
set -euo pipefail
st() { squeue -h -j "$1" -o %T; }
gone="$(seq 1380 1401) 1404 1405 $(seq 1408 1418)"; stay="1340 1342 1344 1346 1341 1343 1345 1347 1348 1406 1407"
for j in $gone $stay; do [ "$(st $j)" = PENDING ] || { echo "$j is $(st $j), not PENDING: nothing changed"; exit 1; }; done
squeue -h -o "%i %j %T %E" > runs/q_20261228_before_repair.txt
sudo -n scontrol update jobid=1406 dependency=afterok:1341:1343:1345:1347:1348
p=4098999000; for j in 1340 1342 1344 1346; do sudo -n scontrol update jobid=$j dependency=; sudo -n scontrol update jobid=$j priority=$p; p=$((p-1000)); done
scancel --state=PENDING $gone
sleep 3; squeue -o "%i %j %T %Q %E" | sort -k4 -nr | cut -c1-170
