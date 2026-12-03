#!/bin/bash
# Unattended driver: repeated waves (new backbones -> redesign -> pH scoring -> audit -> validation -> robust pH -> final selection) until the stop time.
# usage: sbatch -p priority -A prio_gerstein -c 8 --mem=24G -t 36:00:00 -J overnight round2/overnight.sh "<stop time, e.g. 2026-10-03 05:00>" [first wave index]
E=/gpfs/gibbs/pi/gerstein/yj329/EGFR; cd $E; STOP=$(date -d "$1" +%s); i=${2:-2}
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
collect_bg() {   # BoltzGen designs of finished production jobs -> boltzgen/designs_all.csv (only after the job ended; collect.py reads final outputs)
  if ! squeue -u $USER -h -o "%j" | grep -q "^bg_"; then
    env -u PYTHONPATH bash -c "source boltzgen/env.sh; tools/boltzgen_venv/bin/python boltzgen/collect.py --mode passed --drop-vhh" 2>&1 | tail -n 3
  else
    # some runs may have finished while others are still going: collect whatever has final outputs
    env -u PYTHONPATH bash -c "source boltzgen/env.sh; tools/boltzgen_venv/bin/python boltzgen/collect.py --mode passed --drop-vhh" 2>&1 | tail -n 3 || true
  fi
}
while squeue -u $USER -h -o "%j" | grep -q "^wave_w1$"; do sleep 60; done
log "w1 finished; starting cycles"
MINHIS=1 bash round2/wave.sh w1b 1 > round2/logs/wave_w1b.out 2>&1; log "w1b done"
while [ $(date +%s) -lt $STOP ]; do
  log "cycle $i: BoltzGen collect"; collect_bg
  log "cycle $i: wave o$i (min acid 2)"; bash round2/wave.sh o$i 2 > round2/logs/wave_o$i.out 2>&1
  log "cycle $i: wave o${i}b (min acid 1, MINHIS=1)"; MINHIS=1 bash round2/wave.sh o${i}b 1 > round2/logs/wave_o${i}b.out 2>&1
  i=$((i+1)); log "cycle done; sleeping 20 min"; sleep 1200
done
log "driver finished"
