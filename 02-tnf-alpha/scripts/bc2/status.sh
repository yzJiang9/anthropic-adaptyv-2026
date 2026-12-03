#!/bin/bash
# compact production status: my BC2 jobs in the queue + per-campaign counts (trajectories / scored candidates / accepted) + stage of termination
TNF=/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha
nl() { if [ -f "$1" ]; then echo $(( $(wc -l < "$1") - 1 )); else echo 0; fi; }
date -u +"%FT%TZ"
squeue -u "$USER" -o "%.10i %.34j %.8T %.9M %.5C %.5m %r" | grep -E "bc2_|af2mm" | grep -v Dependency
for f in "$TNF"/designs_raw/bc2_E*_r*; do
  [ -d "$f" ] || continue
  case "$f" in *smk*) continue;; esac
  t=$(nl "$f/1_Trajectories/!_Trajectories.csv")
  r=$(nl "$f/2_Refolded/!_Refolded.csv")
  a=$(nl "$f/3_Ranked/!_Ranked.csv")
  term=$(awk -F, 'NR>1{n[$7==""?"done":$7]++} END{for(k in n) printf "%s:%d ",k,n[k]}' "$f/1_Trajectories/!_Trajectories.csv" 2>/dev/null)
  echo "$(basename $f): trajectories=$t scored=$r accepted=$a terminated[$term]"
done
