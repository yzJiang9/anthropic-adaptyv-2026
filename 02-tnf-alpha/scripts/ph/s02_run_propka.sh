#!/usr/bin/env bash
# TASK I step 1: run PROPKA 3.5.1 (venv_analysis) on the trimers and isolated protomers.
# Output: targets/ph/propka_raw/<stem>.pka (default pKa), targets/ph/propka_raw/coupled/<stem>_alt_state.pka (-d), logs/, propka_run_manifest.tsv
# No options other than those listed in `propka3 --help` are used: default run; -d (--display-coupled-residues) for the second pass.
set -euo pipefail
PROJ=/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha
source "$PROJ/environment/env.sh"
PROPKA="$PROJ/environment/venv_analysis/bin/propka3"
IN="$PROJ/targets/ph/input"
OUT="$PROJ/targets/ph/propka_raw"
mkdir -p "$OUT/logs" "$OUT/coupled"
MAN="$OUT/propka_run_manifest.tsv"
echo -e "utc_time\tpass\tinput\toutput\texit_code\tpropka_version\tinput_sha256\toutput_sha256" > "$MAN"
VER=$("$PROPKA" --version 2>&1 | tr -d '\n')

run_one () {   # pass, subdir, extra-args, stem
  local pass="$1" sub="$2" extra="$3" stem="$4"
  local d="$OUT"; [[ -n "$sub" ]] && d="$OUT/$sub"
  ( cd "$d" && nice -n 10 "$PROPKA" $extra "$IN/$stem.pdb" > "$OUT/logs/${stem}.${pass}.log" 2>&1 ) && rc=0 || rc=$?
  local ish osh="NA" oname="$stem.pka"
  [[ "$pass" == "coupled" ]] && oname="${stem}_alt_state.pka"   # propka3 -d writes <stem>_alt_state.pka
  ish=$(sha256sum "$IN/$stem.pdb" | cut -d' ' -f1)
  [[ -f "$d/$oname" ]] && osh=$(sha256sum "$d/$oname" | cut -d' ' -f1)
  echo -e "$(date -u +%Y-%m-%dT%H:%M:%SZ)\t$pass\t${stem}.pdb\t${d#$PROJ/}/$oname\t$rc\t$VER\t$ish\t$osh" >> "$MAN"
  echo "[$pass] $stem rc=$rc"
}

# primary models: human_trimer, mouse_trimer (targets/prepared copies); sensitivity: human_trimer_deposited (Leu143), human_trimer_mouseD143 (own graft)
TRIMERS="human_trimer mouse_trimer human_trimer_deposited human_trimer_mouseD143"
PROTOMERS="human_chainA human_chainB human_chainC mouse_chainA mouse_chainB mouse_chainC human_deposited_chainA human_deposited_chainB human_deposited_chainC human_mouseD143_chainA human_mouseD143_chainB human_mouseD143_chainC"
for s in $TRIMERS $PROTOMERS; do run_one default "" "" "$s"; done
for s in $TRIMERS; do run_one coupled coupled "-d" "$s"; done
