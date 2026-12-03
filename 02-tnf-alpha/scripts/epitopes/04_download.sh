#!/bin/bash
# Download original mmCIF files for the selected entries from RCSB. Logs UTC time, URL, sha256, size.
set -u
OUT=/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha/references/complexes/raw
LOG=$OUT/download_log.tsv
[ -f $LOG ] || printf "utc_time\tpdb_id\turl\thttp_status\tbytes\tsha256\n" > $LOG
for id in "$@"; do
  f=$OUT/${id}.cif
  if [ -s $f ]; then echo "skip $id (exists)"; continue; fi
  url=https://files.rcsb.org/download/${id}.cif
  st=$(curl -sS -o $f -w "%{http_code}" $url)
  printf "%s\t%s\t%s\t%s\t%s\t%s\n" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" $id $url $st $(stat -c %s $f) $(sha256sum $f | cut -d' ' -f1) >> $LOG
  sleep 0.5
done
