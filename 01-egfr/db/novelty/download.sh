#!/bin/bash
# Download all raw sequence sources for the novelty screen (run on a node WITH internet).
cd /gpfs/gibbs/pi/gerstein/yj329/EGFR/db/novelty/raw
dl() { # url out
  [ -s "$2.done" ] && return
  curl -sSL --retry 5 --retry-delay 5 -C - -o "$2" "$1" && touch "$2.done" || echo "FAILED $1"
}
dl https://ftp.uniprot.org/pub/databases/uniprot/current_release/knowledgebase/complete/uniprot_sprot.fasta.gz uniprot_sprot.fasta.gz &
dl https://files.wwpdb.org/pub/pdb/derived_data/pdb_seqres.txt.gz pdb_seqres.txt.gz &
dl https://opig.stats.ox.ac.uk/webapps/plabdab/static/downloads/paired_sequences.csv.gz plabdab_paired.csv.gz &
dl https://opig.stats.ox.ac.uk/webapps/plabdab/static/downloads/unpaired_sequences.csv.gz plabdab_unpaired.csv.gz &
wait
for f in kipo epo jpo uspto; do
  dl https://ftp.ebi.ac.uk/pub/databases/fastafiles/patent/$f.gz patent_$f.fasta.gz &
done
wait
echo ALLDONE
