#!/bin/bash
# Mouse canonical-transcript exon coordinates (all biotypes), one BioMart query per chromosome, completion stamp checked.
# Usage: 00_fetch_exons.sh OUTDIR     writes OUTDIR/exons_<chr>.tsv (header line added), then OUTDIR/exons_canonical.tsv.gz + fetch.log
set -u
out=$1; mkdir -p "$out"; cd "$out" || exit 2
ATTRS="ensembl_gene_id ensembl_transcript_id ensembl_exon_id rank exon_chrom_start exon_chrom_end strand chromosome_name gene_biotype external_gene_name"
fail=0
for c in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 X Y MT; do
  q=q_$c.xml
  { printf '%s' '<?xml version="1.0" encoding="UTF-8"?><!DOCTYPE Query><Query virtualSchemaName="default" formatter="TSV" header="0" uniqueRows="1" datasetConfigVersion="0.6" completionStamp="1"><Dataset name="mmusculus_gene_ensembl" interface="default">'
    printf '<Filter name="chromosome_name" value="%s"/><Filter name="transcript_is_canonical" excluded="0"/>' "$c"
    for a in $ATTRS; do printf '<Attribute name="%s"/>' "$a"; done
    printf '%s' '</Dataset></Query>'; } > "$q"
  ok=0
  for try in 1 2 3 4; do
    curl -s --max-time 900 -o "exons_$c.tsv" --data-urlencode "query@$q" "https://www.ensembl.org/biomart/martservice"
    if tail -1 "exons_$c.tsv" 2>/dev/null | grep -q '\[success\]'; then ok=1; break; fi
    sleep 5
  done
  n=$(wc -l < "exons_$c.tsv" 2>/dev/null || echo 0)
  if [ "$ok" = 1 ]; then echo "$c ok rows=$((n-1))"; else echo "$c FAILED"; fail=1; fi
done 2>&1 | tee fetch.log
grep -q FAILED fetch.log && { echo "incomplete chromosomes, not concatenating"; exit 1; }
{ printf '%s\n' "$ATTRS" | tr ' ' '\t'; for c in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 X Y MT; do grep -v '^\[success\]' "exons_$c.tsv"; done; } | gzip -9 > exons_canonical.tsv.gz
echo "written $(gzip -dc exons_canonical.tsv.gz | wc -l) lines"
