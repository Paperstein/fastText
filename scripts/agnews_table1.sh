#!/usr/bin/env bash
# Reproduces Table 1 (AG News only) of "Bag of Tricks for Efficient Text
# Classification" (arXiv 1607.01759): unigram and bigram test accuracy.
# Usage: scripts/agnews_table1.sh [metrics.json]   (run from anywhere)
set -euo pipefail
cd "$(dirname "$0")/.."
METRICS="${1:-metrics.json}"
DATADIR=data; RESULTDIR=result; SEED=1
mkdir -p "$DATADIR" "$RESULTDIR"

normalize_text() {
  tr '[:upper:]' '[:lower:]' | sed -e 's/^/__label__/g' | \
    sed -e "s/'/ ' /g" -e 's/"//g' -e 's/\./ \. /g' -e 's/<br \/>/ /g' \
        -e 's/,/ , /g' -e 's/(/ ( /g' -e 's/)/ ) /g' -e 's/\!/ \! /g' \
        -e 's/\?/ \? /g' -e 's/\;/ /g' -e 's/\:/ /g' | tr -s " " | \
    perl -MList::Util=shuffle -e 'srand(1); print shuffle(<>);'
}

if [ ! -f "$DATADIR/ag_news.train" ]; then
  # The Google Drive id used by classification-results.sh is unreliable; use a mirror of the same CSVs.
  BASE=https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/data/ag_news_csv
  for s in train test; do
    curl -fsSL "$BASE/$s.csv" -o "$DATADIR/ag_news_$s.csv"
    normalize_text < "$DATADIR/ag_news_$s.csv" > "$DATADIR/ag_news.$s"
  done
fi

make -j4 fasttext

acc() { # name ngrams
  ./fasttext supervised -input "$DATADIR/ag_news.train" -output "$RESULTDIR/ag_$1" \
    -dim 10 -lr 0.25 -wordNgrams "$2" -minCount 1 -bucket 10000000 -epoch 5 \
    -thread 1 -seed $SEED >/dev/null
  ./fasttext test "$RESULTDIR/ag_$1.bin" "$DATADIR/ag_news.test" | awk '/^P@1/{print $2}'
}
UNI=$(acc unigram 1); BI=$(acc bigram 2)
echo "unigram=$UNI bigram=$BI"
printf '{"ag_news_unigram_accuracy": %s, "ag_news_bigram_accuracy": %s}\n' "$UNI" "$BI" > "$METRICS"
