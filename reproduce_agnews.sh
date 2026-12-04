#!/usr/bin/env bash
# Reproduce Table 1 (AG News) of "Bag of Tricks for Efficient Text Classification".
# Usage: ./reproduce_agnews.sh <unigram|bigram>  -> writes metrics_<mode>.json (accuracy in [0,1])
set -euo pipefail
# LR env var overrides learning rate (upstream default is 0.1)
cd "$(dirname "$0")"
MODE="${1:?usage: $0 unigram|bigram}"
case "$MODE" in unigram) NG=1;; bigram) NG=2;; *) echo "bad mode" >&2; exit 2;; esac
[ -x ./fasttext ] || make -j4
D=data/ag_news; mkdir -p "$D"
BASE=https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/data/ag_news_csv
for s in train test; do
  [ -s "$D/$s.csv" ] || curl -fsSL "$BASE/$s.csv" -o "$D/$s.csv"
  python3 - "$D/$s.csv" "$D/$s.txt" <<'PY'
import csv, re, sys
with open(sys.argv[1], newline='', encoding='utf-8') as f, open(sys.argv[2], 'w', encoding='utf-8') as o:
    for lab, title, desc in csv.reader(f):
        t = (title + " " + desc).lower()
        t = re.sub(r"([.!?,'/()\"])", r" \1 ", t.replace("\\", " "))
        o.write("__label__%s %s\n" % (lab, " ".join(t.split())))
PY
done
./fasttext supervised -input "$D/train.txt" -output "$D/model_$MODE" -dim 10 -lr "${LR:-0.25}" \
  -epoch 5 -wordNgrams "$NG" -bucket 10000000 -minCount 1 -loss softmax -thread 4 -seed 1
OUT=$(./fasttext test "$D/model_$MODE.bin" "$D/test.txt")
echo "$OUT"
P=$(echo "$OUT" | awk '/^P@1/{print $2}')
echo "{\"accuracy\": $P}" > "metrics_$MODE.json"
