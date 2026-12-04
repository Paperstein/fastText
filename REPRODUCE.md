# Reproducing Table 1 (AG News) of arXiv:1607.01759
Requires g++, make, curl, python3. Run `./reproduce_agnews.sh unigram` and `./reproduce_agnews.sh bigram`.
Writes `metrics_<mode>.json` with `accuracy` (0-1). Paper: unigram 0.915, bigram 0.925.
