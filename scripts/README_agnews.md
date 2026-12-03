# AG News, Table 1 reproduction
`scripts/agnews_table1.sh [metrics.json]` downloads AG News, builds fastText (needs g++, make, perl, curl),
trains unigram and bigram models (dim 10, lr 0.25, epoch 5, bucket 1e7, minCount 1; single thread, fixed seed),
and writes test accuracy (P@1) to the metrics JSON. Paper: 91.5 (unigram), 92.5 (bigram).
