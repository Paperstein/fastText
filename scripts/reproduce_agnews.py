#!/usr/bin/env python3
"""Reproduce fastText Table 1 (AG News): unigram and bigram test accuracy.

Builds the C++ binary (if needed), downloads AG News, trains, evaluates,
and writes metrics JSON. Standard library only.
"""
import csv, io, json, os, re, subprocess, sys, urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "agnews_data")
BASE = "https://raw.githubusercontent.com/mhjabreel/CharCNN/master/data/ag_news_csv/"
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "metrics.json")


def norm(t):
    t = t.lower().replace("\\", " ")
    t = re.sub(r"([.!?,'/()\"])", r" \1 ", t)
    return " ".join(t.split())


def prep(name):
    raw = urllib.request.urlopen(BASE + name + ".csv", timeout=120).read().decode("utf-8")
    path = os.path.join(DATA, name + ".txt")
    n = 0
    with open(path, "w") as f:
        for row in csv.reader(io.StringIO(raw)):
            f.write("__label__%s %s\n" % (row[0], norm(row[1] + " " + row[2])))
            n += 1
    print(name, n, "examples", flush=True)
    return path


def main():
    os.makedirs(DATA, exist_ok=True)
    binary = os.path.join(ROOT, "fasttext")
    if not os.path.exists(binary):
        subprocess.check_call(["make", "-j4"], cwd=ROOT)
    train, test = prep("train"), prep("test")
    metrics = {}
    for key, ngrams in (("agnews_unigram_acc", 1), ("agnews_bigram_acc", 2)):
        model = os.path.join(DATA, key)
        subprocess.check_call([binary, "supervised", "-input", train, "-output", model,
                               "-dim", "10", "-lr", "0.25", "-epoch", "5",
                               "-wordNgrams", str(ngrams), "-bucket", "10000000",
                               "-thread", "4", "-seed", "0", "-verbose", "1"])
        out = subprocess.check_output([binary, "test", model + ".bin", test, "1"]).decode()
        print(out, flush=True)
        p1 = float(re.search(r"P@1\s+([0-9.]+)", out).group(1))
        metrics[key] = round(p1 * 100, 2)
    with open(OUT, "w") as f:
        json.dump(metrics, f, indent=2)
    print(metrics)


if __name__ == "__main__":
    main()
