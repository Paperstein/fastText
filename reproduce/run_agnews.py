"""Reproduce fastText Table 1 (AG News): unigram and bigram test accuracy.

Usage: python reproduce/run_agnews.py   (run from the repo root, after `make`)
Writes metrics.json in the repo root.
"""
import csv, io, json, re, subprocess, tarfile, urllib.request
from pathlib import Path

URL = "https://s3.amazonaws.com/fast-ai-nlp/ag_news_csv.tgz"
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data_agnews"
FT = str(ROOT / "fasttext")
SEED = 1


def norm(s):
    s = s.lower().replace("\\", " ")
    s = re.sub(r"([.!?,'/()\"\-:;])", r" \1 ", s)
    return " ".join(s.split())


def prepare():
    DATA.mkdir(exist_ok=True)
    raw = urllib.request.urlopen(URL).read()
    with tarfile.open(fileobj=io.BytesIO(raw)) as t:
        for split in ("train", "test"):
            f = t.extractfile(f"ag_news_csv/{split}.csv")
            rows = csv.reader(io.TextIOWrapper(f, encoding="utf-8"))
            with open(DATA / f"{split}.txt", "w") as out:
                for r in rows:
                    out.write(f"__label__{r[0]} {norm(r[1] + ' ' + r[2])}\n")


def run(name, ngrams, **extra):
    model = str(DATA / name)
    subprocess.run([FT, "supervised", "-input", str(DATA / "train.txt"), "-output", model,
                    "-dim", "10", "-lr", "0.25", "-epoch", "5", "-wordNgrams", str(ngrams),
                    "-bucket", "10000000", "-thread", "4", "-seed", str(SEED), "-verbose", "1"],
                   check=True)
    out = subprocess.run([FT, "test", model + ".bin", str(DATA / "test.txt")],
                         check=True, capture_output=True, text=True).stdout
    print(out)
    return float(re.search(r"P@1\s+([0-9.]+)", out).group(1)) * 100


if __name__ == "__main__":
    prepare()
    m = {"agnews_unigram_acc": run("uni", 1), "agnews_bigram_acc": run("bi", 2)}
    print(m)
    (ROOT / "metrics.json").write_text(json.dumps(m, indent=2))
