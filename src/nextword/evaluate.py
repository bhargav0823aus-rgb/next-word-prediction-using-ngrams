"""Perplexity on held-out Wikipedia text. Lower is better.

A perplexity of 100 means the model is as unsure as if it were choosing between 100 equally likely words.
"""
import json
import math
import os
from collections import Counter
from pathlib import Path

import pandas as pd

from .models import START, UNK, AddOne, Counts, Interpolated, KneserNey, make_vocab, prepare, seeded

DATA = Path(os.environ.get("DATA_DIR", "data"))


def load(split):
    rows = pd.read_parquet(DATA / f"wikitext_{split}.parquet")["text"]
    lines = [r.strip() for r in rows if r.strip() and not r.strip().startswith("=")]
    return [s.split() for line in lines for s in line.replace(" . ", " .\n").split("\n") if s.strip()]


def perplexity(model, sentences):
    logs = [math.log(model.prob(s[:i], w)) for s in sentences for i, w in enumerate(s)]
    return math.exp(-sum(logs) / len(logs))


def words_before(sentences, word, top=12):
    """Which words come right before this one? The most common ones, with their counts."""
    found = Counter(a for s in sentences for a, b in zip([START] + s, s) if b == word)
    return found.most_common(top)


def main():
    train = load("train")
    vocab = make_vocab(train)
    train, val, test = prepare(train, vocab), prepare(load("validation"), vocab), prepare(load("test"), vocab)
    words = sum(map(len, test))
    report = {"train_words": sum(map(len, train)), "test_words": words, "vocabulary": len(vocab),
              "unknown_in_test": round(sum(w == UNK for s in test for w in s) / words, 4), "perplexity": {}}
    counts = Counts(train, 4)
    for order in (1, 2, 3, 4):
        extra = min((1.0, 0.1, 0.01, 0.001), key=lambda x: perplexity(AddOne(counts, len(vocab), order, x), val[:1500]))
        models = {"add one": AddOne(counts, len(vocab), order), "add a little": AddOne(counts, len(vocab), order, extra),
                  "interpolated": Interpolated(counts, len(vocab), order).tune(val[:4000])}
        if order > 1:
            models["Kneser-Ney"] = KneserNey(counts, len(vocab), order)
        report["perplexity"][order] = {k: round(perplexity(m, test), 1) for k, m in models.items()}
        report["perplexity"][order]["best small amount"] = extra
        print(order, report["perplexity"][order], flush=True)
    padded = [[START] * 3 + s for s in test]
    seen = [sum(s[i] in counts.next[n].get(tuple(s[i - n:i]), ()) for s in padded for i in range(3, len(s))) / words for n in range(4)]
    report["test_sequences_seen_in_training"] = {f"{n + 1} words": round(x, 3) for n, x in enumerate(seen)}
    kn = models["Kneser-Ney"]
    report["samples"] = {str(o): [KneserNey(counts, len(vocab), o).write(seeded(i), ("The",)) for i in range(3)] for o in (2, 4)}
    report["next_words"] = {p: [[w, round(q, 3)] for w, q in kn.likely_next(p.split(), 5)] for p in ("in the United", "at the end of the", "he was born in")}
    # Two words that are exactly as common as each other, but used very differently.
    report["same_count_different_use"] = {
        w: {"times_seen": counts.next[0][()][w], "different_words_before": kn.tables[0][()][w],
            "plain_probability": counts.next[0][()][w] / counts.total[0][()], "kneser_ney_probability": kn.levels([], w)[1],
            "words_before": words_before(train, w)}
        for w in ("States", "received")}
    united = "in the United".split()
    report["in the United ..."] = {
        "times_seen": counts.total[3][tuple(united)], "followed_by_States": counts.next[3][tuple(united)]["States"],
        "add_one": models["add one"].prob(united, "States"),
        "kneser_ney_by_level": {w: kn.levels(united, w) for w in ("States", "Kingdom", "received")}}
    Path("results").mkdir(exist_ok=True)
    Path("results/metrics.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "perplexity"}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
