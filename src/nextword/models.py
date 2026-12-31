"""Three ways to handle word sequences the model has never seen.

An n-gram model guesses the next word from the last few words, by counting. The trouble is that most
sentences contain a sequence that never appeared in training. "Smoothing" decides what to do then.
"""
import random
from collections import Counter, defaultdict

UNK, START, END = "<unk>", "<s>", "</s>"


def make_vocab(sentences, at_least=3):
    counts = Counter(w for s in sentences for w in s)
    return {w for w, c in counts.items() if c >= at_least} | {UNK, END}


def prepare(sentences, vocab):
    return [[w if w in vocab else UNK for w in s] + [END] for s in sentences]


class Counts:
    """For each context (tuple of words), how often each next word followed it."""

    def __init__(self, sentences, order):
        self.order, self.next = order, [defaultdict(Counter) for _ in range(order)]
        for s in sentences:
            padded = [START] * (order - 1) + s
            for i in range(order - 1, len(padded)):
                for n in range(order):
                    self.next[n][tuple(padded[i - n:i])][padded[i]] += 1
        self.total = [{c: sum(t.values()) for c, t in table.items()} for table in self.next]


class Model:
    def context(self, words):
        k = self.order - 1
        return tuple(([START] * k + list(words))[-k:]) if k else ()

    def write(self, rng, start=(), most=30):
        """Pick each next word at random, in proportion to its probability."""
        out = list(start)
        while len(out) < most:
            options = self.likely_next(out)
            word = rng.choices([w for w, _ in options], [p for _, p in options])[0]
            if word == END:
                break
            out.append(word)
        return " ".join(out)

    def likely_next(self, words, top=None):
        """Words that followed this context, or a shorter one if there are none."""
        ctx = self.context(words)
        while ctx and not self.counts.next[len(ctx)].get(ctx):
            ctx = ctx[1:]
        seen = [w for w in self.counts.next[len(ctx)][ctx] if w != UNK] or [END]
        scored = sorted(((w, self.prob(words, w)) for w in seen), key=lambda r: (-r[1], r[0]))
        return scored[:top]


class AddOne(Model):
    """Pretend every word was seen one more time than it was. Simple, and far too generous to rare words."""

    def __init__(self, counts, vocab_size, order, extra=1.0):
        self.counts, self.order, self.v, self.extra = counts, order, vocab_size, extra

    def prob(self, words, w):
        ctx = self.context(words)
        n = len(ctx)
        seen = self.counts.next[n].get(ctx)
        return ((seen[w] if seen else 0) + self.extra) / (self.counts.total[n].get(ctx, 0) + self.extra * self.v)


class Interpolated(Model):
    """Mix the long-context, short-context and no-context guesses with fixed weights."""

    def __init__(self, counts, vocab_size, order):
        self.counts, self.order, self.v = counts, order, vocab_size
        self.weights = [1 / (order + 1)] * (order + 1)

    def parts(self, words, w):
        ctx, out = self.context(words), [1 / self.v]
        for n in range(self.order):
            c = ctx[len(ctx) - n:]
            total = self.counts.total[n].get(c, 0)
            # A context never seen in training has no opinion, so it repeats the shorter context's answer.
            out.append(self.counts.next[n][c][w] / total if total else out[-1])
        return out

    def prob(self, words, w):
        return sum(a * p for a, p in zip(self.weights, self.parts(words, w)))

    def tune(self, sentences, rounds=15):
        """EM: give each part credit for the words it predicted well, then use the credit as new weights."""
        rows = [self.parts(s[:i], w) for s in sentences for i, w in enumerate(s)]
        for _ in range(rounds):
            credit = [0.0] * len(self.weights)
            for r in rows:
                mix = [a * p for a, p in zip(self.weights, r)]
                total = sum(mix)
                for i, m in enumerate(mix):
                    credit[i] += m / total
            self.weights = [c / len(rows) for c in credit]
        return self


class KneserNey(Model):
    """Two ideas make this the best of the three.

    1. Take a little off every count, and share it out using the shorter context.
    2. In the shorter contexts, do not ask "how common is this word?" but "after how many different
       words does it appear?". "Francisco" is common, but only ever after "San".
    """

    def __init__(self, counts, vocab_size, order):
        self.counts, self.order, self.v = counts, order, vocab_size
        # Below the top level, a word's count becomes the number of different words seen before it.
        self.tables = [defaultdict(Counter) for _ in range(order - 1)] + [counts.next[order - 1]]
        for n in range(order - 1):
            for ctx, followers in counts.next[n + 1].items():
                for w in followers:
                    self.tables[n][ctx[1:]][w] += 1
        self.discounts, self.stats = [], []
        for table in self.tables:
            sizes = Counter(c for t in table.values() for c in t.values() if c <= 4)
            n1, n2, n3, n4 = (sizes[i] or 1 for i in (1, 2, 3, 4))
            y = n1 / (n1 + 2 * n2)
            d = [0, 1 - 2 * y * n2 / n1, 2 - 3 * y * n3 / n2, 3 - 4 * y * n4 / n3]  # Chen and Goodman's formulas
            # On very small texts the formulas can fail. Half of the count is a safe fallback.
            self.discounts.append([0] + [x if 0 < x < i else i / 2 for i, x in enumerate(d[1:], 1)])
            d = self.discounts[-1]
            stats = {}
            for ctx, t in table.items():
                total = sum(t.values())
                stats[ctx] = (total, sum(d[min(c, 3)] for c in t.values()) / total)
            self.stats.append(stats)

    def levels(self, words, w):
        """The probability after each step: no information, no context, one word of context, two..."""
        ctx, out = self.context(words), [1 / self.v]
        for n in range(self.order):  # start with no context and work up to the longest
            c = ctx[len(ctx) - n:]
            stat = self.stats[n].get(c)
            if stat is None:  # never seen this context, so keep the answer from the shorter one
                out.append(out[-1])
                continue
            total, shared = stat
            count = self.tables[n][c].get(w, 0)
            out.append(max(count - self.discounts[n][min(count, 3)], 0) / total + shared * out[-1])
        return out

    def prob(self, words, w):
        return self.levels(words, w)[-1]


def seeded(seed):
    return random.Random(seed)
