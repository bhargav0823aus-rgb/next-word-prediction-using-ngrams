import pytest

from nextword.evaluate import perplexity
from nextword.models import END, UNK, AddOne, Counts, Interpolated, KneserNey, make_vocab, prepare, seeded

RAW = [s.split() for s in ["i live in San Francisco", "she lives in San Francisco", "we love San Francisco", "i live near the city",
                           "the city is big", "a city by the sea", "i love the sea", "she lives in the city"]] * 2
VOCAB = make_vocab(RAW, 2)
SENTENCES = prepare(RAW, VOCAB)
CONTEXTS = [[], ["i"], ["i", "live"], ["in", "San"], ["never", "seen"], ["the"], ["love", "the"]]


def models(order):
    counts = Counts(SENTENCES, order)
    return [AddOne(counts, len(VOCAB), order), Interpolated(counts, len(VOCAB), order).tune(SENTENCES), KneserNey(counts, len(VOCAB), order)]


@pytest.mark.parametrize("order", [2, 3])
@pytest.mark.parametrize("context", CONTEXTS, ids=" ".join)
def test_probabilities_add_up_to_one(order, context):
    for m in models(order):
        assert sum(m.prob(context, w) for w in VOCAB) == pytest.approx(1)


def test_add_one_by_hand():
    m = AddOne(Counts(SENTENCES, 2), len(VOCAB), 2)
    assert m.prob(["San"], "Francisco") == pytest.approx((6 + 1) / (6 + len(VOCAB)))  # "San" appears 6 times


def test_kneser_ney_knows_francisco_only_follows_san():
    counts = Counts(SENTENCES, 2)
    m = KneserNey(counts, len(VOCAB), 2)
    assert counts.next[0][()]["Francisco"] == counts.next[0][()]["San"] == 6
    assert m.tables[0][()]["Francisco"] == 1 and m.tables[0][()]["city"] == 2
    assert m.prob(["big"], "Francisco") < m.prob(["big"], "city")


@pytest.mark.parametrize("order", [2, 3])
def test_nothing_is_ever_impossible(order):
    # "Francisco" follows "San" every single time, yet other words must keep a small chance.
    for m in models(order):
        assert all(m.prob(context, w) > 0 for context in CONTEXTS for w in VOCAB)


def test_unknown_words():
    assert prepare([["zebra", "city"]], VOCAB) == [[UNK, "city", END]]


def test_learning_helps():
    good, bad = models(3)[2], AddOne(Counts([], 3), len(VOCAB), 3)
    assert perplexity(good, SENTENCES) < perplexity(bad, SENTENCES) == pytest.approx(len(VOCAB))


def test_writing_is_repeatable_and_stops():
    m = models(2)[2]
    assert m.write(seeded(1)) == m.write(seeded(1)) and len(m.write(seeded(2), most=5).split()) <= 5
