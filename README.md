# Predict the Next Word

<!-- series -->
*Project 5 of 20 in my NLP from scratch series. Previous: [Fix My Spelling](https://github.com/bhargav0823aus-rgb/fix-my-spelling) · next: [Is This Spam?](https://github.com/bhargav0823aus-rgb/is-this-spam)*
<!-- /series -->

Type *in the United* on a phone and it suggests *States*. The oldest way to do that is to count: read a lot of text and remember what usually comes next. A model that looks at the last few words like this is called an **n-gram model**.

Counting is easy. The hard part is deciding what to do about word sequences you have **never seen**. In the test text used here, only 1 in 5 four-word sequences ever appeared in training. A model that calls the other four impossible is useless.

![How Kneser-Ney blends long and short context](images/how-it-works.png)

## Three answers to the same problem

### 1. Add one: pretend you saw everything once more

*in the United* appears 345 times in training, and 270 of those are followed by *States*. The obvious estimate is 270 / 345 = 78%.

"Add one" adds a pretend sighting for all 32,996 words in the vocabulary:

`(270 + 1) / (345 + 32,996) = 0.8%`

The pretend counts drown the real ones. And it gets worse with longer contexts, because they have fewer real counts to begin with.

### 2. Interpolation: blend long and short context

Ask three questions: what follows *in the United*? What follows *the United*? What follows *United*? Then mix the answers with fixed weights, learned from held-out text.

### 3. Kneser-Ney: ask a better question

This is the clever one. These two words appear **exactly as often** in the training text:

| Word | Times seen | Different words before it | Plain count says | Kneser-Ney says |
|---|---|---|---|---|
| States | 783 | **6** | 0.038% | 0.001% |
| received | 783 | **288** | 0.038% | 0.047% |

If you have no idea what comes next, which is the better guess? *States* almost always follows *United*. Anywhere else it is a poor bet. *Received* turns up after all sorts of words.

So when Kneser-Ney has to fall back on a shorter context, it does not ask "how common is this word?". It asks **"after how many different words does it appear?"**. That makes *received* 50 times more likely than *States*, until the word *United* appears:

![Building up a probability](results/levels.png)

## How the code works

[models.py](src/nextword/models.py) has all three models. The heart of Kneser-Ney is a short loop that starts with no context and works up:

```python
for n in range(self.order):
    c = ctx[len(ctx) - n:]
    ...
    total, shared = stat
    count = self.tables[n][c].get(w, 0)
    out.append(max(count - self.discounts[n][min(count, 3)], 0) / total + shared * out[-1])
```

In words: take a little off every count (the *discount*), and use what you saved to make room for the answer from the shorter context. The "different words" idea is in how the tables are built:

```python
for ctx, followers in counts.next[n + 1].items():
    for w in followers:
        self.tables[n][ctx[1:]][w] += 1   # count each different context once
```

## Results

Trained on 2.1 million words from Wikipedia articles (WikiText-2), and tested on 245,000 words from other articles. **Perplexity** measures how unsure the model is. A perplexity of 200 is like choosing between 200 equally likely words.

![Perplexity](results/perplexity.png)

| Method | 1 word | 2 words | 3 words | 4 words |
|---|---|---|---|---|
| Add one | 862 | 1,644 | 10,317 | 19,528 |
| Add a little (0.001) | 859 | 430 | 2,216 | 8,822 |
| Interpolated | 860 | 271 | 241 | 238 |
| **Kneser-Ney** | | 237 | 204 | **200** |

- **"Add one" gets worse the more context you give it.** With four words, it is worse than ignoring context completely.
- **Kneser-Ney is best at every length.**
- **Going from three words to four hardly helps** (204 to 200). Longer sequences are too rare to learn from in a text this size.

## Where it goes wrong

**It forgets what it was talking about.** With four words, it wrote:

> The Cambridge crew weighed an average of 173 rushing yards per game , while Virginia Tech averaged 358 yards .

Every few words make sense. But it starts with a rowing crew and ends in American football, because it only ever sees the last three words.

**It copies.** This looked like a good sentence, until I searched the training text and found it there word for word:

> The complement is about 95 , including officers and sailors .

**It hides rare words.** Any word seen fewer than three times becomes `<unk>`, which covers 6% of the test text.

**A bug that a test caught.** My first interpolation code gave zero to any context it had not seen, so the probabilities did not add up to one. The scores still looked believable. The test that adds up all the probabilities found it.

Models that learn from much longer context do far better. I build one in [building-a-transformer-by-hand](https://github.com/bhargav0823aus-rgb/building-a-transformer-by-hand).

## Code map

![Every file and function](docs/code-map.png)

**[Read the full guide](docs/CODE_MAP.md)** to see why each of these 26 functions, classes and methods is there, and what uses it. Every name in the guide links to its code.

## Run it

```bash
pip install -e .[dev]
python -m pytest                # needs no data
python download.py              # 8 MB
python -m nextword.evaluate     # a few minutes
python -m nextword.plots
```

## Limits

- These perplexity scores cannot be compared directly with published ones for WikiText-2. The vocabulary, the rare-word rule and the sentence splitting are my own.
- All the counts sit in memory, which would not work for very large texts.

## Credits

- Kneser and Ney, *Improved Backing-off for M-gram Language Modeling* (1995)
- Chen and Goodman, *An Empirical Study of Smoothing Techniques for Language Modeling* (1998), for the version with three discounts used here
- WikiText-2, Merity et al. (2016), CC BY-SA 3.0

<!-- series -->
## The whole series

<details>
<summary>All 20 projects</summary>

**Text basics**

1. [Cleaning Messy Text](https://github.com/bhargav0823aus-rgb/cleaning-messy-text): tokeniser, sentence splitter, stemmer
2. [Three Ways to Split Words](https://github.com/bhargav0823aus-rgb/three-ways-to-split-words): BPE, WordPiece, Unigram
3. [Build a Search Engine](https://github.com/bhargav0823aus-rgb/build-a-search-engine): inverted index, TF-IDF, BM25
4. [Fix My Spelling](https://github.com/bhargav0823aus-rgb/fix-my-spelling): edit distance, noisy channel
5. **Predict the Next Word**: n-grams, Kneser-Ney (you are here)

**Classic machine learning**

6. [Is This Spam?](https://github.com/bhargav0823aus-rgb/is-this-spam): Naive Bayes
7. [Good Review, Bad Review](https://github.com/bhargav0823aus-rgb/good-review-bad-review): logistic regression
8. [Name That Word Type](https://github.com/bhargav0823aus-rgb/name-that-word-type): hidden Markov model, Viterbi
9. [Find the Names](https://github.com/bhargav0823aus-rgb/find-the-names): conditional random field
10. [How Sentences Fit Together](https://github.com/bhargav0823aus-rgb/how-sentences-fit-together): dependency parser
11. [What Is This About?](https://github.com/bhargav0823aus-rgb/what-is-this-about): LDA topic model
12. [The Short Version](https://github.com/bhargav0823aus-rgb/the-short-version): TextRank, ROUGE

**Neural networks**

13. [Tiny Autograd](https://github.com/bhargav0823aus-rgb/tiny-autograd): automatic differentiation
14. [Networks With Memory](https://github.com/bhargav0823aus-rgb/networks-with-memory): RNN, GRU, LSTM
15. [Reading With Filters](https://github.com/bhargav0823aus-rgb/reading-with-filters): convolutional network
16. [Translate With Attention](https://github.com/bhargav0823aus-rgb/translate-with-attention): seq2seq with attention, BLEU

**Modern language models**

17. [BERT in Miniature](https://github.com/bhargav0823aus-rgb/bert-in-miniature): masked language model
18. [Fine-Tune With Less](https://github.com/bhargav0823aus-rgb/fine-tune-with-less): LoRA
19. [Choosing the Next Word](https://github.com/bhargav0823aus-rgb/choosing-the-next-word): beam search, top-p, speculative decoding
20. [Teach by Preference](https://github.com/bhargav0823aus-rgb/teach-by-preference): DPO

</details>
<!-- /series -->
