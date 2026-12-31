# Next-Word Prediction Using N-Grams

Type *in the United* on a phone and it suggests *States*. The oldest way to do that is to count: read a lot of text and remember what usually comes next. A model that looks at the last few words like this is called an **n-gram model**.

Counting is easy. The hard part is deciding what to do about word sequences you have **never seen**. In the test text used here, only 1 in 5 four-word sequences ever appeared in training. A model that calls the other four impossible is useless.

![How Kneser-Ney blends long and short context](images/how-it-works.png)

![How many sequences of the test text were seen in training](results/seen.png)

## Where this is used

Guessing the next word sounds like a party game, but a lot of language technology is built on it:

- **Phone keyboards** suggest the next word.
- **Speech recognition** used n-gram models for decades. "Recognise speech" and "wreck a nice beach" sound almost the same, and the model knows which one people say.
- **Large language models** do exactly the same job. They also predict what comes next, one piece at a time. What has changed is how they do it.
- **Cleaning web text** is a modern use of the old method. A page that surprises a simple model very much is often not proper text at all, so it can be left out.

**A little history.** In 1913 the mathematician Andrey Markov counted by hand how vowels and consonants follow each other in a Russian poem. In 1948 C. E. Shannon did something similar for English, and used the counts to write rows of words that almost look like real sentences. Kneser and Ney published their method in 1995, and it stayed the best way to count until neural networks took over.

### The words used on this page

| Term | Meaning |
|---|---|
| n-gram | a sequence of *n* words. *in the United* is a 3-gram |
| Context | the words before the one that is being guessed |
| Smoothing | giving some chance to things that were never seen |
| Held-out text | text that was kept aside, so that the model has not learned from it |
| Perplexity | how unsure the model is, as a number of equally likely choices |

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

Here are the words that came before them. Both bars stand for 783 sightings, and each piece is a different word:

![The words before States and received](images/before.png)

If you have no idea what comes next, which is the better guess? *States* almost always follows *United*. Anywhere else it is a poor bet. *Received* turns up after all sorts of words.

So when Kneser-Ney has to fall back on a shorter context, it does not ask "how common is this word?". It asks **"after how many different words does it appear?"**. That makes *received* 50 times more likely than *States*, until the word *United* appears:

![Building up a probability](results/levels.png)

### Kneser-Ney by hand

Suppose this is all the text in the world:

> the cat sat
> the cat ran
> the dog sat

What comes after *cat*? In the text it was *sat* once and *ran* once.

1. **Take something off every count.** Here the formula says 0.56. Each count of 1 becomes 0.44, and divided by the 2 sightings of *cat* that is 0.22 each.
2. **Collect what was taken.** 2 × 0.56 / 2 = 0.56 is now free to give away.
3. **Share it out by asking the shorter context.** *Sat* has followed two different words (*cat* and *dog*), and *ran* only one. So *sat* gets the larger share, 0.174 against 0.143.

| Next word | From the counts | From the shorter context | Together |
|---|---|---|---|
| sat | 0.22 | 0.56 × 0.174 | **0.32** |
| ran | 0.22 | 0.56 × 0.143 | 0.30 |
| dog | 0 | 0.56 × 0.143 | 0.08 |

*Cat dog* never appeared, but it still gets a chance. And all the chances add up to exactly 1.

**How much is taken off?** On the real text, a four-word sequence that was seen once loses 0.91 of its count. That sounds brutal, but it is fair: most sequences that were seen once were an accident and will not come back. Sequences that were seen three times or more lose 1.44, which matters much less to them. The formulas only need to know how many sequences appeared exactly once, twice, three and four times.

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

**How are the mixing weights for interpolation found?** The function `tune` reads text that was held out. For every word in it, each of the guesses gets credit for how well it did. The credit becomes the new weight, and the whole thing is repeated 15 times. The guess from **one** word of context ends up with the largest weight, a little under half. Longer contexts are better when they are known, but often they are not.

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

### What perplexity means

Suppose a model reads four words and gave them these chances before it saw them: 0.1, 0.5, 0.2 and 0.01. Multiplied together, that is 0.0001. The perplexity is the fourth root of 1 / 0.0001, which is **10**. On average, the model was as unsure as if it had to pick one of 10 equally likely words each time.

- Lower is better. A model that is always certain and always right would have a perplexity of 1.
- One terrible guess costs a lot. A chance of zero would make the perplexity infinite, and that is why smoothing is needed at all.
- Two models can only be compared if they use the same word list and the same text.

## Where it goes wrong

**It forgets what it was talking about.** With four words, it wrote:

> The Cambridge crew weighed an average of 173 rushing yards per game , while Virginia Tech averaged 358 yards .

Every few words make sense. But it starts with a rowing crew and ends in American football, because it only ever sees the last three words.

**It copies.** This looked like a good sentence, until I searched the training text and found it there word for word:

> The complement is about 95 , including officers and sailors .

**It hides rare words.** Any word seen fewer than three times becomes `<unk>`, which covers 6% of the test text.

**A bug that a test caught.** My first interpolation code gave zero to any context it had not seen, so the probabilities did not add up to one. The scores still looked believable. The test that adds up all the probabilities found it.

Models that learn from much longer context do far better. I build one in [transformer-from-scratch](https://github.com/bhargav0823aus-rgb/transformer-from-scratch).

## Code map

![Every file and function](docs/code-map.png)

**[Read the full guide](docs/CODE_MAP.md)** to see why each of these 28 functions, classes and methods is there, and what uses it. Every name in the guide links to its code.

## Run it

```bash
pip install -e .[dev]
python -m pytest                # needs no data
python download.py              # 8 MB
python -m nextword.evaluate     # a few minutes
python -m nextword.plots
```

## Questions you might ask

**Is this how ChatGPT works?** The task is the same: predict what comes next. The method is not. An n-gram model only knows sequences that it has counted, and to it, *cat* and *dog* are two unrelated entries. A neural network learns that they are similar, and it can look back over thousands of words in place of three.

**Why not simply look at ten words?** Because they are nearly always new. My training text has 2.1 million four-word sequences, and 1.7 million of them are different. Longer ones repeat even less, so there would be nothing to count.

**Why do the chances have to add up to 1?** Otherwise a model could cheat by promising every word a high chance. One of the tests adds up all the words for several contexts, and it found a real bug (see above).

## Limits

- These perplexity scores cannot be compared directly with published ones for WikiText-2. The vocabulary, the rare-word rule and the sentence splitting are my own.
- All the counts sit in memory, which would not work for very large texts.

## Credits

- Kneser and Ney, *Improved Backing-off for M-gram Language Modeling* (1995)
- Chen and Goodman, *An Empirical Study of Smoothing Techniques for Language Modeling* (1998), for the version with three discounts used here
- WikiText-2, Merity et al. (2016), CC BY-SA 3.0
