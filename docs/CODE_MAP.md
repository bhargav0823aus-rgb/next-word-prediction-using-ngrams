# Code map: Next-Word Prediction Using N-Grams

Every file, class, method and function in this project: what it does, and why it is there.

![Code map](code-map.png)


## Files

| File | What it is for | Uses |
|---|---|---|
| [models.py](../src/nextword/models.py) | Three ways to predict the next word by counting. | nothing else here |
| [evaluate.py](../src/nextword/evaluate.py) | Measures how surprised each model is by new text. | [models.py](#modelspy) |
| [plots.py](../src/nextword/plots.py) | Draws the pictures. | nothing else here |
| [download.py](../download.py) | Fetches the public data this project uses. | nothing else here |

## models.py

Three ways to predict the next word by counting.

Everything starts with `Counts`. For every context of 0, 1, 2 and 3 words, it stores how often each word followed. The three models never read the text again. They only answer one question in different ways: `prob(words, w)`, the chance of the word `w` after these words.

Because all of them have `prob`, the class `Model` can write text with any of them, and the evaluation can treat them alike.

In `KneserNey`, the tables below the top level do not hold ordinary counts. They hold the number of *different* words that came before. That is the whole trick of the method.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`make_vocab()`](../src/nextword/models.py#L12) | Keeps the words seen at least three times<br>*Takes* `sentences`, `at_least=3` | Rarer words are too few to learn from | `main` in evaluate.py |
| [`prepare()`](../src/nextword/models.py#L17) | Replaces rare words with a marker and adds an end mark<br>*Takes* `sentences`, `vocab` | The model also has to learn when a sentence ends | `main` in evaluate.py |
| [`class Counts`](../src/nextword/models.py#L21) | Counts which words follow each context, for contexts of every length | All three models are built from these counts | `main` in evaluate.py |
| [`.__init__()`](../src/nextword/models.py#L24) | Goes through every sentence once and fills in the tables<br>*Takes* `sentences`, `order` | The only pass over the training text | runs when you create one |
| [`class Model`](../src/nextword/models.py#L34) | What all three models have in common | Writing text works the same way for each of them | `AddOne`, `Interpolated`, `KneserNey` |
| [`.context()`](../src/nextword/models.py#L35) | Takes the last few words, or start marks if there are too few<br>*Takes* `words` | The model never looks back further than this | `.likely_next()`, `AddOne.prob()`, `Interpolated.parts()`, `KneserNey.levels()` |
| [`.write()`](../src/nextword/models.py#L39) | Writes a sentence by picking words at random, weighted by their chance<br>*Takes* `rng`, `start=()`, `most=30` | Lets you see what the model has learned | `main` in evaluate.py |
| [`.likely_next()`](../src/nextword/models.py#L50) | Lists the most likely next words<br>*Takes* `words`, `top=None` | Shows the model's guesses, like a phone keyboard | `.write()`, `main` in evaluate.py |
| [`class AddOne`](../src/nextword/models.py#L60) | Pretends every word was seen a little more often than it was | The simplest fix for unseen sequences, and a poor one | `main` in evaluate.py |
| [`.__init__()`](../src/nextword/models.py#L63) | Stores the counts and the amount to add<br>*Takes* `counts`, `vocab_size`, `order`, `extra=1.0` | The amount can be 1 or much smaller | runs when you create one |
| [`.prob()`](../src/nextword/models.py#L66) | Works out the chance of a word after a context<br>*Takes* `words`, `w` | Called for every word when scoring | `Model.likely_next()`, `main` in evaluate.py, `perplexity` in evaluate.py |
| [`class Interpolated`](../src/nextword/models.py#L73) | Mixes the guesses from long, short and no context | A better fix: fall back gently | `main` in evaluate.py |
| [`.__init__()`](../src/nextword/models.py#L76) | Starts with equal weights for every context length<br>*Takes* `counts`, `vocab_size`, `order` | The weights are learned later | runs when you create one |
| [`.parts()`](../src/nextword/models.py#L80) | Gives the separate guess from each context length<br>*Takes* `words`, `w` | Both prob and tune need them | `.prob()`, `.tune()` |
| [`.prob()`](../src/nextword/models.py#L89) | Adds the guesses together, using the weights<br>*Takes* `words`, `w` | Called for every word when scoring | `Model.likely_next()`, `main` in evaluate.py, `perplexity` in evaluate.py |
| [`.tune()`](../src/nextword/models.py#L92) | Learns the weights from held-out text<br>*Takes* `sentences`, `rounds=15` | Gives more weight to the guesses that turn out right | `main` in evaluate.py |
| [`class KneserNey`](../src/nextword/models.py#L106) | Asks after how many different words a word appears, not how often | The best of the three | `main` in evaluate.py |
| [`.__init__()`](../src/nextword/models.py#L114) | Builds the "how many different" tables and works out the discounts<br>*Takes* `counts`, `vocab_size`, `order` | All the preparation, done once | runs when you create one |
| [`.levels()`](../src/nextword/models.py#L137) | Gives the chance after each step from no context to the longest<br>*Takes* `words`, `w` | Shows how the answer is built up | `.prob()`, `main` in evaluate.py |
| [`.prob()`](../src/nextword/models.py#L151) | Returns the last number from levels, which uses the longest context<br>*Takes* `words`, `w` | Called for every word when a text is scored | `Model.likely_next()`, `main` in evaluate.py, `perplexity` in evaluate.py |
| [`seeded()`](../src/nextword/models.py#L155) | Makes a random number source with a fixed start<br>*Takes* `seed` | The example sentences come out the same every time | `main` in evaluate.py |

## evaluate.py

Measures how surprised each model is by new text.

Three separate parts of WikiText-2 are used: one to count, one to choose the settings, and one for the final scores. The longest part of the work is asking every model for the chance of each of the 245,000 test words.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`load()`](../src/nextword/evaluate.py#L18) | Reads WikiText-2 and cuts it into sentences<br>*Takes* `split` | The same text is used for every model | `main` |
| [`perplexity()`](../src/nextword/evaluate.py#L24) | Turns the average surprise into one number<br>*Takes* `model`, `sentences` | Lower is better, and it can be compared between models | `main` |
| [`words_before()`](../src/nextword/evaluate.py#L29) | Counts which words come right before a given word<br>*Takes* `sentences`, `word`, `top=12` | Shows that two equally common words can be used very differently | `main` |
| [`main()`](../src/nextword/evaluate.py#L35) | Trains and scores every model at four context lengths | Produces the numbers in the README | you, from the command line |

## plots.py

Draws the pictures.

All pictures are drawn from `results/metrics.json`, so they can be changed without counting everything again.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`before()`](../src/nextword/plots.py#L14) | Draws these words as pieces of a bar<br>*Takes* `use`, `path` | Makes the idea behind Kneser-Ney visible | `main` |
| [`main()`](../src/nextword/plots.py#L37) | Draws perplexity by context length, how one chance is built up, and how many sequences were seen before | Produces the pictures in the README | you, from the command line |

## download.py

Fetches the public data this project uses.

Each entry in `FILES` holds an address and a size limit in megabytes. A file that is already there is skipped. If a download turns out larger than its limit, the program stops, because then something other than the expected file is arriving.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`main()`](../download.py#L14) | Downloads each file once, and stops if a file is larger than expected | The data belongs to others, so it is fetched from them and not stored here | you, from the command line |

## Tests

Each test checks one promise that the code makes.

**[test_nextword.py](../tests/test_nextword.py)**

- Probabilities add up to one
- Add one by hand
- Kneser ney knows francisco only follows san
- Nothing is ever impossible
- Unknown words
- Learning helps
- Writing is repeatable and stops
