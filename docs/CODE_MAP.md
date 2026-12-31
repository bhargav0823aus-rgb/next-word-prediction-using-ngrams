# Code map: Predict the Next Word

Every file, class, method and function in this project: what it does, and why it is there.

![Code map](code-map.png)


## Files

| File | What it is for | Uses |
|---|---|---|
| [models.py](../src/nextword/models.py) | Three ways to predict the next word by counting. | nothing else here |
| [evaluate.py](../src/nextword/evaluate.py) | Measures how surprised each model is by new text. | [models.py](#modelspy) |
| [plots.py](../src/nextword/plots.py) | Draws the two charts. | nothing else here |
| [download.py](../download.py) | Fetches the public data this project uses. | nothing else here |

## models.py

Three ways to predict the next word by counting.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`make_vocab()`](../src/nextword/models.py#L12) | Keeps the words seen at least three times | Rarer words are too few to learn from | `main` in evaluate.py |
| [`prepare()`](../src/nextword/models.py#L17) | Replaces rare words with a marker and adds an end mark | The model also has to learn when a sentence ends | `main` in evaluate.py |
| [`class Counts`](../src/nextword/models.py#L21) | Counts which words follow each context, for contexts of every length | All three models are built from these counts | `main` in evaluate.py |
| [`.__init__()`](../src/nextword/models.py#L24) | Goes through every sentence once and fills in the tables | The only pass over the training text | runs when you create one |
| [`class Model`](../src/nextword/models.py#L34) | What all three models have in common | Writing text works the same way for each of them | `AddOne`, `Interpolated`, `KneserNey` |
| [`.context()`](../src/nextword/models.py#L35) | Takes the last few words, or start marks if there are too few | The model never looks back further than this | `.likely_next()`, `AddOne.prob()`, `Interpolated.parts()`, `KneserNey.levels()` |
| [`.write()`](../src/nextword/models.py#L39) | Writes a sentence by picking words at random, weighted by their chance | Lets you see what the model has learned | `main` in evaluate.py |
| [`.likely_next()`](../src/nextword/models.py#L50) | Lists the most likely next words | Shows the model's guesses, like a phone keyboard | `.write()`, `main` in evaluate.py |
| [`class AddOne`](../src/nextword/models.py#L60) | Pretends every word was seen a little more often than it was | The simplest fix for unseen sequences, and a poor one | `main` in evaluate.py |
| [`.__init__()`](../src/nextword/models.py#L63) | Stores the counts and the amount to add | The amount can be 1 or much smaller | runs when you create one |
| [`.prob()`](../src/nextword/models.py#L66) | Works out the chance of a word after a context | Called for every word when scoring | `Model.likely_next()`, `main` in evaluate.py, `perplexity` in evaluate.py |
| [`class Interpolated`](../src/nextword/models.py#L73) | Mixes the guesses from long, short and no context | A better fix: fall back gently | `main` in evaluate.py |
| [`.__init__()`](../src/nextword/models.py#L76) | Starts with equal weights for every context length | The weights are learned later | runs when you create one |
| [`.parts()`](../src/nextword/models.py#L80) | Gives the separate guess from each context length | Both prob and tune need them | `.prob()`, `.tune()` |
| [`.prob()`](../src/nextword/models.py#L89) | Adds the guesses together, using the weights | Called for every word when scoring | `Model.likely_next()`, `main` in evaluate.py, `perplexity` in evaluate.py |
| [`.tune()`](../src/nextword/models.py#L92) | Learns the weights from held-out text | Gives more weight to the guesses that turn out right | `main` in evaluate.py |
| [`class KneserNey`](../src/nextword/models.py#L106) | Asks after how many different words a word appears, not how often | The best of the three | `main` in evaluate.py |
| [`.__init__()`](../src/nextword/models.py#L114) | Builds the "how many different" tables and works out the discounts | All the preparation, done once | runs when you create one |
| [`.levels()`](../src/nextword/models.py#L137) | Gives the chance after each step from no context to the longest | Shows how the answer is built up | `.prob()`, `main` in evaluate.py |
| [`.prob()`](../src/nextword/models.py#L151) | Returns the last number from levels, which uses the longest context | Called for every word when a text is scored | `Model.likely_next()`, `main` in evaluate.py, `perplexity` in evaluate.py |
| [`seeded()`](../src/nextword/models.py#L155) | Makes a random number source with a fixed start | The example sentences come out the same every time | `main` in evaluate.py |

## evaluate.py

Measures how surprised each model is by new text.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`load()`](../src/nextword/evaluate.py#L17) | Reads WikiText-2 and cuts it into sentences | The same text is used for every model | `main` |
| [`perplexity()`](../src/nextword/evaluate.py#L23) | Turns the average surprise into one number | Lower is better, and it can be compared between models | `main` |
| [`main()`](../src/nextword/evaluate.py#L28) | Trains and scores every model at four context lengths | Produces the numbers in the README | you, from the command line |

## plots.py

Draws the two charts.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`main()`](../src/nextword/plots.py#L14) | Draws perplexity by context length, and how one chance is built up | Produces the pictures in the README | you, from the command line |

## download.py

Fetches the public data this project uses.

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
