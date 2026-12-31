"""Draw the results, and show how one probability is built up from short to long context."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, ORANGE, GREEN, GREY = "#2563a8", "#c2571a", "#2e7d4f", "#8a8a8a"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10, "figure.dpi": 150})


def before(use, path):
    """Two bars of the same length, cut into one piece for each word that came before."""
    fig, ax = plt.subplots(figsize=(10.4, 3.3))
    for y, (word, u) in zip((1, 0), use.items()):
        left = 0
        for n, (w, count) in enumerate(u["words_before"]):
            ax.barh(y, count, left=left, height=0.46, color=BLUE if n % 2 == 0 else "#5b8fc7", edgecolor="white", lw=0.8)
            if count >= 23:
                ax.text(left + count / 2, y, w if len(w) < 5 or count > 300 else w[:7], ha="center", va="center", color="white", fontsize=14 if count > 300 else 9, rotation=0 if count > 300 else 90)
            left += count
        rest = u["times_seen"] - left
        others = u["different_words_before"] - len(u["words_before"])
        if others > 0:
            ax.barh(y, rest, left=left, height=0.46, color="#dbe4ee", hatch="||||", edgecolor="white", lw=0)
            ax.text(left + rest / 2, y, f"{others} other words", ha="center", va="center", fontsize=12, bbox={"facecolor": "#dbe4ee", "edgecolor": "none", "pad": 3})
        ax.text(0, y + 0.36, f"before “{word}”: {u['different_words_before']} different words", fontsize=12)
    ax.set(xlim=(0, 783), ylim=(-0.35, 1.62), xlabel="Times seen in the training text")
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    fig.tight_layout()
    fig.savefig(path)


def main():
    m = json.loads(Path("results/metrics.json").read_text(encoding="utf-8"))
    before(m["same_count_different_use"], "images/before.png")
    fig, ax = plt.subplots(figsize=(7.5, 4))
    orders = [int(o) for o in m["perplexity"]]
    for name, colour, up in (("add one", GREY, -3), ("add a little", ORANGE, -3), ("interpolated", GREEN, 3), ("Kneser-Ney", BLUE, -9)):
        points = [(o, m["perplexity"][str(o)][name]) for o in orders if name in m["perplexity"][str(o)]]
        ax.plot(*zip(*points), marker="o", color=colour, lw=2)
        ax.annotate(f"{name}: {points[-1][1]:,.0f}", points[-1], xytext=(8, up), textcoords="offset points", color=colour)
    ax.set_yscale("log")
    ax.set_xticks(orders, ["1 word\n(no context)", "2 words", "3 words", "4 words"])
    ax.set(ylabel="Perplexity (lower is better, log scale)", title="More context only helps if you handle unseen sequences well", xlim=(0.8, 5.1), ylim=(120, 30_000))
    fig.tight_layout()
    fig.savefig("results/perplexity.png")

    levels = m["in the United ..."]["kneser_ney_by_level"]
    names = ["no\ninformation", "no\ncontext", "after\nUnited", "after\nthe United", "after\nin the United"]
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    for word, colour in (("States", BLUE), ("Kingdom", ORANGE), ("received", GREY)):
        ax.plot(names, levels[word], marker="o", lw=2, color=colour)
        ax.annotate(f"{word}: {levels[word][-1]:.1%}" if levels[word][-1] > 0.001 else f"{word}: almost 0", (4, levels[word][-1]), xytext=(8, -3),
                    textcoords="offset points", color=colour)
    ax.set_yscale("log")
    ax.set(ylabel="Probability (log scale)", title="How each level of context changes the guess for “in the United ...”", xlim=(-0.2, 5.2))
    fig.tight_layout()
    fig.savefig("results/levels.png")

    seen = list(m["test_sequences_seen_in_training"].values())
    fig, ax = plt.subplots(figsize=(7.5, 2.9))
    ax.barh(range(4), [100] * 4, color="#eeeeee", height=0.62)
    bars = ax.barh(range(4), [100 * v for v in seen], color=BLUE, height=0.62)
    ax.bar_label(bars, [f"{v:.0%} seen before" for v in seen], label_type="center", color="white")
    ax.set_yticks(range(4), ["1 word", "2 words in a row", "3 words in a row", "4 words in a row"])
    ax.invert_yaxis()
    ax.set(xlabel="Share of the test text (%)", title="The longer the sequence, the more often it is completely new", xlim=(0, 100))
    fig.tight_layout()
    fig.savefig("results/seen.png")


if __name__ == "__main__":
    main()
