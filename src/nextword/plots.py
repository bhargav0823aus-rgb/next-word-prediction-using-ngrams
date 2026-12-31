"""Draw the results, and show how one probability is built up from short to long context."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, ORANGE, GREEN, GREY = "#2563a8", "#c2571a", "#2e7d4f", "#8a8a8a"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10, "figure.dpi": 150})


def main():
    m = json.loads(Path("results/metrics.json").read_text(encoding="utf-8"))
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
