"""Step 6: graph the saved results."""

import json
from pathlib import Path

import matplotlib.pyplot as plt

D_MODEL = 768    # GPT-2 small's dimensions
D_SAE = 24576    # features in each SAE
OUTPUT = Path("figures/superposition_by_layer.png")

BLUE = "#257de0"
DARK = "#191919"
GRAY = "#666666"


def draw_line(ax, layers, values, title):
    """Draw one measurement across the layers."""
    ax.plot(layers, values, color=BLUE, linewidth=2, marker="o", markersize=8,
            markeredgecolor="white", markeredgewidth=1.5)
    ax.set_title(title, loc="left", fontsize=11, color=DARK)
    ax.set_xticks(layers)
    ax.set_xlabel("Layer (measured just before this block)", color=GRAY)
    ax.tick_params(colors=GRAY, length=0)
    ax.grid(axis="y", color="#e7e7e7", linewidth=1)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#c2c2c2")


if __name__ == "__main__":
    results = json.loads(Path("results/results.json").read_text())
    layers = [int(layer) for layer in results]
    final = [history[-1] for history in results.values()]  # last checkpoint = all tokens

    scores = [r["effective_features"] / D_MODEL for r in final]
    l0 = [r["l0"] for r in final]
    explained = [r["explained_variance"] for r in final]

    # One wide graph on top, two smaller ones below
    fig, axes = plt.subplot_mosaic(
        [["score", "score"], ["l0", "explained"]],
        figsize=(10, 8), height_ratios=[1.6, 1], layout="constrained",
    )
    fig.get_layout_engine().set(h_pad=0.12, w_pad=0.12)
    fig.suptitle("Estimated superposition by layer in GPT-2 small",
                 x=0.015, ha="left", fontsize=15, fontweight="bold", color=DARK)

    ax = axes["score"]
    draw_line(ax, layers, scores, "Effective SAE features per dimension")
    ax.set_ylim(0, 35)

    # The score can't go above this, however much superposition there is
    limit = D_SAE / D_MODEL
    ax.axhline(limit, color=GRAY, linewidth=1.5, linestyle=(0, (4, 3)))
    ax.text(0, limit + 0.5, f"Highest score this SAE size allows: {limit:.0f}", color=GRAY)

    # Label only the lowest and highest points
    for i in (scores.index(min(scores)), scores.index(max(scores))):
        ax.annotate(f"{scores[i]:.1f}", (layers[i], scores[i]), xytext=(0, 10),
                    textcoords="offset points", ha="center", color=DARK)

    draw_line(axes["l0"], layers, l0, "L0: active features per token")
    axes["l0"].set_ylim(0, 80)

    draw_line(axes["explained"], layers, explained,
              "Explained variance (1 = perfect reconstruction)")
    axes["explained"].set_ylim(0, 1.05)

    OUTPUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUTPUT, dpi=160, facecolor="white")
    print("Saved to:", OUTPUT)
