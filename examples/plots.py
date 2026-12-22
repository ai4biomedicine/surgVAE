"""Plots shared by the two surgVAE example notebooks."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter

from schema import STRUCTURED

INK = "#163249"
TEAL = "#087C79"
ORANGE = "#C35525"
MUTED = "#52697B"
NAMES = {
    "cardiac": "Cardiac events",
    "AF": "Atrial fibrillation",
    "arrest": "Cardiac arrest",
    "DVT_PE": "DVT / PE",
    "post_aki_status": "Acute kidney injury",
    "total_blood": "Blood transfusion",
}
FIELDS = {
    "age": "Age",
    "SBP": "Systolic BP",
    "DBP": "Diastolic BP",
    "SpO2": "Oxygen saturation",
    "WEIGHT_IN_KG": "Weight (kg)",
    "HEIGHT_IN_INCHES": "Height (in)",
    "Temp": "Temperature",
    "DM_Type1": "Type 1 diabetes",
    "DVT_PE": "DVT / PE history",
    "MentalHistory_depression": "Depression history",
    "ReplacedValve": "Valve replacement",
    "CHF": "Heart failure",
}


def heatmap(scores):
    fig, ax = plt.subplots(figsize=(10, 6), layout="constrained")
    palette = LinearSegmentedColormap.from_list(
        "scores", ["#F1F6F8", "#BDDFDF", "#71BAB5", "#076966", "#11354D"]
    )
    image = ax.imshow(scores, vmin=0, vmax=1, cmap=palette, aspect="auto")
    ax.set_xticks(
        range(6), [NAMES[k].replace(" ", "\n", 1) if k != "DVT_PE" else "DVT / PE" for k in scores]
    )
    ax.set_yticks(range(len(scores)), [f"Sample {i + 1:02}" for i in range(len(scores))])
    ax.xaxis.tick_top()
    ax.tick_params(length=0, pad=8, colors=INK)
    ax.spines[:].set_visible(False)
    ax.set_xticks(np.arange(0.5, 6), minor=True)
    ax.set_yticks(np.arange(0.5, len(scores)), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", length=0)
    for (row, col), value in np.ndenumerate(scores.to_numpy()):
        ax.text(
            col,
            row,
            f"{value:.3f}",
            ha="center",
            va="center",
            color="white" if value >= 0.60 else INK,
        )
    scale = fig.colorbar(image, ax=ax, pad=0.025, aspect=30, shrink=0.92)
    scale.outline.set_visible(False)
    scale.ax.tick_params(length=0, colors=MUTED)
    scale.set_label("Positive-class score", color=MUTED, labelpad=10)
    return fig


def _style(ax, title, xlabel):
    ax.set_title(title, loc="left", pad=15, fontsize=14, weight="bold", color=INK)
    ax.set_xlabel(xlabel, color=MUTED, labelpad=8)
    ax.grid(axis="x", color="#E4EBEF")
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.tick_params(axis="y", colors=INK, length=0, pad=8)
    ax.tick_params(axis="x", colors=MUTED, length=0, pad=6)
    ax.invert_yaxis()


def sample_scores(scores, sample, ax=None):
    """Highlight one row against all other synthetic rows on the same scale."""
    if ax is None:
        _, ax = plt.subplots(figsize=(8.5, 3.8), layout="constrained")
    selected = scores.iloc[sample - 1]
    y = np.arange(len(selected))
    for row in scores.to_numpy():
        ax.scatter(row, y, s=36, color="#BED1DB", alpha=0.8)
    ax.scatter(selected, y, s=105, color=TEAL, edgecolor="white", linewidth=1.2)
    for i, score in enumerate(selected):
        ax.text(1.04, i, f"{score:.3f}", ha="left", va="center", color=TEAL, weight="bold")
    ax.set_yticks(y, [NAMES[k] for k in selected.index])
    ax.set(xlim=(-0.025, 1.16), ylim=(-0.5, 5.5), xticks=np.linspace(0, 1, 6))
    _style(ax, f"Sample {sample:02} across six outcomes", "Positive-class score")
    return ax.figure


def contributions(attrs, sample, outcome, ax=None):
    """Top signed contributions among the structured inputs for one row."""
    if ax is None:
        _, ax = plt.subplots(figsize=(8.5, 4.6), layout="constrained")
    row = attrs.iloc[sample - 1][list(STRUCTURED)]
    top = row.loc[row.abs().nlargest(10).index]
    y = np.arange(len(top))
    colors = [TEAL if v >= 0 else ORANGE for v in top]
    ax.barh(y, top, height=0.58, color=colors)
    ax.axvline(0, color=MUTED, linewidth=0.9)
    for i, v in enumerate(top):
        ax.annotate(
            f"{v:+.3f}",
            (v, i),
            (5 if v >= 0 else -5, 0),
            textcoords="offset points",
            ha="left" if v >= 0 else "right",
            va="center",
            color=colors[i],
            fontsize=9,
        )
    limit = top.abs().max() * 1.38
    ax.set_xlim(-limit, limit)
    ax.set_yticks(y, [FIELDS.get(k, k.replace("_", " ")) for k in top.index])
    _style(ax, f"{NAMES[outcome]} · sample {sample:02}", "Signed contribution to the score")
    return ax.figure


def importance(attrs, outcome):
    """Aggregate absolute attributions before normalizing over structured inputs."""
    means = attrs[list(STRUCTURED)].abs().mean()
    top = (means / means.sum()).nlargest(10)
    fig, ax = plt.subplots(figsize=(8.5, 4.4), layout="constrained")
    y = np.arange(len(top))
    bars = ax.barh(y, top, height=0.58, color=TEAL)
    ax.bar_label(bars, labels=[f"{v:.1%}" for v in top], padding=5, color=INK, fontsize=9)
    ax.set_yticks(y, [FIELDS.get(k, k.replace("_", " ")) for k in top.index])
    ax.set_xlim(0, 1.16 * top.max())
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    _style(
        ax,
        f"{NAMES[outcome]} · {len(attrs)} synthetic samples",
        "Share of mean absolute attribution across 163 structured features",
    )
    return fig
