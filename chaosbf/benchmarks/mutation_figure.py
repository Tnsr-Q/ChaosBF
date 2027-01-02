"""Show each fresh outcome, its panel means under both scorers and its RNG activity."""

from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


def draw(records, filename):
    groups = defaultdict(list)
    for record in records:
        groups[record["search"]["stratum"]].append(record)
    bg, ink, muted = "#0e171b", "#f5f1e7", "#b6c6ca"
    pos, neg, tie, highlight = "#6ce1bb", "#ff9878", "#677d85", "#f4d47c"
    fig = plt.figure(figsize=(14, 8.7), dpi=160, facecolor=bg)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 1400), ylim=(870, 0))
    ax.axis("off")

    def label(x, y, text, size=11, color=ink, bold=False, font="DejaVu Sans", anchor="left"):
        ax.text(x, y, text, color=color, fontsize=size, fontfamily=font,
                va="center", ha=anchor, fontweight="bold" if bold else "normal")

    def rect(x, y, w, h, color):
        ax.add_patch(Rectangle((x, y), w, h, fc=color, ec="none"))

    def shade(value):
        return pos if value > 0 else neg if value < 0 else tie

    def advanced(record):
        return any(t["observed"][side]["rng_advanced"]
                   for t in record["trials"][1:] for side in ("child", "parent"))

    def positive(rows, score):
        return sum(r["search"]["scores"][score]["winner"]["mean"] > 0 for r in rows)

    mono = "DejaVu Sans Mono"
    label(56, 44, "CHAOSBF    /    EXPERIMENT 53", 12, pos, True, mono)
    label(1344, 44, "FRESH SEEDS    /    PAIRED REPLAY", 11, muted, font=mono, anchor="right")
    rect(56, 72, 1288, 1, "#44545a")
    label(55, 129, "Which winning edits held up?", 35, font="DejaVu Serif")
    label(57, 185, "Each column tracks one v1 winner. Read down for 32 fresh trials, then compare the mean signs under both scores.", 12, muted)
    for x, name, color in ((208, "Child wins", pos), (386, "Parent wins", neg), (578, "Tie", tie),
                           (702, "RNG state changed in at least one fresh trial", highlight)):
        rect(x, 220, 14, 14, color)
        label(x + 23, 227, name, 11)
    label(56, 310, "FRESH", 10, muted, True, mono)
    label(56, 331, "TRIALS · v1", 10, muted, True, mono)
    label(56, 542, "01 → 32", 10, muted, font=mono)
    for y, name in ((583, "v1 mean"), (612, "v2 mean"), (644, "RNG used")):
        label(56, y, name, 11, ink, font=mono)
    cols = 24
    for idx, (name, items) in enumerate(groups.items()):
        x = 208 + 384 * idx
        label(x, 279, name.replace("_", "-").capitalize(), 15, bold=True)
        label(x + 365, 279, f"{positive(items, 'v1')}/{len(items)} positive", 10, pos, font=mono, anchor="right")
        for i, r in enumerate(items):
            if not r["trials"]:
                continue
            left = x + i * (365 / cols)
            for j, trial in enumerate(r["trials"][1:]):
                rect(left, 305 + 7.8*j, 13.6, 6.3, shade(trial["v1"]))
            for y, score in ((583, "v1"), (612, "v2")):
                m = r["search"]["scores"][score]["winner"]["mean"]
                label(left+6.8, y, "+" if m > 0 else "−" if m < 0 else "=", 13, shade(m), True, mono, "center")
            rect(left+2, 639, 9, 9, highlight if advanced(r) else "#31434b")
    rect(56, 683, 1288, 1, "#44545a")
    winners = [r for r in records if r["trials"]]
    for x, group, title in ((56, winners, "All selected edits"),
                            (510, [r for r in winners if not advanced(r)], "RNG unchanged"),
                            (963, [r for r in winners if advanced(r)], "RNG advanced")):
        label(x, 725, title, 13, muted, True)
        label(x, 767, f"{positive(group, 'v1')}/{len(group)}", 24, ink, True)
        label(x + 125, 771, "positive v1 mean", 12, muted)
    label(56, 831, "Exploratory RNG split. Founder inputs differ across groups. All v2 scores use the same v1-selected edits.", 11, muted)
    fig.savefig(filename, facecolor=bg)
    plt.close(fig)
