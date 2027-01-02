"""Regenerate the independent mutation figures using only the saved results."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot(folder, destination=None):
    # The runner plots before publication. Subsequent renders must leave
    # the manifest-covered artifacts intact, even across library versions.
    if destination is None:
        destination = folder if not (folder / "manifest.json").exists() else folder / "rerendered"
    if destination.resolve() == folder.resolve() and (folder / "manifest.json").exists():
        raise ValueError("Choose a separate figure directory for a published run")
    destination.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(s) for s in (folder / "searches.jsonl").read_text().splitlines()]
    groups = json.loads((folder / "summary.json").read_text())["groups"]
    colors = {"minimal": "#ac5308", "branch_rich": "#126c8a", "replication_rich": "#7a4997"}
    labels = ["All winners", "Minimal", "Branch-rich", "Replication-rich"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.4), layout="constrained")
    for ax, score in zip(axes, ("v1", "v2")):
        ax.axhline(0, color="#81858a", lw=1)
        for (group, color), marker, label in zip(colors.items(), ("o", "s", "^"), labels[1:]):
            panels = [r["scores"][score]["winner"] for r in rows
                      if r["stratum"] == group and "winner" in r["edges"]]
            ax.scatter([p["discovery"] for p in panels], [p["mean"] for p in panels],
                       label=f"{label} ({len(panels)})", marker=marker, s=34, alpha=.72, c=color)
        ax.set(xlabel="Discovery gain", ylabel="Mean gain on fresh seeds",
               title=f"Fitness {score}  ·  same selected edits")
        ax.legend(frameon=False, fontsize=9)
    fig.suptitle("Do the selected winners improve on fresh seeds?", weight="bold", size=16)
    fig.savefig(destination / "gains.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    for ax, role, field, title in (
        (axes[0], "winner", "positive_share", "Share with positive fresh mean"),
        (axes[1], "contrast", "mean", "Fresh gain minus comparator gain"),
    ):
        for score, offset, marker, color in (("v1", -.10, "o", "#126c8a"), ("v2", .10, "s", "#ac5308")):
            for i, name in enumerate(["all", *colors]):
                est = groups[name][score][role][field]
                if est["interval"]:
                    ax.plot(est["interval"], [i + offset] * 2, color=color, lw=2)
                if est["n"]:
                    ax.scatter(est["mean"], i + offset, c=color, marker=marker,
                               label=score if not i else None, zorder=3)
        counts = [groups[name]["v1"][role][field]["n"] for name in ["all", *colors]]
        ax.set_yticks(range(4), [f"{label} ({n})" for label, n in zip(labels, counts)])
        ax.set(ylim=(3.5, -.5), title=title)
        ax.grid(axis="x", alpha=.2)
        if counts[0]:
            ax.legend(loc="upper center", bbox_to_anchor=(.5, -.10), ncol=2, frameon=False)
    axes[0].set_xlim(-.02, 1.02)
    axes[1].axvline(0, color="#81858a", lw=1)
    fig.suptitle("Search-level estimates and 95% bootstrap intervals", weight="bold", size=16)
    fig.savefig(destination / "contrasts.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--output", type=Path, help="Figure directory (default: FOLDER/rerendered)")
    args = parser.parse_args()
    plot(args.folder, args.output or args.folder / "rerendered")
