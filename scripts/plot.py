"""The figure in the README, from results/benchmark_stories.json and results/benchmark_random.json.

    python3 scripts/plot.py        (after benchmark.py)
"""

import argparse
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
STYLE = {"exact": ("Exact search", "#202124", "*"), "inverted file": ("Inverted file", "#1a73e8", "o"),
         "inverted file + 16-byte codes": ("Inverted file + 16-byte codes", "#f29900", "s"),
         "inverted file + 16-byte codes, reranked": ("... reranked with the original vectors", "#d93025", "D"), "HNSW": ("HNSW graph", "#188038", "^")}
SIZES = ("exact", "inverted file", "HNSW", "inverted file + 32-byte codes", "inverted file + 16-byte codes", "inverted file + 8-byte codes")


def curves(axis, indexes, x, label):
    for name, (title, colour, marker) in STYLE.items():
        points = sorted(indexes[name]["points"], key=lambda p: p[x])
        axis.plot([p[x] for p in points], [100 * p["recall"] for p in points], marker + "-", color=colour, lw=1.8, ms=7 if marker == "*" else 5, label=title)
    axis.set_xscale("log")
    axis.set_xlabel(label)
    axis.set_ylim(0, 103)
    axis.grid(alpha=0.25)
    axis.spines[["top", "right"]].set_visible(False)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=pathlib.Path, default=ROOT / "results")
    parser.add_argument("--out", type=pathlib.Path, default=ROOT / "docs/overview.png")
    arguments = parser.parse_args()
    stories = json.loads((arguments.results / "benchmark_stories.json").read_text())
    random = json.loads((arguments.results / "benchmark_random.json").read_text())
    figure, ((a, b), (c, d)) = plt.subplots(2, 2, figsize=(13, 9.2))
    curves(a, stories["indexes"], "distances", "distances computed per query")
    a.set_title(f"Story embeddings ({stories['vectors']:,} vectors of {stories['dimensions']})")
    a.set_ylabel("ten nearest neighbours found (%)")
    a.legend(frameon=False, fontsize=8.5, loc="lower right")
    curves(b, random["indexes"], "distances", "distances computed per query")
    b.set_title("Random vectors of the same shape")
    curves(c, stories["indexes"], "queries_per_second", "queries a second (NumPy on a laptop)")
    c.set_title("Story embeddings: the same against wall-clock speed")
    c.set_ylabel("ten nearest neighbours found (%)")
    names = [n for n in SIZES if n in stories["indexes"]]
    sizes = [stories["indexes"][n]["bytes_per_vector"] for n in names]
    best = [max(p["recall"] for p in stories["indexes"][n]["points"]) for n in names]
    bars = d.barh(range(len(names)), sizes, color=["#202124", "#1a73e8", "#188038", "#f6c26b", "#f29900", "#b06000"][:len(names)])
    for bar, size, recall in zip(bars, sizes, best):
        d.text(size * 1.08, bar.get_y() + bar.get_height() / 2, f"{size:.0f} bytes, up to {100 * recall:.0f}% found", va="center", fontsize=8.5)
    d.set_yticks(range(len(names)))
    d.set_yticklabels([n.replace("inverted file", "IVF") for n in names], fontsize=9)
    d.invert_yaxis()
    d.set_xscale("log")
    d.set_xlim(8, max(sizes) * 40)
    d.set_xlabel("bytes stored per vector")
    d.set_title("Memory, without reranking")
    d.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    arguments.out.parent.mkdir(exist_ok=True)
    figure.savefig(arguments.out, dpi=120, metadata={"Software": None})


if __name__ == "__main__":
    main()
