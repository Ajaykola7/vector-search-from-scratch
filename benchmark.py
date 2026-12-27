"""Every number in the README: recall, distances computed, speed and memory of each index on two sets of vectors.

    python3 benchmark.py                   both sets, about half an hour
    python3 benchmark.py --set stories     or: random

"stories": 100,000 story embeddings and 1,000 more as queries. "random": random vectors of the same shape. The true
ten nearest neighbours of every query come from exact search. Writes results/benchmark_<set>.json.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import time

import numpy as np

from vsearch import data, flat
from vsearch.hnsw import HNSW

ROOT = pathlib.Path(__file__).resolve().parent
K = 10


def measured(search, queries, truth, **settings):
    begin = time.perf_counter()
    found, cost = search(queries, K, **settings)
    seconds = time.perf_counter() - begin
    return {**settings, "recall": flat.recall(found, truth), "distances": float(cost.mean()), "queries_per_second": len(queries) / seconds}


def contrast(vectors, queries, truth):
    """How much nearer the nearest neighbour is than a typical vector: the mean ratio of the two distances."""
    nearest = np.sqrt(((vectors[truth[:, 0]] - queries) ** 2).sum(1))
    typical = np.sqrt(flat.squared_distances(queries[:100], vectors[::50])).mean(1)
    return float(np.mean(nearest[:100] / typical))


def run(name, vectors, queries):
    count, dim = vectors.shape
    out = {"vectors": count, "dimensions": dim, "queries": len(queries), "k": K, "indexes": {}}
    begin = time.perf_counter()
    exact = flat.Exact(vectors)
    truth, _ = exact.search(queries, K)
    seconds = time.perf_counter() - begin
    out["nearest_over_typical_distance"] = contrast(vectors, queries, truth)
    out["indexes"]["exact"] = {"build_seconds": 0.0, "bytes_per_vector": exact.bytes_per_vector(),
                               "points": [{"recall": 1.0, "distances": float(count), "queries_per_second": len(queries) / seconds}]}
    print(f"{name}: exact {len(queries) / seconds:.0f} queries/s; nearest neighbour at {out['nearest_over_typical_distance']:.2f} of a typical distance", flush=True)

    def add(label, build, sweeps, size):
        begin = time.perf_counter()
        index = build()
        built = time.perf_counter() - begin
        points = [measured(index.search, queries, truth, **settings) for settings in sweeps]
        out["indexes"][label] = {"build_seconds": built, "bytes_per_vector": size(index), "points": points}
        best = max(points, key=lambda p: p["recall"])
        print(f"{name}: {label} built in {built:.0f} s, {size(index):.0f} bytes a vector; best recall {best['recall']:.3f} with {best['distances']:.0f} distances, "
              f"{best['queries_per_second']:.0f} queries/s", flush=True)
        return index

    clusters = int(round(count ** 0.5))
    add("inverted file", lambda: flat.InvertedFile(vectors, clusters), [{"probes": p} for p in (1, 2, 4, 8, 16, 32, 64)], lambda i: i.bytes_per_vector())
    for parts in (8, 16, 32):
        add(f"inverted file + {parts}-byte codes", lambda parts=parts: flat.CompressedFile(vectors, clusters, parts),
            [{"probes": p, "rerank": 0} for p in (1, 4, 16, 64)], lambda i: i.bytes_per_vector())
    add("inverted file + 16-byte codes, reranked", lambda: flat.CompressedFile(vectors, clusters, 16),
        [{"probes": p, "rerank": 100} for p in (1, 2, 4, 8, 16, 32, 64)], lambda i: i.bytes_per_vector(with_originals=True))
    graph = add("HNSW", lambda: HNSW(vectors, m=16, ef_construction=100), [{"ef": e} for e in (10, 20, 40, 80, 160, 320)], lambda i: i.bytes_per_vector())
    out["indexes"]["HNSW"].update({"links_per_vector": graph.link_count() / count, "layers": graph.top + 1, "distances_per_insertion": graph.build_distances / count})
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--set", choices=("stories", "random", "both"), default="both")
    parser.add_argument("--data", type=pathlib.Path, default=data.DATA)
    parser.add_argument("--vectors", type=int, default=100_000)
    arguments = parser.parse_args()
    (ROOT / "results").mkdir(exist_ok=True)
    queries = 1_000
    for name in (("stories", "random") if arguments.set == "both" else (arguments.set,)):
        everything = data.story_vectors(arguments.data, arguments.vectors + queries) if name == "stories" else data.random_vectors(arguments.vectors + queries, 128)
        result = run(name, everything[:arguments.vectors], everything[arguments.vectors:])
        (ROOT / f"results/benchmark_{name}.json").write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
