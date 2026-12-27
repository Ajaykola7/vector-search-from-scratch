"""Exact search, k-means, and the two classic ways of not comparing a query with everything: an inverted file
(compare only with vectors in the nearest few clusters) and product quantization (compare with compressed vectors).

Distances are squared Euclidean throughout. Every search also reports how many distances it computed, which is the
cost that carries over to other hardware; wall-clock time in NumPy does not.
"""

from __future__ import annotations

import numpy as np


def squared_distances(queries, vectors):
    """(q, n) squared Euclidean distances."""
    return np.maximum((queries ** 2).sum(1)[:, None] - 2.0 * queries @ vectors.T + (vectors ** 2).sum(1)[None], 0.0)


def top(distances, ids, k):
    """The k smallest distances of one query and their ids, nearest first."""
    k = min(k, len(distances))
    part = np.argpartition(distances, k - 1)[:k]
    order = part[np.argsort(distances[part], kind="stable")]
    return ids[order], distances[order]


class Exact:
    """Compare with everything."""

    def __init__(self, vectors):
        self.vectors = np.ascontiguousarray(vectors, np.float32)

    def search(self, queries, k, block=256):
        """ids (q, k) nearest first, and the number of distances computed for each query."""
        found = np.empty((len(queries), k), np.int64)
        ids = np.arange(len(self.vectors))
        for start in range(0, len(queries), block):
            distances = squared_distances(queries[start:start + block], self.vectors)
            for row, d in enumerate(distances):
                found[start + row] = top(d, ids, k)[0]
        return found, np.full(len(queries), len(self.vectors))

    def bytes_per_vector(self):
        return 4 * self.vectors.shape[1]


def recall(found, truth):
    """The share of the true nearest neighbours that were found, averaged over queries."""
    return float(np.mean([len(set(f.tolist()) & set(t.tolist())) / len(t) for f, t in zip(found, truth)]))


def spread_start(vectors, count, rng):
    """Starting centres chosen one at a time, each drawn with probability proportional to its squared distance from
    the nearest centre already chosen (k-means++; Arthur and Vassilvitskii, 2007). Plain random starts often put
    two centres in one group and none in another."""
    centres = np.empty((count, vectors.shape[1]), np.float32)
    centres[0] = vectors[rng.integers(len(vectors))]
    nearest = ((vectors - centres[0]) ** 2).sum(1).astype(np.float64)
    for i in range(1, count):
        total = nearest.sum()
        pick = rng.choice(len(vectors), p=nearest / total) if total > 0 else rng.integers(len(vectors))
        centres[i] = vectors[pick]
        nearest = np.minimum(nearest, ((vectors - centres[i]) ** 2).sum(1))
    return centres


def kmeans(vectors, count, rounds=15, seed=0, sample=None):
    """Lloyd's algorithm from a spread-out start. Returns (centres, assignment of every vector). A cluster that
    loses all its members is restarted at the vector currently farthest from its centre. sample: fit on this many
    random vectors only, then assign all of them."""
    rng = np.random.default_rng(seed)
    fit = vectors if sample is None or sample >= len(vectors) else vectors[rng.choice(len(vectors), sample, replace=False)]
    centres = spread_start(np.asarray(fit, np.float32), count, rng)
    for _ in range(rounds):
        nearest, distance = assign(fit, centres)
        sums = np.zeros_like(centres)
        np.add.at(sums, nearest, fit)
        sizes = np.bincount(nearest, minlength=count)
        filled = sizes > 0
        centres[filled] = sums[filled] / sizes[filled, None]
        for empty in np.flatnonzero(~filled):
            far = int(distance.argmax())
            centres[empty], distance[far] = fit[far], 0.0
    return centres, assign(vectors, centres)[0]


def assign(vectors, centres, block=8192):
    """For every vector its nearest centre and the squared distance to it."""
    nearest = np.empty(len(vectors), np.int64)
    distance = np.empty(len(vectors), np.float32)
    for start in range(0, len(vectors), block):
        d = squared_distances(vectors[start:start + block], centres)
        nearest[start:start + block] = d.argmin(1)
        distance[start:start + block] = d[np.arange(len(d)), nearest[start:start + block]]
    return nearest, distance


class InvertedFile:
    """IVF: the vectors are split into clusters; a query is compared only with the vectors of its nearest few."""

    def __init__(self, vectors, clusters, seed=0, sample=50_000):
        self.vectors = np.ascontiguousarray(vectors, np.float32)
        self.centres, nearest = kmeans(self.vectors, clusters, seed=seed, sample=sample)
        order = np.argsort(nearest, kind="stable")
        self.ids = order                                                  # vector ids, grouped by cluster
        self.grouped = self.vectors[order]                                # each cluster's vectors lie side by side
        self.lengths = (self.grouped ** 2).sum(1)
        self.starts = np.concatenate([[0], np.cumsum(np.bincount(nearest, minlength=clusters))])

    def nearest_clusters(self, query, probes):
        if probes >= len(self.centres):
            return np.arange(len(self.centres))
        return np.argpartition(((self.centres - query) ** 2).sum(1), probes - 1)[:probes]

    def search(self, queries, k, probes=8):
        found, cost = np.full((len(queries), k), -1, np.int64), np.empty(len(queries), np.int64)
        for row, query in enumerate(queries):
            spans = [slice(self.starts[c], self.starts[c + 1]) for c in self.nearest_clusters(query, probes)]
            # squared distance up to the query's own length, which does not change the order; no vector is copied
            distances = np.concatenate([self.lengths[span] - 2.0 * (self.grouped[span] @ query) for span in spans])
            ids = top(distances, np.concatenate([self.ids[span] for span in spans]), k)[0]
            found[row, :len(ids)] = ids
            cost[row] = len(self.centres) + len(distances)
        return found, cost

    def bytes_per_vector(self):
        return 4 * self.vectors.shape[1] + 8


class ProductQuantizer:
    """PQ (Jegou et al., 2011): cut each vector into `parts` pieces and replace each piece by the nearest of 256
    learned pieces. A vector becomes `parts` bytes, and the distance from a query to it is a sum of `parts` numbers
    looked up in a small table that is computed once per query."""

    def __init__(self, vectors, parts, seed=0, sample=50_000, codes=256):
        dim = vectors.shape[1]
        if dim % parts:
            raise ValueError("the number of parts must divide the dimension")
        self.parts, self.width = parts, dim // parts
        self.books = np.stack([kmeans(vectors[:, p * self.width:(p + 1) * self.width], codes, seed=seed + p, sample=sample)[0] for p in range(parts)])

    def encode(self, vectors):
        """(n, parts) bytes."""
        return np.stack([assign(vectors[:, p * self.width:(p + 1) * self.width], self.books[p])[0] for p in range(self.parts)], 1).astype(np.uint8)

    def decode(self, codes):
        return np.concatenate([self.books[p][codes[:, p]] for p in range(self.parts)], 1)

    def table(self, query):
        """(parts, 256): squared distance from each piece of the query to each learned piece."""
        pieces = query.reshape(self.parts, 1, self.width)
        return ((self.books - pieces) ** 2).sum(2)

    def distances(self, table, codes):
        """Squared distances from the query behind `table` to the vectors behind `codes`, without decoding them."""
        return table[np.arange(self.parts), codes].sum(1)


class CompressedFile:
    """IVF with product-quantized vectors (IVFADC): clusters as in InvertedFile, but inside a cluster each vector is
    stored as the PQ code of its difference from the cluster centre. rerank: fetch this many of the best compressed
    matches and order them by their exact distance, which needs the original vectors after all."""

    def __init__(self, vectors, clusters, parts, seed=0, sample=50_000, keep_vectors=True):
        vectors = np.ascontiguousarray(vectors, np.float32)
        self.centres, nearest = kmeans(vectors, clusters, seed=seed, sample=sample)
        self.pq = ProductQuantizer(vectors - self.centres[nearest], parts, seed=seed + 1, sample=sample)
        order = np.argsort(nearest, kind="stable")
        self.ids, self.cluster = order, nearest[order]
        self.codes = self.pq.encode(vectors[order] - self.centres[self.cluster])
        self.starts = np.concatenate([[0], np.cumsum(np.bincount(nearest, minlength=clusters))])
        self.vectors = vectors if keep_vectors else None

    def search(self, queries, k, probes=8, rerank=0):
        found, cost = np.full((len(queries), k), -1, np.int64), np.empty(len(queries), np.int64)
        for row, query in enumerate(queries):
            to_centres = ((self.centres - query) ** 2).sum(1)
            nearest = np.argpartition(to_centres, probes - 1)[:probes] if probes < len(self.centres) else np.arange(len(self.centres))
            ids, distances = [], []
            for c in nearest:
                span = slice(self.starts[c], self.starts[c + 1])
                distances.append(self.pq.distances(self.pq.table(query - self.centres[c]), self.codes[span]))
                ids.append(self.ids[span])
            ids, distances = np.concatenate(ids), np.concatenate(distances)
            cost[row] = len(self.centres) + len(ids)
            if rerank:
                ids = top(distances, ids, max(rerank, k))[0]
                distances = ((self.vectors[ids] - query) ** 2).sum(1)
                cost[row] += len(ids)
            best = top(distances, ids, k)[0]
            found[row, :len(best)] = best
        return found, cost

    def bytes_per_vector(self, with_originals=False):
        return self.pq.parts + 8 + (4 * self.centres.shape[1] if with_originals else 0)
