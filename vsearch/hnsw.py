"""HNSW (Malkov and Yashunin, 2018): a graph in which every vector is linked to some of its near neighbours, in layers.

Every vector is in layer 0. A random few are also in layer 1, fewer still in layer 2, and so on. A search starts at
the top, where there are few vectors and the links are long, walks greedily towards the query, and drops a layer
each time it can get no closer. In layer 0 it keeps the `ef` best vectors found so far and stops when none of the
unexplored ones could improve them.

Links are chosen with the paper's heuristic: a candidate is linked only if it is nearer to the new vector than to
any neighbour already chosen, which keeps links pointing in different directions instead of into one clump.
"""

from __future__ import annotations

import heapq
import math

import numpy as np


class HNSW:
    def __init__(self, vectors, m=16, ef_construction=100, seed=0, report=None):
        """m: links per vector in the upper layers (twice as many in layer 0). ef_construction: how many candidates
        an insertion looks at."""
        self.vectors = np.ascontiguousarray(vectors, np.float32)
        self.m, self.m0, self.ef_construction = m, 2 * m, ef_construction
        self.links = []                                                   # per vector: one list of neighbours per layer
        self.entry, self.top = None, -1
        self.computed = 0                                                 # distances computed so far
        self._seen = np.zeros(len(self.vectors), np.int32)
        self._round = 0
        rng = np.random.default_rng(seed)
        levels = np.floor(-np.log(1.0 - rng.random(len(self.vectors))) / math.log(m)).astype(int)
        for i in range(len(self.vectors)):
            self._insert(i, int(levels[i]))
            if report and (i + 1) % 10_000 == 0:
                report(i + 1)
        self.build_distances = self.computed

    def _distances(self, query, ids):
        self.computed += len(ids)
        difference = self.vectors[ids] - query
        return np.einsum("ij,ij->i", difference, difference)

    def _search_layer(self, query, starts, ef, layer):
        """The `ef` nearest vectors to the query that a walk from `starts` finds in one layer: [(distance, id)],
        nearest first."""
        self._round += 1
        seen, stamp = self._seen, self._round
        candidates = list(starts)
        heapq.heapify(candidates)
        best = [(-d, i) for d, i in starts]                               # a max-heap of the best so far
        heapq.heapify(best)
        for _, i in starts:
            seen[i] = stamp
        while candidates:
            distance, node = heapq.heappop(candidates)
            if distance > -best[0][0] and len(best) >= ef:
                break
            fresh = [n for n in self.links[node][layer] if seen[n] != stamp]
            if not fresh:
                continue
            seen[fresh] = stamp
            for d, n in zip(self._distances(query, fresh).tolist(), fresh):
                if len(best) < ef or d < -best[0][0]:
                    heapq.heappush(candidates, (d, n))
                    heapq.heappush(best, (-d, n))
                    if len(best) > ef:
                        heapq.heappop(best)
        return sorted((-d, i) for d, i in best)

    def _select(self, candidates, count):
        """Pick up to `count` of the candidates [(distance to the new vector, id)], nearest first, skipping any that
        is nearer to an already chosen one than to the new vector. Left-over places go to the nearest skipped ones."""
        chosen, skipped = [], []
        for distance, node in candidates:
            if len(chosen) == count:
                break
            if chosen and float(self._distances(self.vectors[node], chosen).min()) < distance:
                skipped.append(node)
            else:
                chosen.append(node)
        return chosen + skipped[:count - len(chosen)]

    def _insert(self, new, level):
        self.links.append([[] for _ in range(level + 1)])
        if self.entry is None:
            self.entry, self.top = new, level
            return
        query = self.vectors[new]
        nearest = [(float(self._distances(query, [self.entry])[0]), self.entry)]
        for layer in range(self.top, level, -1):                          # walk down to the new vector's top layer
            nearest = self._search_layer(query, nearest, 1, layer)
        for layer in range(min(level, self.top), -1, -1):
            found = self._search_layer(query, nearest, self.ef_construction, layer)
            limit = self.m0 if layer == 0 else self.m
            neighbours = self._select(found, self.m)
            self.links[new][layer] = list(neighbours)
            for n in neighbours:                                          # link back, and trim a list that got too long
                back = self.links[n][layer]
                back.append(new)
                if len(back) > limit:
                    distances = self._distances(self.vectors[n], back)
                    self.links[n][layer] = self._select(sorted(zip(distances.tolist(), back)), limit)
            nearest = found
        if level > self.top:
            self.entry, self.top = new, level

    def search(self, queries, k, ef=64):
        """ids (q, k) nearest first, and the number of distances computed for each query."""
        found, cost = np.full((len(queries), k), -1, np.int64), np.empty(len(queries), np.int64)
        for row, query in enumerate(np.asarray(queries, np.float32)):
            before = self.computed
            nearest = [(float(self._distances(query, [self.entry])[0]), self.entry)]
            for layer in range(self.top, 0, -1):
                nearest = self._search_layer(query, nearest, 1, layer)
            best = self._search_layer(query, nearest, max(ef, k), 0)[:k]
            found[row, :len(best)] = [i for _, i in best]
            cost[row] = self.computed - before
        return found, cost

    def link_count(self):
        return sum(len(layer) for node in self.links for layer in node)

    def bytes_per_vector(self):
        """The vector itself plus four bytes for every link."""
        return 4 * self.vectors.shape[1] + 4 * self.link_count() / len(self.vectors)
