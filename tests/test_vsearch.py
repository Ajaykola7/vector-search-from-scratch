import contextlib
import io
import pathlib
import tempfile
import unittest

import numpy as np

import benchmark
from vsearch import data, flat
from vsearch.hnsw import HNSW


class Shared(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.vectors = data.clustered(3000, 16, 40, seed=0)
        cls.queries = data.clustered(60, 16, 40, seed=0)[:60] + 0.05
        cls.truth = np.argsort(((cls.vectors[None] - cls.queries[:, None]) ** 2).sum(2), 1, kind="stable")[:, :10]


class ExactSearch(Shared):
    def test_matches_a_plain_sort(self):
        found, cost = flat.Exact(self.vectors).search(self.queries, 10, block=7)
        np.testing.assert_array_equal(found, self.truth)
        self.assertTrue((cost == 3000).all())

    def test_distances_and_top(self):
        a, b = np.array([[0.0, 0.0], [3.0, 4.0]], np.float32), np.array([[3.0, 4.0], [0.0, 1.0]], np.float32)
        np.testing.assert_allclose(flat.squared_distances(a, b), [[25.0, 1.0], [0.0, 18.0]], atol=1e-5)
        ids, distances = flat.top(np.array([5.0, 1.0, 3.0, 2.0]), np.array([10, 11, 12, 13]), 3)
        self.assertEqual((ids.tolist(), distances.tolist()), ([11, 13, 12], [1.0, 2.0, 3.0]))
        self.assertEqual(len(flat.top(np.array([2.0, 1.0]), np.array([0, 1]), 5)[0]), 2)       # fewer vectors than asked for

    def test_recall(self):
        truth = np.array([[1, 2, 3, 4], [5, 6, 7, 8]])
        self.assertEqual(flat.recall(truth, truth), 1.0)
        self.assertEqual(flat.recall(np.array([[4, 3, 9, 9], [0, 0, 0, 0]]), truth), 0.25)
        self.assertEqual(flat.recall(np.array([[1, 2, 3, -1], [5, 6, 7, 8]]), truth), 0.875)   # -1 marks a missing answer


class Clustering(Shared):
    def test_kmeans_finds_separate_groups(self):
        rng = np.random.default_rng(0)
        centres = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0], [10.0, 10.0]], np.float32)
        points = (centres[np.repeat(np.arange(4), 100)] + 0.3 * rng.normal(size=(400, 2))).astype(np.float32)
        found, nearest = flat.kmeans(points, 4, seed=1)
        self.assertEqual(sorted(np.bincount(nearest).tolist()), [100, 100, 100, 100])
        self.assertLess(np.sqrt(flat.squared_distances(centres, found).min(1)).max(), 0.2)

    def test_the_start_is_spread_out(self):
        centres = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0], [10.0, 10.0]], np.float32)
        points = np.repeat(centres, 50, axis=0)                                 # four places, fifty copies of each
        for seed in range(20):
            start = flat.spread_start(points, 4, np.random.default_rng(seed))
            self.assertEqual(len({tuple(c) for c in start.tolist()}), 4)        # never two centres on the same place

    def test_kmeans_improves_and_assigns_to_the_nearest(self):
        def spread(rounds):
            centres, nearest = flat.kmeans(self.vectors, 20, rounds=rounds, seed=0)
            return float(((self.vectors - centres[nearest]) ** 2).sum()), centres, nearest
        start, later = spread(0)[0], spread(10)
        self.assertLess(later[0], 0.8 * start)
        np.testing.assert_array_equal(later[2], flat.squared_distances(self.vectors, later[1]).argmin(1))
        sampled = flat.kmeans(self.vectors, 20, seed=0, sample=500)
        self.assertEqual(len(sampled[1]), 3000)                                 # fitted on a sample, everything assigned

    def test_an_empty_cluster_is_restarted(self):
        points = np.array([[0.0], [0.0], [0.0], [5.0]], np.float32)
        centres, nearest = flat.kmeans(points, 2, seed=3)
        self.assertEqual(sorted(centres.ravel().round(3).tolist()), [0.0, 5.0])
        self.assertEqual(len(set(nearest.tolist())), 2)


class InvertedFiles(Shared):
    def test_looking_everywhere_is_exact(self):
        index = flat.InvertedFile(self.vectors, 30)
        found, cost = index.search(self.queries, 10, probes=30)
        np.testing.assert_array_equal(found, self.truth)
        self.assertTrue((cost == 3030).all())                                   # every vector, and the 30 centres
        self.assertEqual(sorted(index.ids.tolist()), list(range(3000)))         # every vector is in exactly one cluster
        self.assertEqual(index.starts[-1], 3000)

    def test_more_probes_find_more_for_more_work(self):
        index = flat.InvertedFile(self.vectors, 30)
        recalls, costs = zip(*[(flat.recall(f, self.truth), c.mean()) for f, c in (index.search(self.queries, 10, probes=p) for p in (1, 3, 10, 30))])
        self.assertEqual(sorted(recalls), list(recalls))
        self.assertEqual(sorted(costs), list(costs))
        self.assertGreater(recalls[1], 0.8)                                     # 0.98 when tried: a tenth of the clusters is enough here
        self.assertLess(costs[1], 0.25 * 3000)

    def test_a_small_cluster_gives_fewer_answers(self):
        index = flat.InvertedFile(self.vectors[:50], 25)
        found, _ = index.search(self.queries[:5], 10, probes=1)
        self.assertTrue((found == -1).any())                                    # a cluster of two cannot hold ten neighbours


class Quantizing(Shared):
    def test_codes_and_decoding(self):
        pq = flat.ProductQuantizer(self.vectors, 4, codes=32)
        codes = pq.encode(self.vectors)
        self.assertEqual((codes.shape, codes.dtype, pq.books.shape), ((3000, 4), np.uint8, (4, 32, 4)))
        self.assertLess(codes.max(), 32)
        decoded = pq.decode(codes)
        self.assertEqual(decoded.shape, self.vectors.shape)
        for part in range(4):                                                   # every piece went to its nearest learned piece
            piece = self.vectors[:20, part * 4:(part + 1) * 4]
            np.testing.assert_array_equal(codes[:20, part], flat.squared_distances(piece, pq.books[part]).argmin(1))
        with self.assertRaises(ValueError):
            flat.ProductQuantizer(self.vectors, 5)

    def test_table_distances_are_distances_to_the_decoded_vectors(self):
        pq = flat.ProductQuantizer(self.vectors, 4, codes=32)
        codes = pq.encode(self.vectors[:200])
        for query in self.queries[:5]:
            np.testing.assert_allclose(pq.distances(pq.table(query), codes), ((pq.decode(codes) - query) ** 2).sum(1), rtol=1e-4, atol=1e-4)

    def test_more_bytes_lose_less(self):
        errors = [float(((flat.ProductQuantizer(self.vectors, parts, codes=32).decode(flat.ProductQuantizer(self.vectors, parts, codes=32).encode(self.vectors))
                          - self.vectors) ** 2).sum(1).mean()) for parts in (2, 4, 8)]
        self.assertTrue(errors[0] > 1.3 * errors[1] > 1.3 * 1.3 * errors[2])    # about 2 times at each step when tried

    def test_compressed_file_and_reranking(self):
        index = flat.CompressedFile(self.vectors, 30, 4)
        self.assertEqual(index.codes.shape, (3000, 4))
        rough = flat.recall(index.search(self.queries, 10, probes=30)[0], self.truth)
        found, cost = index.search(self.queries, 10, probes=30, rerank=100)
        self.assertGreater(flat.recall(found, self.truth), max(rough, 0.95))    # exact distances for the best hundred repair the order
        self.assertTrue((cost == 3000 + 30 + 100).all())
        self.assertEqual(index.bytes_per_vector(), 12)
        self.assertEqual(index.bytes_per_vector(with_originals=True), 12 + 64)
        self.assertIsNone(flat.CompressedFile(self.vectors, 30, 4, keep_vectors=False).vectors)


class Graph(Shared):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.graph = HNSW(cls.vectors, m=8, ef_construction=60, seed=0)

    def test_the_graph_is_well_formed(self):
        graph = self.graph
        self.assertEqual(len(graph.links), 3000)
        self.assertEqual(len(graph.links[graph.entry]), graph.top + 1)          # the entry point is in the top layer
        for node, layers in enumerate(graph.links):
            for layer, neighbours in enumerate(layers):
                self.assertLessEqual(len(neighbours), 16 if layer == 0 else 8)
                self.assertEqual(len(set(neighbours)), len(neighbours))
                self.assertNotIn(node, neighbours)
                self.assertTrue(all(len(graph.links[n]) > layer for n in neighbours))       # links stay inside their layer
        sizes = [sum(len(layers) > layer for layers in graph.links) for layer in range(graph.top + 1)]
        self.assertEqual(sizes[0], 3000)
        self.assertEqual(sorted(sizes, reverse=True), sizes)                    # each layer is smaller than the one below
        reached, stack = {graph.entry}, [graph.entry]
        while stack:
            for n in graph.links[stack.pop()][0]:
                if n not in reached:
                    reached.add(n)
                    stack.append(n)
        self.assertGreater(len(reached), 0.99 * 3000)                           # layer 0 hangs together

    def test_it_finds_the_neighbours_with_few_distances(self):
        found, cost = self.graph.search(self.queries, 10, ef=64)
        self.assertGreater(flat.recall(found, self.truth), 0.9)                 # 1.0 when tried
        self.assertLess(cost.mean(), 0.3 * 3000)
        nearest_first = ((self.vectors[found] - self.queries[:, None]) ** 2).sum(2)
        self.assertTrue((np.diff(nearest_first, axis=1) >= -1e-5).all())

    def test_a_wider_search_is_no_worse(self):
        recalls = [flat.recall(self.graph.search(self.queries, 10, ef=ef)[0], self.truth) for ef in (10, 40, 160)]
        self.assertGreaterEqual(recalls[1] + 0.02, recalls[0])
        self.assertGreaterEqual(recalls[2] + 0.02, recalls[1])
        costs = [self.graph.search(self.queries, 10, ef=ef)[1].mean() for ef in (10, 160)]
        self.assertGreater(costs[1], costs[0])

    def test_the_same_seed_builds_the_same_graph(self):
        small = self.vectors[:400]
        a, b, c = HNSW(small, m=6, ef_construction=30, seed=1), HNSW(small, m=6, ef_construction=30, seed=1), HNSW(small, m=6, ef_construction=30, seed=2)
        self.assertEqual(a.links, b.links)
        self.assertNotEqual(a.links, c.links)
        self.assertEqual(a.build_distances, b.build_distances)

    def test_selection_spreads_the_links(self):
        points = np.array([[0.0, 0.0], [1.0, 0.0], [1.1, 0.0], [0.0, 1.5]], np.float32)       # 1 and 2 lie in the same direction from 0
        graph = HNSW(points, m=2, ef_construction=10)
        chosen = graph._select([(1.0, 1), (1.21, 2), (2.25, 3)], 2)
        self.assertEqual(chosen, [1, 3])                                        # 2 is nearer to 1 than to the new vector: skipped
        self.assertEqual(graph._select([(1.0, 1), (1.21, 2)], 2), [1, 2])       # with places left over, the skipped one is used

    def test_tiny_cases(self):
        one = HNSW(self.vectors[:1], m=4, ef_construction=10)
        np.testing.assert_array_equal(one.search(self.queries[:2], 3)[0], [[0, -1, -1], [0, -1, -1]])
        same = HNSW(np.ones((20, 4), np.float32), m=4, ef_construction=10)                 # twenty copies of one vector
        self.assertEqual(len(set(same.search(np.ones((1, 4), np.float32), 5)[0][0].tolist())), 5)
        self.assertAlmostEqual(self.graph.bytes_per_vector(), 64 + 4 * self.graph.link_count() / 3000)


class Embeddings(unittest.TestCase):
    TEXTS = ["the cat sat on the mat"] * 6 + ["a dog ran in the park"] * 6 + ["the cat and the dog played"] * 3

    def test_reading_stories(self):
        with tempfile.TemporaryDirectory() as folder:
            path = pathlib.Path(folder) / "s.txt"
            path.write_text("".join(f"story number {i}\n{data.END}\n" for i in range(25)))
            self.assertEqual(data.stories(path, 10, size=40), [f"story number {i}" for i in range(10)])
            self.assertEqual(len(data.stories(path, 100, size=40)), 25)

    def test_tfidf_rows_and_rare_words(self):
        matrix, words = data.tfidf(self.TEXTS + ["zebra the"], least=2)
        self.assertNotIn("zebra", words)
        self.assertEqual(matrix.shape, (16, len(words)))
        np.testing.assert_allclose(np.sqrt(np.asarray(matrix.multiply(matrix).sum(1)).ravel()), 1.0, atol=1e-5)
        cat, the = words.index("cat"), words.index("the")
        self.assertGreater(matrix[0, cat], matrix[0, the] / 2)                  # "the" twice still weighs less than twice "cat": it is everywhere

    def test_texts_about_the_same_thing_end_up_close(self):
        vectors = data.embed(data.tfidf(self.TEXTS, least=1)[0], 2)
        np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-5)
        self.assertGreater(float(vectors[0] @ vectors[1]), 0.99)                # two cat sentences
        self.assertLess(float(vectors[0] @ vectors[6]), 0.9)                    # a cat sentence and a dog sentence

    def test_made_up_vectors(self):
        random = data.random_vectors(100, 8, seed=1)
        np.testing.assert_allclose(np.linalg.norm(random, axis=1), 1.0, atol=1e-5)
        np.testing.assert_array_equal(random, data.random_vectors(100, 8, seed=1))
        self.assertEqual(data.clustered(50, 4, 5).shape, (50, 4))

    def test_the_benchmark_on_a_small_set(self):
        vectors = data.clustered(1500, 32, 20, seed=2)
        with contextlib.redirect_stdout(io.StringIO()):
            out = benchmark.run("test", vectors[:1400], vectors[1400:])
        self.assertEqual(set(out["indexes"]), {"exact", "inverted file", "inverted file + 8-byte codes", "inverted file + 16-byte codes",
                                               "inverted file + 32-byte codes", "inverted file + 16-byte codes, reranked", "HNSW"})
        self.assertLess(out["nearest_over_typical_distance"], 0.6)              # clustered: the nearest is much nearer than most
        for name, index in out["indexes"].items():
            self.assertTrue(all(0.0 <= p["recall"] <= 1.0 and p["distances"] > 0 for p in index["points"]), name)
        self.assertGreater(max(p["recall"] for p in out["indexes"]["HNSW"]["points"]), 0.9)


if __name__ == "__main__":
    unittest.main()
