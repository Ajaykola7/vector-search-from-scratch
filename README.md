# vector-search-from-scratch

The part of a retrieval system that finds the nearest vectors without comparing the query with all of them: an
inverted file, product quantization and an HNSW graph, written from scratch in NumPy and measured against exact
search on 100,000 embeddings of real stories and on random vectors of the same shape.

On the story embeddings the graph finds 97.6% of the true ten nearest neighbours while computing 739 distances per
query instead of 100,000, and the inverted file reaches 98.1% with 5,609. Product quantization shrinks a vector from
512 bytes to 24 but on its own finds only 60%; reranking its best hundred matches with the original vectors brings
that to 98.5%. On random vectors every index fails: computing a fifth of all distances finds 59%. In this NumPy code
the inverted file is the quickest by the clock, 4.4 times exact search at 98% recall, while the graph, for all the
distances it saves, is only 1.3 times quicker.

## Results

![Recall against distances computed for the story embeddings and for random vectors, recall against queries a
second, and bytes stored per vector](docs/overview.png)

100,000 story embeddings of 128 numbers, 1,000 more as queries, ten neighbours wanted. *Found* is recall: the share
of exact search's ten answers that the index also returns.

| Index | Setting | Found | Distances per query | Queries a second | Bytes per vector | Build |
|---|---|---|---|---|---|---|
| Exact search | | 100% | 100,000 | 922 | 512 | none |
| Inverted file, 316 clusters | 4 nearest clusters | 88.5% | 1,794 | 9,016 | 520 | 2.8 s |
| | 8 | 95.2% | 3,085 | 6,341 | | |
| | 16 | 98.1% | 5,609 | 4,019 | | |
| | 64 | 99.8% | 20,559 | 1,246 | | |
| Inverted file + 16-byte codes | 16 | 59.5% | 5,609 | 587 | 24 | 14 s |
| ... reranked with the original vectors | 16 | 97.2% | 5,709 | 581 | 536 | 14 s |
| HNSW graph | `ef` 20 | 93.8% | 484 | 1,959 | 618 | 356 s |
| | 40 | **97.6%** | **739** | 1,213 | | |
| | 80 | 99.3% | 1,183 | 698 | | |
| | 160 | 99.9% | 1,932 | 393 | | |

- **The graph computes by far the fewest distances.** It finds 97.6% of the neighbours with 739 distances, 0.7% of
  the vectors. The inverted file needs 5,609 for 98.1%, 7.6 times as many.
- **Speed here follows Python, not distances.** The inverted file answers 4,019 queries a second at 98.1%, 4.4 times
  exact search. The graph answers 1,213 at 97.6%, only 1.3 times exact search: every vector it visits costs a step
  of Python and a small NumPy call, while exact search and the inverted file hand whole blocks to the matrix
  library. The count of distances is the number that carries over to compiled code.
- **Compression trades accuracy for memory, and reranking buys the accuracy back.** Codes of 8, 16 and 32 bytes find
  46.7%, 59.6% and 77.9% even when 64 of the 316 clusters are searched. With 16-byte codes a vector takes 24 bytes with
  its id, 21 times less than the original; reranking the best hundred by exact distance then finds up to 98.5%, but
  the original vectors must be kept somewhere to do it.
- **Indexes live on structure.** A story's nearest neighbour is at 0.53 of the distance of a typical story; for
  random vectors that ratio is 0.79, and nothing is much nearer than anything else. There the inverted file finds
  58.8% after computing 20,604 distances, the graph 58.6% with 7,827, and 16-byte codes 17.3%.
- **The graph is the dearest to build:** 356 seconds and 4,236 distances for every vector inserted, against 2.8
  seconds for the inverted file, and 106 bytes of links per vector on top of the 512.

The whole benchmark took 17 minutes on the laptop, 13 of them building the two graphs.

## How it works

Every index answers the same question, "which ten stored vectors are nearest to this one?", and each gives up a
little accuracy to avoid most of the work. Three costs are measured for each: how many distances it computes per
query (which carries over to any hardware), how long that takes here, and how many bytes it stores per vector.

1. **Exact search** ([`vsearch/flat.py`](vsearch/flat.py)) compares the query with everything. It is the reference:
   *recall* below is the share of its ten answers that an index also finds.
2. **Inverted file (IVF).** k-means splits the vectors into 316 clusters (the square root of their number). A query
   is compared with the 316 cluster centres and then only with the vectors in the nearest few clusters. k-means is
   started from spread-out centres (k-means++), because random starts often leave two centres in one group.
3. **Product quantization (PQ;** Jegou et al., 2011**).** Each vector is cut into 8, 16 or 32 pieces, and each piece
   is replaced by the nearest of 256 learned pieces, so a vector of 512 bytes becomes 8 to 32 bytes. The distance
   from a query to a compressed vector is a sum of numbers looked up in a table that is computed once per query.
   Here the codes are stored inside an inverted file, and encode each vector's difference from its cluster centre.
4. **Reranking.** Compressed distances are approximate, so the best hundred compressed matches are fetched and
   ordered by their exact distance. That repairs the order at the price of keeping the original vectors.
5. **HNSW** ([`vsearch/hnsw.py`](vsearch/hnsw.py); Malkov and Yashunin, 2018). A graph in layers: every vector is in
   the bottom layer and a random few are also in higher ones. A search starts at the top, walks greedily towards the
   query, and drops a layer each time it can get no closer; in the bottom layer it keeps the best `ef` vectors
   found so far. Links are chosen with the paper's heuristic, which skips a candidate that is nearer to an already
   chosen neighbour than to the new vector, so links point in different directions.
6. **The vectors** ([`vsearch/data.py`](vsearch/data.py)). No embedding model is downloaded. The story embeddings are
   latent semantic analysis of TinyStories: word counts weighted by TF-IDF, reduced to the 128 strongest directions.
   Stories that use the same words end up near each other, which gives the vectors the clustered structure that
   indexes rely on. The random vectors have the same shape and no structure.

## Limits

- **NumPy and Python, not compiled code.** The distance counts are exact, but the wall-clock speeds are those of
  this implementation: the graph search runs one Python step per visited vector, while exact search is one call
  into a tuned matrix library. In compiled code the order of the speeds is different.
- **100,000 vectors.** Indexes matter most at a hundred or a thousand times this size, where exact search is too
  slow and memory decides what is possible.
- **Embeddings from word counts,** not from a neural model. They have the clustered structure that indexes rely on,
  but neural embeddings spread differently.
- **No deletions, no updates, no filtering,** and everything is in memory.
- **Speeds were measured once,** on one laptop.

## Run it

Python 3.9 or later.

```bash
pip install -r requirements.txt
python3 -m unittest discover -s tests -t .
```

The tests need no data. For the story embeddings, download `TinyStoriesV2-GPT4-train.txt` from
[TinyStories on Hugging Face](https://huggingface.co/datasets/roneneldan/TinyStories) into
`../datasets/tinystories/download` (about 2.2 GB; the first 101,000 stories are used).

```bash
python3 benchmark.py                   # both sets of vectors; or --set random, which needs no download
python3 scripts/plot.py
```

## Tests

25 tests. Exact search against a plain sort; distances, top-k and recall. k-means: separate groups found; a spread-out
start never putting two centres on one place; improving and assigning to the nearest; an empty cluster restarted.
Inverted file: looking everywhere being exact; more probes finding more for more work; a small cluster giving fewer
answers. Product quantization: codes and decoding; table distances being distances to the decoded vectors; more
bytes losing less; the compressed file and reranking. HNSW: the graph being well formed (degrees, layers, links,
connected); finding the neighbours with few distances; a wider search being no worse; the same seed building the
same graph; the selection rule spreading links; one vector and twenty identical vectors. Embeddings: reading
stories; TF-IDF rows and rare words; texts with the same words ending up close; the made-up vectors; and the whole
benchmark on a small set.

## Where the numbers come from

Every number in this README comes from running the code in this repository.

## License

MIT, see [LICENSE](LICENSE). TinyStories is by Eldan and Li (2023) and is not included.
