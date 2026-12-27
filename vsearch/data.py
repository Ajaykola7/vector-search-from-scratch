"""The vectors to search: embeddings of real stories, and random vectors of the same shape to compare with.

The story embeddings are made here with latent semantic analysis, so no model has to be downloaded: count the words
of each TinyStories story (Eldan and Li, 2023), weight them by TF-IDF, and keep the 128 strongest directions of that
matrix. Stories that use the same words end up near each other, which gives the vectors the clustered structure that
search indexes rely on. The random vectors have none.
"""

from __future__ import annotations

import pathlib
import re
from collections import Counter

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import svds

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA = ROOT.parent / "datasets/tinystories"
END = "<|endoftext|>"
WORD = re.compile(r"[a-z']+")


def stories(path, count, size=8_000_000):
    """The first `count` stories of the file."""
    out, rest = [], ""
    with open(path, encoding="utf-8") as f:
        while len(out) < count:
            block = f.read(size)
            if not block:
                break
            parts = (rest + block).split(END)
            rest = parts.pop()
            out.extend(p.strip() for p in parts if p.strip())
    return out[:count]


def tfidf(texts, least=5, most=20_000):
    """A sparse (texts, words) matrix of TF-IDF weights with rows of length 1, and the words. Words in fewer than
    `least` texts are dropped, and only the `most` commonest are kept."""
    counts = [Counter(WORD.findall(text.lower())) for text in texts]
    in_texts = Counter(word for c in counts for word in c)
    words = [w for w, n in in_texts.most_common(most) if n >= least]
    column = {w: i for i, w in enumerate(words)}
    idf = np.log(len(texts) / np.array([in_texts[w] for w in words], np.float64)) + 1.0
    rows, columns, values = [], [], []
    for row, c in enumerate(counts):
        for word, n in c.items():
            if word in column:
                rows.append(row)
                columns.append(column[word])
                values.append((1.0 + np.log(n)) * idf[column[word]])
    matrix = sparse.csr_matrix((values, (rows, columns)), shape=(len(texts), len(words)), dtype=np.float32)
    lengths = np.sqrt(np.asarray(matrix.multiply(matrix).sum(1)).ravel())
    lengths[lengths == 0] = 1.0
    return sparse.diags(1.0 / lengths).dot(matrix).tocsr().astype(np.float32), words


def embed(matrix, dim, seed=0):
    """The rows of the matrix in its `dim` strongest directions, each scaled to length 1: (rows, dim)."""
    start = np.random.default_rng(seed).normal(size=min(matrix.shape)).astype(np.float32)
    u, s, _ = svds(matrix, k=dim, v0=start)
    order = np.argsort(-s)
    vectors = (u[:, order] * s[order]).astype(np.float32)
    return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)


def story_vectors(root=DATA, count=101_000, dim=128):
    """Embeddings of the first `count` stories, made once and kept beside the download."""
    root = pathlib.Path(root)
    folder = root / "cache-vsearch"
    folder.mkdir(exist_ok=True)
    path = folder / f"stories_{count}_{dim}.npy"
    if not path.exists():
        texts = stories(root / "download/TinyStoriesV2-GPT4-train.txt", count)
        if len(texts) < count:
            raise ValueError(f"only {len(texts)} stories found")
        np.save(path, embed(tfidf(texts)[0], dim))
    return np.load(path)


def random_vectors(count, dim, seed=0):
    """Random directions: vectors with no structure to exploit."""
    vectors = np.random.default_rng(seed).normal(size=(count, dim)).astype(np.float32)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def clustered(count, dim, clusters, spread=0.35, seed=0):
    """Vectors scattered around `clusters` random centres: an easy case, used by the tests."""
    rng = np.random.default_rng(seed)
    centres = rng.normal(size=(clusters, dim)).astype(np.float32)
    return (centres[rng.integers(0, clusters, count)] + spread * rng.normal(size=(count, dim))).astype(np.float32)
