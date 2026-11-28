"""Retrieval over the restaurant's own documents (data/knowledge/*.md).

Each '## ' section is one chunk. Retrieval is TF-IDF with cosine similarity (numpy only).
The retrieved sections are given to the LLM, so it reasons from the restaurant's rules, not from its imagination.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from agent.data import DATA_DIR

KNOWLEDGE_DIR = DATA_DIR / "knowledge"
STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "with", "is", "are", "be", "at", "by", "it", "its",
    "this", "that", "we", "our", "you", "your", "as", "from", "not", "no", "when", "what", "who", "how", "one", "two",
    "all", "any", "per", "more", "most", "less", "than", "then", "them", "they", "their", "there", "into", "over",
}


@dataclass(frozen=True)
class Chunk:
    doc: str
    heading: str
    text: str

    @property
    def label(self) -> str:
        return f"{self.doc} › {self.heading}"


def _tokens(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-zà-ÿ]+", text.lower()) if len(t) > 2 and t not in STOPWORDS]


def load_chunks() -> list[Chunk]:
    chunks = []
    for path in sorted(KNOWLEDGE_DIR.glob("*.md")):
        doc = path.stem.replace("_", " ")
        for part in re.split(r"\n## ", path.read_text(encoding="utf-8")):
            lines = part.strip().splitlines()
            if not lines or lines[0].startswith("# "):
                continue
            chunks.append(Chunk(doc, lines[0].strip(), " ".join(line.strip() for line in lines[1:] if line.strip())))
    return chunks


@lru_cache(maxsize=1)
def _index():
    chunks = load_chunks()
    docs = [_tokens(c.heading + " " + c.heading + " " + c.text) for c in chunks]  # the heading counts twice
    vocab = sorted({t for d in docs for t in d})
    position = {t: i for i, t in enumerate(vocab)}
    doc_freq = Counter(t for d in docs for t in set(d))
    idf = np.array([math.log((1 + len(docs)) / (1 + doc_freq[t])) + 1 for t in vocab])
    matrix = np.zeros((len(docs), len(vocab)))
    for row, doc in enumerate(docs):
        for term, count in Counter(doc).items():
            matrix[row, position[term]] = count
    matrix *= idf
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-12
    return chunks, position, idf, matrix


def retrieve(query: str, k: int = 3) -> list[tuple[Chunk, float]]:
    chunks, position, idf, matrix = _index()
    vector = np.zeros(len(position))
    for term, count in Counter(_tokens(query)).items():
        if term in position:
            vector[position[term]] = count * idf[position[term]]
    if not vector.any():
        return []
    vector /= np.linalg.norm(vector)
    similarity = matrix @ vector
    best = np.argsort(-similarity)[:k]
    return [(chunks[i], float(similarity[i])) for i in best if similarity[i] > 0]
