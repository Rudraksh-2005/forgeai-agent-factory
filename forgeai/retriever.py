from __future__ import annotations

import math
import re
from collections import Counter
from typing import Iterable

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from forgeai.ingest import chunk_corpus
from forgeai.models import Chunk, RetrievalConfig

_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_\-\.]*[a-z0-9]|[a-z0-9]+", re.IGNORECASE)


def tokenize(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text)]


class BM25Index:
    """Lightweight Okapi BM25 index without external dependencies."""

    def __init__(self, corpus_tokens: list[list[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.corpus_tokens = corpus_tokens
        self.n_docs = len(corpus_tokens)
        self.doc_lens = [len(doc) for doc in corpus_tokens]
        self.avg_dl = (sum(self.doc_lens) / self.n_docs) if self.n_docs > 0 else 0.0

        self.tf: list[Counter[str]] = [Counter(doc) for doc in corpus_tokens]
        df: Counter[str] = Counter()
        for doc_tf in self.tf:
            for term in doc_tf:
                df[term] += 1

        self.idf: dict[str, float] = {}
        for term, freq in df.items():
            self.idf[term] = math.log(1.0 + (self.n_docs - freq + 0.5) / (freq + 0.5))

    def score_all(self, query_tokens: list[str]) -> np.ndarray:
        scores = np.zeros(self.n_docs, dtype=float)
        if self.n_docs == 0 or not query_tokens or self.avg_dl == 0:
            return scores

        for term in query_tokens:
            idf = self.idf.get(term)
            if idf is None:
                continue
            for idx, doc_tf in enumerate(self.tf):
                freq = doc_tf.get(term, 0)
                if freq == 0:
                    continue
                dl = self.doc_lens[idx]
                denom = freq + self.k1 * (1.0 - self.b + self.b * (dl / self.avg_dl))
                scores[idx] += idf * ((freq * (self.k1 + 1.0)) / denom)
        return scores


class HybridRetriever:
    """Hybrid BM25 + TF-IDF (word + char_wb) retriever with neighbor expansion."""

    def __init__(self, chunks: list[Chunk], config: RetrievalConfig) -> None:
        self.chunks = chunks
        self.config = config
        self._chunk_lookup: dict[tuple[str, int], Chunk] = {
            (c.doc_name, c.chunk_index): c for c in chunks
        }

        texts = [f"{c.doc_name}\n{c.text}" for c in chunks]
        self._bm25 = BM25Index([tokenize(t) for t in texts])

        if texts:
            self._word_vec = TfidfVectorizer(
                lowercase=True,
                ngram_range=(1, 2),
                sublinear_tf=True,
                token_pattern=r"(?u)\b\w+\b",
            )
            self._word_mat = self._word_vec.fit_transform(texts)

            self._char_vec = TfidfVectorizer(
                lowercase=True,
                analyzer="char_wb",
                ngram_range=(3, 5),
                sublinear_tf=True,
            )
            self._char_mat = self._char_vec.fit_transform(texts)
        else:
            self._word_vec = None
            self._word_mat = None
            self._char_vec = None
            self._char_mat = None

    @classmethod
    def from_folder(cls, folder_path: str, config: RetrievalConfig) -> "HybridRetriever":
        chunks = chunk_corpus(folder_path, config)
        return cls(chunks, config)

    def _score_query(self, query: str) -> np.ndarray:
        n = len(self.chunks)
        if n == 0:
            return np.zeros(0, dtype=float)

        q_tokens = tokenize(query)
        bm25_raw = self._bm25.score_all(q_tokens)
        bm25_max = float(np.max(bm25_raw)) if bm25_raw.size else 0.0
        bm25_norm = bm25_raw / bm25_max if bm25_max > 0 else bm25_raw

        word_sim = cosine_similarity(self._word_vec.transform([query]), self._word_mat).ravel()
        char_sim = cosine_similarity(self._char_vec.transform([query]), self._char_mat).ravel()
        tfidf_comb = 0.65 * word_sim + 0.35 * char_sim
        tfidf_max = float(np.max(tfidf_comb)) if tfidf_comb.size else 0.0
        tfidf_norm = tfidf_comb / tfidf_max if tfidf_max > 0 else tfidf_comb

        # Reciprocal rank fusion bonus keeps multi-signal agreement sharp.
        bm25_ranks = np.argsort(-bm25_raw)
        tfidf_ranks = np.argsort(-tfidf_comb)
        rrf = np.zeros(n, dtype=float)
        for rank, idx in enumerate(bm25_ranks):
            if bm25_raw[idx] > 0:
                rrf[idx] += 1.0 / (25.0 + rank)
        for rank, idx in enumerate(tfidf_ranks):
            if tfidf_comb[idx] > 0:
                rrf[idx] += 1.0 / (25.0 + rank)
        rrf_max = float(np.max(rrf)) if rrf.size else 0.0
        rrf_norm = rrf / rrf_max if rrf_max > 0 else rrf

        w_b = self.config.bm25_weight
        w_t = self.config.tfidf_weight
        total_w = max(1e-6, w_b + w_t)
        w_b /= total_w
        w_t /= total_w

        # Blend absolute similarity so completely irrelevant queries still score near zero.
        abs_gate = np.clip(0.65 * word_sim + 0.35 * (bm25_raw > 0).astype(float) * np.minimum(1.0, bm25_raw / 3.0), 0.0, 1.0)
        has_lexical = (bm25_raw > 0) | (word_sim > 0.02)
        combined = (0.75 * (w_b * bm25_norm + w_t * tfidf_norm) + 0.25 * rrf_norm) * np.where(
            has_lexical, 0.25 + 0.75 * abs_gate, 0.15 * char_sim
        )

        # Light filename match boost if user explicitly mentions a doc name.
        q_lower = query.lower()
        for idx, chunk in enumerate(self.chunks):
            stem = chunk.doc_name.rsplit(".", 1)[0].lower().replace("_", " ").replace("-", " ")
            if stem and (stem in q_lower or chunk.doc_name.lower() in q_lower):
                combined[idx] += 0.12

        return combined

    def retrieve(self, query: str, extra_queries: Iterable[str] | None = None) -> list[tuple[Chunk, float]]:
        if not self.chunks:
            return []

        queries = [query]
        if extra_queries:
            queries.extend(q for q in extra_queries if q and q.strip())

        scores = self._score_query(queries[0])
        for eq in queries[1:]:
            scores = np.maximum(scores, 0.92 * self._score_query(eq))

        ranked_indices = np.argsort(-scores)
        selected: list[tuple[Chunk, float]] = []
        seen_ids: set[str] = set()

        for idx in ranked_indices:
            score = float(scores[idx])
            if score < self.config.min_score_threshold and len(selected) > 0:
                continue
            if score < self.config.min_score_threshold * 0.5 and len(selected) == 0:
                # Keep top-1 only if it has some minimal lexical overlap
                if score <= 0.01:
                    break
            chunk = self.chunks[idx]
            if chunk.chunk_id not in seen_ids:
                selected.append((chunk, round(score, 4)))
                seen_ids.add(chunk.chunk_id)
            if len(selected) >= self.config.top_k:
                break

        if self.config.include_neighbor_chunks and selected:
            expanded: list[tuple[Chunk, float]] = []
            added_ids: set[str] = set()
            for chunk, score in selected:
                for offset in (-1, 0, 1):
                    neighbor = self._chunk_lookup.get((chunk.doc_name, chunk.chunk_index + offset))
                    if neighbor and neighbor.chunk_id not in added_ids:
                        n_score = score if offset == 0 else round(score * 0.85, 4)
                        expanded.append((neighbor, n_score))
                        added_ids.add(neighbor.chunk_id)
            selected = expanded

        # Enforce max_context_chars
        bounded: list[tuple[Chunk, float]] = []
        total_chars = 0
        for chunk, score in selected:
            if total_chars + len(chunk.text) > self.config.max_context_chars and bounded:
                break
            bounded.append((chunk, score))
            total_chars += len(chunk.text)
        return bounded
