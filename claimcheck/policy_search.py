"""Find the policy clause behind a deduction: hybrid search over the clauses.

Same method as the line-item matcher, reused rather than rewritten:
  BM25 over word / char-trigram / consonant-skeleton tokens (exact words and typos)
  + embedding cosine (meaning: "face covering" vs "mask")
  -> Reciprocal Rank Fusion: score = sum over rankings of 1 / (k + rank)
Optional, chosen by measurement (scripts/evaluate_rag.py, dev questions only):
  reranker      a cross-encoder reads the question and each top candidate TOGETHER and
                re-orders them (better at "the limit" vs "the definition")
  title_weight  repeat clause titles so a title like "Co-payment" counts more
The searcher only ranks; claimcheck/citations.py decides whether a quote is genuine.
"""
from collections import Counter
from dataclasses import dataclass
from typing import Protocol

from claimcheck.clauses import Clause
from claimcheck.match import BM25, Embedder, cosine, tokens


class Reranker(Protocol):
    def score(self, query: str, docs: list[str]) -> list[float]: ...


class FastReranker:
    """Cross-encoder via fastembed (ONNX, ~80 MB, downloads on first use)."""

    def __init__(self, model_name: str = "Xenova/ms-marco-MiniLM-L-6-v2"):
        from fastembed.rerank.cross_encoder import TextCrossEncoder
        self.model = TextCrossEncoder(model_name)

    def score(self, query: str, docs: list[str]) -> list[float]:
        return [float(x) for x in self.model.rerank(query, docs)]


@dataclass
class Hit:
    clause: Clause
    score: float                 # fused RRF score (higher = better)
    bm25_rank: int | None = None
    semantic_rank: int | None = None


class ClauseSearcher:
    def __init__(self, clauses: list[Clause], embedder: Embedder | None = None,
                 rrf_k: int = 60, top_k: int = 20, reranker: Reranker | None = None,
                 rerank_top: int = 10, title_weight: int = 1):
        self.clauses, self.embedder, self.rrf_k, self.top_k = clauses, embedder, rrf_k, top_k
        self.reranker, self.rerank_top = reranker, rerank_top
        self.docs = [" ".join([c.id] + [c.title] * title_weight + [c.text]) for c in clauses]
        self.bm25 = BM25([tokens(d) for d in self.docs])
        self.vecs = embedder.embed(self.docs) if embedder else None

    def _ranking(self, scores: list[float]) -> list[int]:
        return sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[: self.top_k]

    def search(self, query: str, k: int = 5) -> list[Hit]:
        rankings = {"bm25": self._ranking(self.bm25.scores(tokens(query)))}
        if self.embedder:
            q = self.embedder.embed([query])[0]
            rankings["semantic"] = self._ranking([cosine(q, v) for v in self.vecs])
        fused: Counter = Counter()
        for ranking in rankings.values():
            for rank, doc in enumerate(ranking, start=1):
                fused[doc] += 1 / (self.rrf_k + rank)
        order = [doc for doc, _ in fused.most_common(max(k, self.rerank_top))]
        if self.reranker:  # re-order the best fused candidates by reading query + clause together
            head = order[: self.rerank_top]
            scores = self.reranker.score(query, [self.docs[d] for d in head])
            order = [d for _, d in sorted(zip(scores, head), key=lambda x: -x[0])] + order[self.rerank_top:]
        hits = []
        for doc in order[:k]:
            score = fused[doc]
            ranks = {name: (r.index(doc) + 1 if doc in r else None) for name, r in rankings.items()}
            hits.append(Hit(self.clauses[doc], score, ranks.get("bm25"), ranks.get("semantic")))
        return hits
