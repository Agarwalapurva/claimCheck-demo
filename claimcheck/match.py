"""Step 4: decide, for each bill line, whether insurance will pay for it.

We compare each line's description against IRDAI's 146 non-payable items using two
kinds of search, because each one catches what the other misses:

  * BM25 (keyword search). Tokens are words PLUS 3-letter chunks of each word
    ("gloves" -> glo, lov, ove, ves), so small typos and OCR errors still overlap.
  * Embeddings (meaning search). "Face covering" and "mask" share no letters but
    mean the same thing; a small embedding model places them close together.

The two ranked lists are merged with Reciprocal Rank Fusion (RRF): an item ranked
high by either method rises to the top. The top few fused candidates are then
RERANKED with precise similarity scores, and the best one is accepted only if its
score clears a threshold from configs/matching.yaml (tuned with
scripts/evaluate_matching.py). RRF alone can't say "no match"; the threshold can.
"""
import csv
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, Sequence

import yaml

from claimcheck.schemas import ItemCategory, PayableStatus

ROOT = Path(__file__).resolve().parent.parent
# Words that appear on almost every bill line and carry no meaning for matching
# (including bill abbreviations of "charges" and packaging words like "sterile").
STOPWORDS = {"charges", "charge", "chrgs", "chrg", "chgs", "chg", "fee", "fees",
             "and", "of", "the", "for", "with", "per", "pkt", "pcs", "pc", "nos", "no", "x",
             "etc", "any", "type", "other", "than", "sterile", "disposable", "disposables"}


# ---------------------------------------------------------------- text helpers

def words(text: str) -> list[str]:
    toks = re.findall(r"[a-z]+", text.lower())
    return [t for t in toks if t not in STOPWORDS and len(t) > 1]


def trigrams(word: str) -> list[str]:
    padded = f"#{word}#"
    return [padded[i:i + 3] for i in range(len(padded) - 2)]


def skeleton(word: str) -> str:
    """First letter + consonants: 'surcharges' -> 'srchrgs'. Bills abbreviate like this
    ('SRCHRG', 'CHRGS'), and simple typos ('Lozneges') usually keep the consonant order."""
    return word[0] + "".join(c for c in word[1:] if c not in "aeiou")


def tokens(text: str) -> list[str]:
    """Words + their character trigrams + trigrams of their consonant skeletons."""
    out = []
    for w in words(text):
        out.append(w)
        out.extend(trigrams(w))
        out.extend("~" + g for g in trigrams(skeleton(w)))
    return out


def _grams(text: str, use_skeleton: bool) -> Counter:
    return Counter(g for w in words(text) for g in trigrams(skeleton(w) if use_skeleton else w))


def lexical_similarity(query: str, candidate: str) -> float:
    """How well two phrases match letter-wise, 0..1.

    Coverage is checked in BOTH directions and the smaller value wins, so
    'Nursing Charges' does NOT match 'Special Nursing Charges' (the candidate's word
    'special' is not covered). Computed on plain words and on consonant skeletons;
    the better of the two is used.
    """
    best = 0.0
    for use_skeleton in (False, True):
        q, c = _grams(query, use_skeleton), _grams(candidate, use_skeleton)
        if not q or not c:
            continue
        overlap = sum((q & c).values())
        best = max(best, min(overlap / sum(q.values()), overlap / sum(c.values())))
    return best


# ---------------------------------------------------------------- BM25

class BM25:
    """Okapi BM25, the classic search-engine ranking formula, written out in full."""

    def __init__(self, docs: Sequence[list[str]], k1: float = 1.5, b: float = 0.75):
        self.docs, self.k1, self.b = docs, k1, b
        self.avg_len = sum(len(d) for d in docs) / max(len(docs), 1)
        df = Counter(t for d in docs for t in set(d))
        n = len(docs)
        # Rare tokens get a high weight, tokens found everywhere get a low one
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.tf = [Counter(d) for d in docs]

    def scores(self, query: list[str]) -> list[float]:
        out = []
        for tf, doc in zip(self.tf, self.docs):
            s = 0.0
            for t in query:
                if t in tf:
                    f = tf[t]
                    s += self.idf[t] * f * (self.k1 + 1) / (
                        f + self.k1 * (1 - self.b + self.b * len(doc) / self.avg_len))
            out.append(s)
        return out


# ---------------------------------------------------------------- embeddings

class Embedder(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]: ...


class FastEmbedder:
    """Small local embedding model (no API calls, no GPU). Downloaded once on first use.

    Texts are embedded in small batches: a batch is padded to its longest text and attention
    memory grows with batch x length^2, so fastembed's default (256) can ask for ~3 GB at once
    and crash on a busy machine or in a memory-limited container. Measured in the worker
    container (283 policy clauses, up to ~500 words): batch 32 peaks at 1.9 GB and starts in
    117 s; batch 8 peaks at 0.95 GB and starts in 75 s (less padding). Vectors are the same."""

    BATCH_SIZE = 8

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5"):
        import os
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")  # harmless Windows warning
        from fastembed import TextEmbedding
        self.model = TextEmbedding(model_name=model_name)

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [list(map(float, v)) for v in self.model.embed(texts, batch_size=self.BATCH_SIZE)]


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


# ---------------------------------------------------------------- the matcher

@dataclass
class RefItem:
    canonical: str
    irdai_list: str
    reason: str


@dataclass
class MatchResult:
    status: PayableStatus
    reference_item: str | None
    reason: str
    lexical: float = 0.0   # letter-level similarity with the chosen candidate (0..1)
    semantic: float = 0.0  # best embedding cosine similarity (0..1)
    candidate: str | None = None  # best candidate even when rejected (for debugging)


def load_config(path: Path = ROOT / "configs" / "matching.yaml") -> dict:
    return yaml.safe_load(path.read_text())


def load_limited_cover(path: Path = ROOT / "data" / "reference" / "arogya_sanjeevani_limits.yaml") -> dict:
    """IRDAI list items that the policy still covers up to a cap, because a specific benefit
    clause overrides Annexure A. Returns {canonical_item: reason}. Today: road ambulance."""
    amb = (yaml.safe_load(path.read_text()) or {}).get("ambulance")
    if not amb:
        return {}
    return {amb["reference_item"]: f"Road ambulance: covered up to a limit per hospitalisation "
                                   f"(policy cl. {amb['clause']} overrides List I)"}


class Matcher:
    def __init__(self, reference_csv: Path, embedder: Embedder | None = None,
                 config: dict | None = None, limited_cover: dict | None = None):
        cfg = config or load_config()
        self.limited_cover = load_limited_cover() if limited_cover is None else limited_cover
        self.lexical_threshold = cfg["lexical_threshold"]
        self.semantic_threshold = cfg["semantic_threshold"]
        self.rrf_k = cfg.get("rrf_k", 60)
        self.top_k = cfg.get("top_k", 10)
        self.rerank_top = cfg.get("rerank_top", 5)

        # One searchable "document" per name: the canonical name and every alias
        self.doc_text, self.doc_item = [], []
        with Path(reference_csv).open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                item = RefItem(r["canonical_item"], r["irdai_list"], r["reason"])
                for name in [r["canonical_item"], *filter(None, r["aliases"].split("|"))]:
                    self.doc_text.append(name)
                    self.doc_item.append(item)
        self.bm25 = BM25([tokens(t) for t in self.doc_text])
        self.embedder = embedder
        self.doc_vecs = embedder.embed(self.doc_text) if embedder else None

    def _rank(self, scores: list[float]) -> list[int]:
        return sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[: self.top_k]

    def match(self, description: str, category: ItemCategory | str) -> MatchResult:
        if ItemCategory(category) == ItemCategory.ROOM:
            return MatchResult(PayableStatus.SUBJECT_TO_LIMIT, None,
                               "Room rent: payable up to the policy's daily room limit")
        if ItemCategory(category) == ItemCategory.ICU:
            return MatchResult(PayableStatus.SUBJECT_TO_LIMIT, None,
                               "ICU charges: payable up to the policy's daily ICU limit")

        # 1) two independent rankings
        bm25_rank = self._rank(self.bm25.scores(tokens(description)))
        sem_scores = None
        rankings = [bm25_rank]
        if self.embedder:
            qv = self.embedder.embed([description])[0]
            sem_scores = [cosine(qv, dv) for dv in self.doc_vecs]
            rankings.append(self._rank(sem_scores))

        # 2) Reciprocal Rank Fusion: score = sum over rankings of 1 / (k + rank)
        fused: Counter = Counter()
        for ranking in rankings:
            for rank, doc in enumerate(ranking, start=1):
                fused[doc] += 1 / (self.rrf_k + rank)
        # 3) rerank the top fused candidates with the precise scores, keep the best
        scored = []
        for doc, _ in fused.most_common(self.rerank_top):
            lex = lexical_similarity(description, self.doc_text[doc])
            sem = sem_scores[doc] if sem_scores else 0.0
            scored.append((max(lex, sem), lex, sem, doc))
        _, lexical, semantic, best = max(scored)

        # 4) absolute yes/no decision on that candidate
        item = self.doc_item[best]
        if lexical >= self.lexical_threshold or semantic >= self.semantic_threshold:
            if item.canonical in self.limited_cover:  # e.g. road ambulance: capped, not rejected
                return MatchResult(PayableStatus.SUBJECT_TO_LIMIT, item.canonical,
                                   self.limited_cover[item.canonical], lexical, semantic, item.canonical)
            return MatchResult(PayableStatus.NON_PAYABLE, item.canonical, item.reason,
                               lexical, semantic, item.canonical)
        return MatchResult(PayableStatus.PAYABLE, None, "Not on IRDAI non-payable lists",
                           lexical, semantic, item.canonical)
