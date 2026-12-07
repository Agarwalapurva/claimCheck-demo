"""Citation enforcement: a quote from the policy counts only if it is really there.

A citation passes only when
  1. the clause ID exists in the parsed wording, and
  2. the quote's WORDS AND NUMBERS appear, in the same order, inside THAT clause. Case,
     punctuation, spacing and hyphen styles are ignored ("Rs.5000/-, per day" and
     "Rs.5000/- per day." are the same quote); any changed, added or reordered word or
     digit fails, and matches must fall on word boundaries ("500" is not in "5000"), and
  3. the quote is long enough to mean something (>= MIN_WORDS words; "the" is not a citation),
     unless it is the WHOLE clause (an Annexure item such as "GLOVES" is one word).
Otherwise the report must say NOT_FOUND instead of showing the citation. This is the
same rule as for numbers: the system never invents what the source does not say.
"""
import re
from dataclasses import dataclass

from claimcheck.clauses import Clause

MIN_WORDS = 3
NOT_FOUND = "Not found in policy wording"
_SAME = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"',
                       "–": "-", "—": "-", " ": " "})


def normalise(text: str) -> str:
    """Lower-case words and numbers separated by single spaces; punctuation dropped.
    '10,000' -> '10000' and '4.1' stays '4.1' (separators inside numbers); '2%' keeps its %."""
    t = text.translate(_SAME).lower()
    t = re.sub(r"(?<=\d),(?=\d)", "", t)              # 10,000 -> 10000
    t = re.sub(r"(?<!\d)\.|\.(?!\d)", " ", t)          # dots that are not decimal points
    t = re.sub(r"[^a-z0-9%.]+", " ", t)                # every other symbol (incl. any hyphen) -> space
    return re.sub(r"\s+", " ", t).strip()


def _contains(haystack: str, needle: str) -> bool:
    """Whole-token match: ' 500 ' is not inside ' 5000 '."""
    return f" {needle} " in f" {haystack} "


@dataclass
class CitationCheck:
    ok: bool
    clause_id: str
    quote: str
    reason: str          # why it failed ("" when ok)

    @property
    def display(self) -> str:
        return f'cl. {self.clause_id}: "{self.quote}"' if self.ok else NOT_FOUND


def check_citation(clauses: dict[str, Clause] | list[Clause], clause_id: str, quote: str) -> CitationCheck:
    by_id = clauses if isinstance(clauses, dict) else {c.id: c for c in clauses}
    clause = by_id.get(clause_id)
    if clause is None:
        return CitationCheck(False, clause_id, quote, f"no clause {clause_id!r} in the wording")
    q = normalise(quote)
    whole = q in (normalise(clause.text), normalise(clause.title))
    if len(q.split()) < MIN_WORDS and not whole:
        return CitationCheck(False, clause_id, quote, f"quote shorter than {MIN_WORDS} words")
    if not q or not _contains(normalise(f"{clause.title} {clause.text}"), q):
        return CitationCheck(False, clause_id, quote, f"quote does not appear in clause {clause_id}")
    return CitationCheck(True, clause_id, quote, "")
