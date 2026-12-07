"""Split policy wording into clauses with stable IDs, by rules (not fixed-size chunks).

Citations must point at a real clause ("4.1 Note", "9.5", "Annexure A List I #23"), so the
splitter follows the document's own numbering:
  * Sections "1." to "12." must appear in order, and a number that directly continues a
    numbered list ("6. Hysterectomy" then "7. All internal ... tumours") is a list item, not
    a section. That is how "7. EXCLUSIONS" is told apart from item 7 of the 6.2 list.
  * Clauses "4.1", "4.1.1", "9.5" must belong to the current section, so "4.12%." in a
    sentence is not a clause.
  * A "Note:" line starts its own clause "<parent> Note" (e.g. the proportionate deduction
    rule is "4.1 Note").
  * Annexure A: every numbered non-payable item becomes its own clause
    ("Annexure A List II #3"). Parsing stops at Annexure B (addresses, day-care lists).
  * Page headers/footers ("Page 8 of 31", "UIN: ...", the policy name line) are dropped.
The parsed clauses are derived from the insurer's document, so they are written to
data/private/ (git-ignored), never committed.
"""
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

SECTION = re.compile(r"^(\d{1,2})\.\s+(\S.*)$")                 # "4. COVERAGE"
CLAUSE = re.compile(r"^(\d{1,2}(?:\.\d{1,2}){1,2})\.?(?:\s+(\S.*))?$")  # "4.1. Title", "9.5", "7.1 Title"
LIST_HEAD = re.compile(r"^List\s+(I{1,3}|IV)\b\s*[–-]?\s*(.*)$")
NOISE = re.compile(r"^(Page \d+ of \d+|UIN:.*|AROGYA SANJEEVANI POLICY,.*|S|No|Item)$")


@dataclass
class Clause:
    id: str
    title: str
    text: str


def split_clauses(text: str) -> list[Clause]:
    clauses: list[Clause] = []
    section, cur_id, in_annex, annex_list, item_no = 0, None, False, None, None
    last_list_no, last_list_line = None, -99  # last numbered list item and where it was

    def start(cid: str, title: str) -> None:
        nonlocal cur_id
        cur_id = cid
        clauses.append(Clause(cid, title.strip(), ""))

    def add(line: str) -> None:
        if clauses:
            c = clauses[-1]
            c.text = f"{c.text} {line}".strip() if c.text else line

    for n, raw in enumerate(text.splitlines()):
        line = raw.strip()
        if not line or NOISE.match(line):
            continue
        if re.match(r"^Annexure[-\s]?B\b", line):
            break                                     # stop: ombudsman addresses, day-care lists
        if re.match(r"^Annexure[-\s]?A\b", line):
            in_annex = True
            continue
        if in_annex:
            m = LIST_HEAD.match(line)
            if m:
                annex_list, item_no = m.group(1), None
                start(f"Annexure A List {annex_list}", m.group(2) or f"List {annex_list}")
                continue
            if annex_list and re.fullmatch(r"\d{1,3}", line):
                item_no = line
                start(f"Annexure A List {annex_list} #{item_no}", "")
                continue
            if clauses and not clauses[-1].title and item_no:
                clauses[-1].title = line              # the item name is its title
            add(line)
            continue

        sec = SECTION.match(line)
        continues_list = (last_list_no is not None and sec is not None
                          and int(sec.group(1)) == last_list_no + 1 and n - last_list_line <= 3)
        if sec and int(sec.group(1)) == section + 1 and not continues_list:
            section = int(sec.group(1))
            last_list_no = None
            start(str(section), sec.group(2))
            add(sec.group(2))
            continue
        m = CLAUSE.match(line)
        if m and int(m.group(1).split(".")[0]) == section:
            start(m.group(1), m.group(2) or "")
            if m.group(2):
                add(m.group(2))
            continue
        if sec:                                       # numbered line that is a list item
            last_list_no, last_list_line = int(sec.group(1)), n
        if line.rstrip(":").lower() == "note" and cur_id:
            parts = cur_id.split(" ")[0].split(".")
            parent = ".".join(parts[:-1]) if len(parts) >= 3 else ".".join(parts)
            start(f"{parent} Note", "Note")
            continue
        if clauses and not clauses[-1].title:
            clauses[-1].title = line                  # "9.5" on its own line, title on the next
        add(line)
    return [c for c in clauses if c.text]


def save_clauses(clauses: list[Clause], path: Path, source: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"source": source, "clauses": [asdict(c) for c in clauses]},
                               indent=2, ensure_ascii=False), encoding="utf-8")


def load_clauses(path: Path) -> list[Clause]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return [Clause(**c) for c in data["clauses"]]
