"""Unified record schema shared by every component of the framework.

A `Record` is one open-ended survey response (human OR machine) plus the
context needed to (a) regenerate a comparable answer and (b) stratify
evaluation. Keeping one flat schema means the corpus loaders, the generator,
the defender, and the eval harness never special-case a corpus.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

# The label space. `human` = verified pre-LLM human open-end. `llm` = output of
# a frozen generator. `offender` = output of the RL-tuned evader (a special kind
# of llm row, tracked separately so the loop can weight it).
HUMAN = "human"
LLM = "llm"
OFFENDER = "offender"

# Canonical columns every parquet/csv produced here carries.
COLUMNS = [
    "uid",          # stable unique id: f"{corpus}:{response_id}:{item_id}:{source}"
    "text",         # the response text (the only thing a detector sees)
    "label",        # human | llm | offender
    "corpus",       # gesis | srh5 | smartphone
    "item_id",      # which survey question (e.g. srh_probe, Q5.3)
    "question",     # the survey question wording, in its language
    "language",     # en | de | es | ko  (best-effort)
    "source",       # 'human' or the generator/offender model id
    "persona",      # natural-language persona string used for grounding (machine rows) / "" for human
    "persona_json", # the structured demographics the persona was built from (JSON string)
    "n_words",      # word count (filled by features.word_count)
    "split",        # train | test | dev  (assigned by the eval harness)
]


@dataclass
class Record:
    uid: str
    text: str
    label: str
    corpus: str
    item_id: str
    question: str
    language: str = "en"
    source: str = "human"
    persona: str = ""
    persona_json: str = "{}"
    n_words: int = 0
    split: str = ""
    extra: dict = field(default_factory=dict)

    def as_row(self) -> dict:
        d = asdict(self)
        d.pop("extra")
        return d
