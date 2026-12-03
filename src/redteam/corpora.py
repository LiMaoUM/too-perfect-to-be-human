"""Load the three human open-end corpora into the unified Record schema.

All three are PRE-LLM (GESIS 2014/2017 fielding, smartphone Feb-2022, SRH5
compiled 2024 from pre-LLM studies) → the human label is clean. Nothing here
calls a network or an API; everything stays on the host.

Run via scripts/pipeline/01_build_corpus.py.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .features import word_count
from .schema import HUMAN, Record

# ---- code → label maps (best-effort; raw codes retained in persona_json) ----

GESIS_COUNTRY = {1: ("Germany", "de"), 2: ("United Kingdom", "en"),
                 3: ("United States", "en"), 4: ("Spain", "es"), 5: ("Mexico", "es")}
GESIS_SEX = {1: "male", 2: "female"}
GESIS_WORK = {1: "working full-time", 2: "working part-time", 3: "unemployed",
              4: "not in the labour force", 5: "retired"}
SRH_SOURCE_LANG = {"DE": "de", "ES": "es", "GB": "en", "MX": "es",
                   "H-EN": "en", "H-SP": "es", "K-EN": "en", "K-KR": "ko"}

# Survey question wordings. GESIS SRH/SLE probes follow the standard cognitive
# pretesting wording; smartphone wordings are paraphrased from the questionnaire
# PDF. These ground the generator — refine against codebooks before publication.
QUESTIONS = {
    "srh_probe": "You rated your health as '{srh}'. Please say a bit about why you "
                 "describe your health that way.",
    "sle_probe": "You said you expect to live to about {sle}. What makes you say that?",
    "Q2.2": "Please briefly describe the main duties and tasks of your current job.",
    "Q3.4": "How has the coronavirus pandemic affected your work?",
    "Q3.5": "How has the coronavirus pandemic affected the people you work with?",
    "Q5.3": "How do you feel about how much you are paid for your work?",
    "Q5.6": "Some people say success comes from hard work, others from luck. "
            "What are your thoughts?",
    "Q7.7": "What advice would you give to someone in your line of work?",
}
SMARTPHONE_ITEMS = ["Q2.2.x", "Q3.4.x", "Q3.5.x", "Q5.3.x", "Q5.6.x", "Q7.7"]


def _clean(s) -> str:
    s = str(s).strip()
    # strip the voice-dictation prefix used in the smartphone study, keep the text
    for pre in ("Voice:", '"Voice:', "Text:"):
        if s.startswith(pre):
            s = s[len(pre):].strip().lstrip('"')
    return s


def _valid(s: str) -> bool:
    s = s.strip().lower()
    return s not in ("", "nan", "na", "n/a", "none", "-", "--", ".") and len(s) > 1


def load_gesis(base: Path) -> list[Record]:
    recs = []
    files = [("GESIS DATA W PROBING (6.16.2017).csv", "gesis"),
             ("SCA DATA W PROBING (6.16.2017).csv", "gesis_sca")]
    for fname, corpus in files:
        fp = base / "SLE" / fname
        if not fp.exists():
            continue
        df = pd.read_csv(fp, encoding="cp1252", encoding_errors="replace", low_memory=False)
        for _, r in df.iterrows():
            country, lang = GESIS_COUNTRY.get(r.get("country"), ("", "en"))
            demo = {
                "country": country, "age": _num(r.get("age")),
                "sex": GESIS_SEX.get(r.get("sex"), ""),
                "education": "higher education" if r.get("educ_high") == 1 else "no higher education",
                "employment": GESIS_WORK.get(r.get("work"), ""),
                "has_children": _yn(r.get("havechild")), "married": _yn(r.get("married")),
                "diabetes": _yn(r.get("diabetes")), "hypertension": _yn(r.get("hypertension")),
                "self_rated_health_1to5": _num(r.get("srh5")),
            }
            for item, col, qfill in [("srh_probe", "srh_probe", {"srh": _srh_word(r.get("srh5"))}),
                                     ("sle_probe", "sle_probe", {"sle": r.get("sle")})]:
                txt = _clean(r.get(col, ""))
                if not _valid(txt):
                    continue
                q = QUESTIONS[item].format(**{k: (v if v not in (None, "") else "—")
                                              for k, v in qfill.items()})
                rid = r.get("respid", _)
                recs.append(Record(
                    uid=f"{corpus}:{rid}:{item}:human", text=txt, label=HUMAN, corpus=corpus,
                    item_id=item, question=q, language=lang, source="human",
                    persona_json=json.dumps(demo), n_words=word_count(txt)))
    return recs


def load_srh5(base: Path) -> list[Record]:
    fp = base / "SRH" / "SRH5_(11.5.24).xlsx"
    if not fp.exists():
        return []
    df = pd.ExcelFile(fp).parse("Sheet1")
    recs = []
    for i, r in df.iterrows():
        lang = SRH_SOURCE_LANG.get(str(r.get("RACEETHNAT")), "en")
        # prefer English translation when the original is non-English
        txt = _clean(r.get("PROBE_TRANSLATION") if lang != "en"
                     and _valid(_clean(r.get("PROBE_TRANSLATION", ""))) else r.get("SRH_PROBE", ""))
        if not _valid(txt):
            continue
        demo = {"source": r.get("SOURCE"), "nationality": r.get("RACEETHNAT"),
                "age": _num(r.get("AGE")), "sex": {"F": "female", "M": "male"}.get(r.get("SEX"), ""),
                "education": "higher education" if r.get("EDU") == 1 else "no higher education",
                "self_rated_health": r.get("SRH_5")}
        q = QUESTIONS["srh_probe"].format(srh=str(r.get("SRH_5", "—")).lower())
        recs.append(Record(
            uid=f"srh5:{i}:srh_probe:human", text=txt, label=HUMAN, corpus="srh5",
            item_id="srh_probe", question=q,
            language="en",  # text is English (original or translation)
            source="human", persona_json=json.dumps(demo), n_words=word_count(txt)))
    return recs


def load_smartphone(base: Path) -> list[Record]:
    fp = base / "smartphone" / "smartphone.csv"
    if not fp.exists():
        return []
    df = pd.read_csv(fp, encoding="utf-8", encoding_errors="replace", low_memory=False)
    recs = []
    for i, r in df.iterrows():
        demo = {"country": "United States", "age": _num(r.get("S1_screener")),
                "education": r.get("S8_screener"), "race_ethnicity": r.get("S11_screener")}
        for col in SMARTPHONE_ITEMS:
            if col not in df.columns:
                continue
            item = col.replace(".x", "")
            txt = _clean(r.get(col, ""))
            if not _valid(txt):
                continue
            recs.append(Record(
                uid=f"smartphone:{i}:{item}:human", text=txt, label=HUMAN, corpus="smartphone",
                item_id=item, question=QUESTIONS.get(item, item), language="en",
                source="human", persona_json=json.dumps(demo), n_words=word_count(txt)))
    return recs


def load_all(base: Path, languages: set[str] | None = None) -> pd.DataFrame:
    recs = load_gesis(base) + load_srh5(base) + load_smartphone(base)
    df = pd.DataFrame([r.as_row() for r in recs])
    if languages:
        df = df[df["language"].isin(languages)].reset_index(drop=True)
    return df


# ---- small helpers ----
def _num(v):
    try:
        f = float(v)
        return int(f) if f == int(f) else f
    except (TypeError, ValueError):
        return ""


def _yn(v):
    return "yes" if v in (1, 1.0, "1") else ("no" if v in (0, 0.0, "0") else "")


def _srh_word(v):
    return {1: "very good", 2: "good", 3: "fair", 4: "poor", 5: "very poor"}.get(
        _num(v), "—")
