"""Cheap stylometric / lexical features for the in-domain Tier-1 baseline.

All features are computable on CPU in microseconds per response. They are
deliberately simple: the Tier-1 question is "does ANY separable signal exist
in this data", not "what is the best detector".
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

WORD_RE = re.compile(r"[A-Za-z']+")
SENT_RE = re.compile(r"[.!?]+")
VOWEL_GROUP_RE = re.compile(r"[aeiouy]+")

FIRST_PERSON = {"i", "me", "my", "mine", "myself", "we", "us", "our", "ours"}
SECOND_PERSON = {"you", "your", "yours", "yourself"}
# Small built-in stopword list (no NLTK download needed).
STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "if", "of", "to", "in", "on", "at",
    "for", "with", "as", "by", "from", "is", "are", "was", "were", "be",
    "been", "being", "it", "its", "this", "that", "these", "those", "they",
    "them", "their", "he", "she", "his", "her", "not", "no", "do", "does",
    "did", "have", "has", "had", "will", "would", "can", "could", "should",
    "there", "what", "which", "who", "when", "how", "all", "some", "more",
    "most", "very", "just", "than", "then", "so", "because",
}
HEDGES = {
    "maybe", "perhaps", "probably", "kinda", "sorta", "guess", "think",
    "feel", "like", "really", "honestly", "actually", "idk", "dunno",
}


def _syllables(word: str) -> int:
    return max(1, len(VOWEL_GROUP_RE.findall(word.lower())))


def _mattr(tokens: list[str], window: int = 25) -> float:
    """Moving-average type-token ratio; falls back to plain TTR for short texts."""
    if not tokens:
        return 0.0
    if len(tokens) <= window:
        return len(set(tokens)) / len(tokens)
    ratios = [
        len(set(tokens[i : i + window])) / window
        for i in range(len(tokens) - window + 1)
    ]
    return float(np.mean(ratios))


def extract_features(text: str) -> dict[str, float]:
    text = str(text)
    chars = max(1, len(text))
    words = WORD_RE.findall(text)
    words_lower = [w.lower() for w in words]
    n_words = max(1, len(words))

    sentences = [s for s in SENT_RE.split(text) if s.strip()]
    n_sents = max(1, len(sentences))
    sent_lens = [len(WORD_RE.findall(s)) for s in sentences] or [0]

    syll_per_word = float(np.mean([_syllables(w) for w in words])) if words else 0.0
    words_per_sent = n_words / n_sents
    flesch = 206.835 - 1.015 * words_per_sent - 84.6 * syll_per_word

    alpha_chars = [c for c in text if c.isalpha()]
    n_alpha = max(1, len(alpha_chars))

    return {
        "log_n_words": float(np.log1p(len(words))),
        "log_n_chars": float(np.log1p(len(text))),
        "mean_word_len": float(np.mean([len(w) for w in words])) if words else 0.0,
        "ttr": len(set(words_lower)) / n_words,
        "mattr25": _mattr(words_lower),
        "mean_sent_len": float(np.mean(sent_lens)),
        "sd_sent_len": float(np.std(sent_lens)),
        "n_sents": float(len(sentences)),
        "comma_per_word": text.count(",") / n_words,
        "period_per_word": text.count(".") / n_words,
        "exclaim_q_per_word": (text.count("!") + text.count("?")) / n_words,
        "semicolon_colon_per_word": (text.count(";") + text.count(":")) / n_words,
        "punct_density": sum(text.count(c) for c in ",.;:!?\"'()-") / chars,
        "upper_ratio": sum(c.isupper() for c in text) / n_alpha,
        "starts_capital": float(text.strip()[:1].isupper()) if text.strip() else 0.0,
        "ends_terminal_punct": float(text.rstrip()[-1:] in ".!?") if text.strip() else 0.0,
        "digit_ratio": sum(c.isdigit() for c in text) / chars,
        "first_person_rate": sum(w in FIRST_PERSON for w in words_lower) / n_words,
        "second_person_rate": sum(w in SECOND_PERSON for w in words_lower) / n_words,
        "stopword_rate": sum(w in STOPWORDS for w in words_lower) / n_words,
        "hedge_rate": sum(w in HEDGES for w in words_lower) / n_words,
        "contraction_rate": sum("'" in w for w in words) / n_words,
        "flesch_reading_ease": float(np.clip(flesch, -100, 130)),
        "syllables_per_word": syll_per_word,
        "double_space_count": float(text.count("  ")),
    }


def feature_frame(texts: pd.Series) -> pd.DataFrame:
    rows = [extract_features(t) for t in texts]
    return pd.DataFrame(rows, index=texts.index)


def word_count(text: str) -> int:
    return len(WORD_RE.findall(str(text)))
