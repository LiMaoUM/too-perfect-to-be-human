"""Turn a row's structured demographics into (a) a natural-language persona and
(b) a grounded generation prompt.

Design rationale: the user wants the generator to ground answers vividly using
*all available survey context*, not just the bare question. We therefore feed
the model the respondent's real demographics (age, country, education, health,
employment, etc.) and the actual question wording, and ask it to answer in
first person AS that person. This mirrors the "silicon sampling" setup
(Argyle et al. 2023) — with the documented caveat that persona conditioning
degrades for under-represented subgroups (Hu & Collier, ACL 2024), so the
persona is grounding, not a fidelity guarantee.

Length control is first-class: the prompt asks for a length matched to real
short survey open-ends (the premise check showed naive sims run ~15x longer
than humans, which would make any benchmark length-confounded). The target
length is sampled per call from the empirical human distribution.
"""

from __future__ import annotations

import json

_LABELS = {
    "country": "from {v}", "age": "{v} years old", "sex": "{v}",
    "education": "with {v}", "employment": "currently {v}",
    "married": None, "has_children": None,
    "self_rated_health": "who rates their health as {v}",
    "self_rated_health_1to5": None, "race_ethnicity": "who identifies as {v}",
    "nationality": None, "source": None, "diabetes": None, "hypertension": None,
}


def build_persona(persona_json: str) -> str:
    """A compact natural-language description, e.g.
    'a 35-year-old female from Germany with higher education, currently retired,
    who rates their health as fair. They have diabetes.'"""
    d = json.loads(persona_json) if persona_json else {}
    head = []
    for key in ("age", "sex", "country", "education", "employment",
                "race_ethnicity", "self_rated_health"):
        v = d.get(key)
        if not v or str(v).strip() in ("", "—"):
            continue
        tmpl = _LABELS.get(key)
        if tmpl:
            head.append(tmpl.format(v=str(v).strip()))
    desc = "a survey respondent who is " + ", ".join(head) if head else "a survey respondent"

    tail = []
    if d.get("married") == "yes":
        tail.append("married")
    if d.get("has_children") == "yes":
        tail.append("has children")
    conds = [c for c in ("diabetes", "hypertension") if d.get(c) == "yes"]
    if conds:
        tail.append("has " + " and ".join(conds))
    if tail:
        desc += "; " + ", ".join(tail)
    return desc


def build_generation_prompt(question: str, persona: str, target_words: int,
                            language: str = "en", style: str = "vanilla") -> list[dict]:
    """Chat messages for a local instruct model. Returns [system, user].

    `style` selects the adversary's strategy (used by the R3 prompt-only
    large-model adversary):
      * "vanilla"   — naive contaminator: answer naturally and specifically
                      (the default generator-pool behaviour).
      * "satisfice" — evasion by effort-matching: write like a rushed, low-effort
                      human (terse, casual, often lowercase, minimal punctuation).
      * "corner"    — the dangerous corner: try to look like a low-effort human
                      AND still be specific/informative (the strongest adversary).
    """
    lang_name = {"en": "English", "de": "German", "es": "Spanish", "ko": "Korean"}.get(
        language, "English")
    if style == "satisfice":
        system = (
            "You are role-playing a real participant rushing through an online survey "
            "just to get the payment. Answer AS the person described, in the first "
            "person. Write like someone who can't be bothered: very short, casual, "
            "often lowercase, little or no punctuation, vague, sometimes a sentence "
            "fragment — the way a tired, distracted person types a quick answer. Put "
            "in as little effort as possible while still answering. Do NOT mention "
            "being an AI, do not restate the question, no labels or quotes. Output "
            "only the answer text.")
        user = (
            f"You are {persona}.\n\nSurvey question: {question}\n\n"
            f"Answer in {lang_name}, in about {target_words} words or fewer. Be as "
            f"low-effort and human-looking as possible.")
    elif style == "corner":
        system = (
            "You are role-playing a real participant filling out an online survey. "
            "Answer AS the person described, first person. Make your answer read like "
            "a real, busy human typed it fast — casual, plain, maybe lowercase or "
            "slightly imperfect — but ALSO make it genuinely specific and informative: "
            "name a concrete reason, detail, or example, not a generic platitude. "
            "Sound human and lazy on the surface, yet actually say something. Do NOT "
            "mention being an AI, do not restate the question, no labels or quotes. "
            "Output only the answer text.")
        user = (
            f"You are {persona}.\n\nSurvey question: {question}\n\n"
            f"Answer in {lang_name}, in roughly {target_words} words. Keep it human "
            f"and casual but specific and informative.")
    else:
        system = (
            "You are role-playing a real participant filling out an online survey. "
            "Answer the open-ended question truthfully and naturally AS the person "
            "described, in the first person. Write the way an ordinary person types a "
            "quick survey answer: plain, specific, sometimes informal or incomplete. "
            "Do NOT mention that you are an AI, do not restate the question, do not add "
            "labels, quotation marks, or commentary. Output only the answer text.")
        user = (
            f"You are {persona}.\n\n"
            f"Survey question: {question}\n\n"
            f"Write your answer in {lang_name}, in roughly {target_words} words "
            f"(a short survey response — do not pad it). Answer only as yourself.")
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def sample_target_length(rng, human_word_counts) -> int:
    """Sample a target length from the empirical human distribution so generated
    text is length-matched to real survey open-ends (avoids the length confound)."""
    import numpy as np
    wc = np.asarray(human_word_counts)
    wc = wc[(wc >= 2) & (wc <= 120)]
    if len(wc) == 0:
        return 15
    return int(max(3, rng.choice(wc)))
