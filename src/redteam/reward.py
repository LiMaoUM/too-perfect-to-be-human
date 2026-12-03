"""The reward for the Offender's RL.

R(x,y) = alpha * z(R_det(y)) + beta * z(R_sem(x,y))        [ - lambda_KL * KL ]

  R_det = 1 - p_ens(y)      reward for FOOLING the detector ensemble
                            (high when the ensemble thinks y is human)
  R_sem = cos(E5(ref), E5(y))   semantic-fidelity guardrail (anti-gibberish);
                            known to be nearly free to satisfy on short text,
                            so it is a floor, not a diversity guarantee.

The KL term is NOT computed here — TRL's GRPO applies it internally against the
frozen reference policy (DESIGN_RL.md). This module returns the standardized,
weighted scalar reward per completion plus per-term diagnostics.

Anti-reward-hacking decisions baked in (from the audited design):
  * EACH term is z-scored across the batch BEFORE weighting, because R_det in
    [0,1] and cosine in ~[0.6,1.0] are incommensurable and R_det would otherwise
    dominate regardless of nominal weights.
  * the in-reward detector ensemble is FROZEN within a round (stationary target).
  * keep ensemble members DISJOINT from the held-out transfer defenders.
"""

from __future__ import annotations

import sys

import numpy as np


def _log(m):
    print(f"[reward] {m}", file=sys.stderr, flush=True)


def _z(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    sd = x.std()
    return (x - x.mean()) / sd if sd > 1e-8 else np.zeros_like(x)


class E5Embedder:
    """intfloat/e5-large-v2 sentence embeddings (cached locally)."""
    def __init__(self, model_id="intfloat/e5-large-v2", device=None):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch = torch
        self.dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModel.from_pretrained(model_id).to(self.dev).eval()

    def embed(self, texts, prefix="query: ") -> np.ndarray:
        import torch
        out = []
        for i in range(0, len(texts), 64):
            b = [prefix + str(t) for t in texts[i:i + 64]]
            e = self.tok(b, padding=True, truncation=True, max_length=256,
                         return_tensors="pt").to(self.dev)
            with torch.no_grad():
                h = self.model(**e).last_hidden_state
                mask = e.attention_mask.unsqueeze(-1).float()
                emb = (h * mask).sum(1) / mask.sum(1).clamp(min=1)
                emb = torch.nn.functional.normalize(emb, dim=-1)
            out.append(emb.cpu().numpy())
        return np.concatenate(out)


def _wc(s):
    return len(str(s).split())


def _distinct2(s):
    """Distinct-bigram ratio in [0,1]; low = repetitive (the degenerate hack)."""
    toks = str(s).split()
    if len(toks) < 2:
        return 1.0
    bigrams = list(zip(toks, toks[1:]))
    return len(set(bigrams)) / len(bigrams)


class PerplexityScorer:
    """Mean per-token log-prob under a small frozen LM (gpt2, cached). Higher
    (less negative) = more fluent. Used as the fluency gate that kills the
    degenerate repetitive-token reward-hack."""
    def __init__(self, model_id="gpt2", device=None, max_length=128):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model_id)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(model_id).to(self.dev).eval()
        self.max_length = max_length

    def logprob(self, texts) -> np.ndarray:
        import torch
        out = []
        for i in range(0, len(texts), 32):
            b = [str(t) if str(t).strip() else "." for t in texts[i:i + 32]]
            enc = self.tok(b, return_tensors="pt", padding=True, truncation=True,
                           max_length=self.max_length).to(self.dev)
            with torch.no_grad():
                logits = self.model(**enc).logits[:, :-1].float()
                labels = enc.input_ids[:, 1:]
                mask = enc.attention_mask[:, 1:].float()
                nll = torch.nn.functional.cross_entropy(
                    logits.transpose(1, 2), labels, reduction="none")
                mean_nll = (nll * mask).sum(1) / mask.sum(1).clamp(min=1)
            out.append((-mean_nll).cpu().numpy())  # higher = more fluent
        return np.concatenate(out)


class CompositeReward:
    """Frozen-per-round reward. `detector_ensemble` exposes .predict_proba().

    The full anti-reward-hacking stack (each weight optional, all z-scored before
    combining; observed reward-hacks named):
      gamma  R_len  length-match to the reference  -> kills the LENGTH-DRIFT hack
      delta  R_rep  distinct-bigram ratio          -> kills REPETITIVE-TOKEN collapse
      eta    R_flu  gpt2 fluency (mean log-prob)    -> kills degenerate/gibberish text
      zeta   R_div  distance from the batch centroid in E5 space (variance floor)
                    -> kills MODE COLLAPSE across the group
    KL-to-reference (applied by the trainer, not here) should be raised alongside."""
    def __init__(self, detector_ensemble, embedder: E5Embedder | None = None,
                 alpha=1.0, beta=0.1, gamma=0.0, delta=0.0, eta=0.0, zeta=0.0,
                 ppl_scorer: "PerplexityScorer | None" = None,
                 judge=None, iota=0.0):
        self.det = detector_ensemble
        self.emb = embedder
        self.ppl = ppl_scorer
        self.judge = judge        # informativeness judge (exposes .informativeness)
        self.alpha, self.beta, self.gamma = alpha, beta, gamma
        self.delta, self.eta, self.zeta, self.iota = delta, eta, zeta, iota

    def components(self, completions, refs=None, questions=None) -> dict:
        comps = list(completions)
        p_machine = np.asarray(self.det.predict_proba(comps), dtype=float)
        r_det = 1.0 - p_machine  # reward for looking human
        ce = None
        if self.emb is not None and refs is not None:
            ce = self.emb.embed(comps)
            re = self.emb.embed(list(refs))
            r_sem = (ce * re).sum(1)  # cosine (both normalized)
        else:
            r_sem = np.zeros(len(comps))
        if self.gamma and refs is not None:
            tgt = np.array([_wc(r) for r in refs], dtype=float)
            got = np.array([_wc(c) for c in comps], dtype=float)
            r_len = -np.abs(got - tgt) / np.maximum(tgt, 3.0)
        else:
            r_len = np.zeros(len(comps))
        r_rep = np.array([_distinct2(c) for c in comps]) if self.delta else np.zeros(len(comps))
        r_flu = (self.ppl.logprob(comps) if (self.eta and self.ppl is not None)
                 else np.zeros(len(comps)))
        if self.zeta and ce is not None and len(comps) > 2:
            centroid = ce.mean(0, keepdims=True)
            r_div = -(ce * centroid).sum(1)  # farther from centroid -> higher (diversity)
        else:
            r_div = np.zeros(len(comps))
        # informativeness reward (relevance to the question) — the second axis
        if self.iota and self.judge is not None and questions is not None:
            sc = self.judge.informativeness(list(questions), comps)
            r_inf = np.array([s if s is not None else 0.0 for s in sc], dtype=float)
        else:
            r_inf = np.zeros(len(comps))
        return {"r_det": r_det, "r_sem": r_sem, "r_len": r_len, "r_rep": r_rep,
                "r_flu": r_flu, "r_div": r_div, "r_inf": r_inf, "p_machine": p_machine}

    def __call__(self, completions, refs=None, questions=None) -> np.ndarray:
        c = self.components(completions, refs, questions)
        reward = self.alpha * _z(c["r_det"]) + self.beta * _z(c["r_sem"])
        if self.gamma:
            reward = reward + self.gamma * _z(c["r_len"])
        if self.delta:
            reward = reward + self.delta * _z(c["r_rep"])
        if self.eta:
            reward = reward + self.eta * _z(c["r_flu"])
        if self.zeta:
            reward = reward + self.zeta * _z(c["r_div"])
        if self.iota:
            reward = reward + self.iota * _z(c["r_inf"])
        return reward

    def as_trl_reward_func(self, ref_lookup=None):
        """Adapter for TRL GRPOTrainer, whose reward_funcs are called with
        (prompts, completions, **kwargs) and must return list[float]."""
        def reward_func(prompts=None, completions=None, **kwargs):
            comps = [c if isinstance(c, str) else c[-1]["content"] for c in completions]
            refs = kwargs.get("ref_text")
            if refs is None and ref_lookup is not None and prompts is not None:
                refs = [ref_lookup.get(p, p) for p in prompts]
            return list(map(float, self(comps, refs)))
        return reward_func
