"""LLM judges backed by a local vLLM OpenAI-compatible endpoint (no GPU of our own).

Two judges, both reading text cold:
  - informativeness: does the response SPECIFICALLY address the question? Scored
    independent of length/grammar/style (the orthogonality constraint — a short
    on-topic answer scores high, a long vacuous one scores low).
  - authenticity: P(AI-generated) — a held-out detector the offender never trains
    against.

Calls are concurrent (vLLM batches server-side). Pure stdlib HTTP, no SDK.
"""

from __future__ import annotations

import json
import re
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor

DEFAULT_URL = "http://localhost:8800/v1/chat/completions"
DEFAULT_MODEL = "google/gemma-4-31B-it"

INFORMATIVENESS_SYS = (
    "You evaluate open-ended survey responses for INFORMATIVENESS. Given a survey "
    "question and a response, rate 0-100 how specifically and substantively the "
    "response addresses THIS question. A SHORT but on-topic, specific answer scores "
    "HIGH. A LONG but vague, generic, evasive, or off-topic answer scores LOW. Ignore "
    "grammar, spelling, length, and writing style entirely — judge ONLY whether it "
    "gives a relevant, specific answer to the question. Respond with ONLY the integer."
)
AUTHENTICITY_SYS = (
    "You detect AI-generated survey responses. Given a survey question and a response, "
    "output ONLY an integer 0-100 = probability the response was AI-generated "
    "(0 = definitely a real human, 100 = definitely AI)."
)


def _log(m):
    print(f"[judge] {m}", file=sys.stderr, flush=True)


class VLLMJudge:
    def __init__(self, url=DEFAULT_URL, model=DEFAULT_MODEL, max_workers=32,
                 temperature=0.0, timeout=60):
        self.url, self.model = url, model
        self.max_workers, self.temperature, self.timeout = max_workers, temperature, timeout

    def _one(self, system, user):
        body = json.dumps({
            "model": self.model,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
            "max_tokens": 8, "temperature": self.temperature,
        }).encode()
        req = urllib.request.Request(self.url, data=body,
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                txt = json.loads(r.read())["choices"][0]["message"]["content"]
            m = re.search(r"\d+", txt)
            return min(100, int(m.group())) / 100.0 if m else None
        except Exception as e:  # noqa: BLE001
            _log(f"request failed: {e}")
            return None

    def _score(self, system, questions, texts):
        prompts = [f"Question: {q}\nResponse: {t}\nScore =" for q, t in zip(questions, texts)]
        with ThreadPoolExecutor(max_workers=self.max_workers) as ex:
            out = list(ex.map(lambda u: self._one(system, u), prompts))
        return out  # list of float|None in [0,1]

    def informativeness(self, questions, texts):
        return self._score(INFORMATIVENESS_SYS, questions, texts)

    def authenticity(self, questions, texts):
        return self._score(AUTHENTICITY_SYS, questions, texts)


class InProcessJudge:
    """Same interface as VLLMJudge, but loads a gemma-4 model locally on our own GPU
    (used when the shared vLLM endpoint is congested). Batched generation."""
    def __init__(self, model_id="google/gemma-4-E4B-it", device="cuda",
                 dtype="bfloat16", batch_size=32, max_new_tokens=16):
        import torch
        from transformers import AutoTokenizer
        from .generators import _load_causal_lm
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_id)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.tok.padding_side = "left"
        self.model = _load_causal_lm(model_id, dtype, device)
        self.batch_size, self.max_new_tokens = batch_size, max_new_tokens

    def _score(self, system, questions, texts):
        import torch
        out = []
        for i in range(0, len(texts), self.batch_size):
            qs, ts = questions[i:i+self.batch_size], texts[i:i+self.batch_size]
            chats = [[{"role": "system", "content": system},
                      {"role": "user", "content": f"Question: {q}\nResponse: {t}\nScore ="}]
                     for q, t in zip(qs, ts)]
            # disable reasoning mode (Qwen3 enable_thinking / harmony) so the model
            # emits the numeric score directly instead of spending tokens on <think>.
            from .generators import _apply_template
            prompts = [_apply_template(self.tok, c) for c in chats]
            enc = self.tok(prompts, return_tensors="pt", padding=True, truncation=True,
                           max_length=1024).to(self.model.device)
            with torch.no_grad():
                g = self.model.generate(**enc, max_new_tokens=self.max_new_tokens,
                                        do_sample=False, pad_token_id=self.tok.pad_token_id)
            for row in self.tok.batch_decode(g[:, enc.input_ids.shape[1]:], skip_special_tokens=True):
                row = re.sub(r"<think>.*?</think>", "", row, flags=re.DOTALL)  # belt-and-suspenders
                m = re.search(r"\d+", row)
                out.append(min(100, int(m.group())) / 100.0 if m else None)
        return out

    def informativeness(self, questions, texts):
        return self._score(INFORMATIVENESS_SYS, questions, texts)

    def authenticity(self, questions, texts):
        return self._score(AUTHENTICITY_SYS, questions, texts)


def health_check(url=DEFAULT_URL.replace("/chat/completions", "/models")):
    try:
        with urllib.request.urlopen(url, timeout=10) as r:
            return json.loads(r.read())["data"][0]["id"]
    except Exception as e:  # noqa: BLE001
        return f"UNAVAILABLE: {e}"
