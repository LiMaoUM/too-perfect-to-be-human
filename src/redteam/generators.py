"""Local LLM generation — the Generators pool.

Privacy: everything runs on the host with transformers; no text is sent to any
API. Models are loaded one at a time onto a free GPU and released, so the
~12k-prompt x N-model job fits in memory.

The pool is the *diversity set* (>=5 open-weight families) used to (a) build the
Round-0 LLM negatives and (b) provide held-out generators for leave-one-
generator-out transfer evaluation. It is distinct from the single RL Offender.

vLLM would be faster but is not installed against this torch build; transformers
batched generation is the portable fallback and is fine at this scale.
"""

from __future__ import annotations

import gc
import sys

import numpy as np
import pandas as pd

from .features import word_count
from .personas import build_generation_prompt, build_persona, sample_target_length
from .schema import LLM, Record


def _log(m):
    print(f"[gen] {m}", file=sys.stderr, flush=True)


def _load_causal_lm(model_id, dtype, device):
    """Load a generative model robustly. Recent instruct checkpoints (Gemma-3/4,
    Mistral-3, Llama-4) ship multimodal configs that AutoModelForCausalLM rejects;
    fall back to the image-text-to-text wrapper, which still does text-only
    generation through the same .generate() API. trust_remote_code covers custom
    architectures (e.g. MiniMax auto_map); eager attention dodges the external
    fp8/mxfp4 kernel-fetch path that errors on some quantized checkpoints."""
    import torch
    from transformers import AutoModelForCausalLM
    kw = dict(torch_dtype=getattr(torch, dtype), device_map=device,
              trust_remote_code=True)
    try:
        return AutoModelForCausalLM.from_pretrained(model_id, **kw).eval()
    except Exception as e:  # noqa: BLE001
        _log(f"{model_id}: CausalLM load failed ({type(e).__name__}: {e}); "
             f"trying multimodal wrapper")
        from transformers import AutoModelForImageTextToText
        return AutoModelForImageTextToText.from_pretrained(model_id, **kw).eval()


def generate_with_model(model_id: str, prompts_df: pd.DataFrame,
                        human_word_counts, seed: int = 0, batch_size: int = 16,
                        max_new_tokens: int = 200, device: str = "cuda",
                        dtype: str = "bfloat16", adapter_path: str | None = None,
                        source_name: str | None = None, label: str = LLM) -> list[Record]:
    """Generate one machine response per row in prompts_df using `model_id`.

    prompts_df must carry: uid, question, persona_json, item_id, corpus,
    language. Returns Records labelled `label` with source=source_name or model_id.
    If `adapter_path` is given, a PEFT/LoRA adapter is loaded on top of model_id
    (used to generate from the trained Offender)."""
    import torch
    from transformers import AutoTokenizer

    rng = np.random.default_rng(seed)
    _log(f"loading {model_id}" + (f" + adapter {adapter_path}" if adapter_path else ""))
    tok_src = adapter_path or model_id
    tok = AutoTokenizer.from_pretrained(tok_src)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"  # required for batched decoder generation
    model = _load_causal_lm(model_id, dtype, device)
    if adapter_path:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter_path).eval()

    rows = prompts_df.to_dict("records")
    if not rows:
        return []
    # sample a target length per row from the empirical human distribution
    targets = [sample_target_length(rng, human_word_counts) for _ in rows]
    chats = [build_generation_prompt(r["question"], build_persona(r["persona_json"]),
                                     t, r.get("language", "en"))
             for r, t in zip(rows, targets)]
    texts = [_apply_template(tok, c) for c in chats]

    out_recs = []
    short_model = source_name or model_id.split("/")[-1]
    for start in range(0, len(texts), batch_size):
        batch_txt = texts[start:start + batch_size]
        enc = tok(batch_txt, return_tensors="pt", padding=True, truncation=True,
                  max_length=2048).to(model.device)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=True,
                                 temperature=0.9, top_p=0.95,
                                 pad_token_id=tok.pad_token_id)
        new = gen[:, enc.input_ids.shape[1]:]
        decoded = tok.batch_decode(new, skip_special_tokens=True)
        for r, t, ans in zip(rows[start:start + batch_size], targets[start:start + batch_size],
                             decoded):
            ans = _postprocess(ans)
            if not ans:
                continue
            rid = str(r.get("uid", "")).split(":")[1] if ":" in str(r.get("uid", "")) else "na"
            pj = r.get("persona_json", "{}")
            out_recs.append(Record(
                uid=f"{r['corpus']}:{rid}:{r['item_id']}:{short_model}",
                text=ans, label=label, corpus=r["corpus"], item_id=r["item_id"],
                question=r["question"], language=r.get("language", "en"),
                source=short_model, persona=build_persona(pj),
                persona_json=pj, n_words=word_count(ans)))
        if start % (batch_size * 10) == 0:
            _log(f"{short_model}: {min(start + batch_size, len(texts))}/{len(texts)}")

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    _log(f"{short_model}: produced {len(out_recs)} responses")
    return out_recs


def _apply_template(tok, chat):
    """Chat-template a conversation, disabling reasoning where the model supports
    it (Qwen3 `enable_thinking`, gpt-oss/harmony `reasoning_effort`)."""
    for kw in ({"enable_thinking": False}, {"reasoning_effort": "low"}, {}):
        try:
            return tok.apply_chat_template(chat, tokenize=False,
                                           add_generation_prompt=True, **kw)
        except (TypeError, ValueError):
            continue
    return tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)


import re as _re

_THINK = _re.compile(r"<think>.*?</think>", _re.DOTALL | _re.IGNORECASE)


def _postprocess(text: str) -> str:
    # 1) strip Qwen3-style reasoning blocks
    text = _THINK.sub("", text)
    # 2) strip gpt-oss / harmony reasoning channel: keep only the final channel
    low = text.lower()
    for marker in ("assistantfinal", "<|channel|>final<|message|>", "final<|message|>"):
        idx = low.rfind(marker)
        if idx != -1:
            text = text[idx + len(marker):]
            low = text.lower()
    # an unterminated analysis channel (truncated before 'final') is unusable
    if text.strip().lower().startswith("analysis"):
        return ""
    text = text.strip()
    for pre in ("Answer:", "Response:", "My answer:", "assistant"):
        if text.lower().startswith(pre.lower()):
            text = text[len(pre):].strip()
    if len(text) >= 2 and text[0] in "\"'" and text[-1] in "\"'":
        text = text[1:-1].strip()
    bad = ("as an ai", "i'm an ai", "i am an ai", "language model")
    if any(b in text.lower() for b in bad):
        return ""
    return text
