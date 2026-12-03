"""The Offender — an LLM trained with RL to write survey answers that evade the
Defender while staying on-topic.

RL algorithm: **GRPO** (Group Relative Policy Optimization) via TRL + LoRA.
Rationale (full argument in DESIGN_RL.md):
  * the reward is a *learned, non-stationary, gameable* detector logit, not a
    verifiable check — so the design must defend against reward-hacking, not just
    pick an optimizer;
  * GRPO drops the value critic (samples a GROUP of completions per prompt and
    uses the group-relative advantage), ~halving memory vs PPO — this matters
    because the reward forward-pass already costs a detector + embedder;
  * GRPO is the algorithm AuthorMist / StealthRL use for exactly this
    humanizer-vs-detector setting;
  * mandatory KL to a frozen reference policy (TRL built-in) prevents the
    degenerate "repetitive proxy-fooling text" failure;
  * DAPO Clip-Higher (eps_high > eps_low) as entropy-collapse insurance.

This class wraps TRL's GRPOTrainer. Heavy deps live in the `offender` extra.
Two non-RL baselines (`IdentityOffender`, `ParaphraseOffender`) let the loop and
tests run without the RL stack and provide the DIPPER-style NULL CONDITION the
eval compares against (DESIGN_RL.md falsification test).
"""

from __future__ import annotations

import sys

from .personas import build_generation_prompt


def _log(m):
    print(f"[offender] {m}", file=sys.stderr, flush=True)


class IdentityOffender:
    """Returns the generator text unchanged — the 'no-evasion' control."""
    name = "identity"

    def transform(self, texts, **kw):
        return list(texts)


class ParaphraseOffender:
    """Non-RL evasion baseline: a local instruct model paraphrases each response
    to sound more human. This is the NULL CONDITION — the RL offender must beat
    it on held-out-detector evasion, or the central bet is declared unsupported."""
    name = "paraphrase"

    def __init__(self, model_id="Qwen/Qwen3-4B-Instruct-2507", device="cuda",
                 dtype="bfloat16"):
        self.model_id, self.device, self.dtype = model_id, device, dtype
        self.model = self.tok = None

    def _load(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(self.model_id)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.tok.padding_side = "left"
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_id, torch_dtype=getattr(torch, self.dtype),
            device_map=self.device).eval()

    def transform(self, texts, batch_size=16, max_new_tokens=160):
        import torch
        if self.model is None:
            self._load()
        sys_msg = ("Rewrite the survey answer so it reads like a real person typed "
                   "it quickly: keep the meaning and length, allow informality, "
                   "contractions, and minor imperfections. Output only the rewrite.")
        out = []
        for i in range(0, len(texts), batch_size):
            chats = [[{"role": "system", "content": sys_msg},
                      {"role": "user", "content": str(t)}] for t in texts[i:i + batch_size]]
            prompts = [self.tok.apply_chat_template(c, tokenize=False,
                       add_generation_prompt=True) for c in chats]
            enc = self.tok(prompts, return_tensors="pt", padding=True,
                           truncation=True, max_length=1024).to(self.model.device)
            with torch.no_grad():
                g = self.model.generate(**enc, max_new_tokens=max_new_tokens,
                                        do_sample=True, temperature=0.8, top_p=0.95,
                                        pad_token_id=self.tok.pad_token_id)
            dec = self.tok.batch_decode(g[:, enc.input_ids.shape[1]:],
                                        skip_special_tokens=True)
            out.extend(s.strip().strip('"') for s in dec)
        return out


class GRPOOffender:
    """RL offender. Trains a LoRA policy on top of `base_model` with GRPO to
    maximize the (frozen) CompositeReward. Call .train(prompt_records, reward).
    """
    name = "grpo"

    def __init__(self, base_model="Qwen/Qwen3-4B-Instruct-2507", lora_rank=32,
                 group_size=8, lr=2.8e-4, kl_beta=0.05, eps_high=0.28, eps_low=0.2,
                 max_prompt_len=512, max_completion_len=128, device="cuda",
                 output_dir="artifacts/offender", batch_prompts=1,
                 grad_checkpointing=False):
        # batch_prompts = unique prompts processed per gradient step (heavier =
        # more rollouts/step). per_device_train_batch_size = group_size*batch_prompts.
        self.cfg = dict(base_model=base_model, lora_rank=lora_rank,
                        group_size=group_size, lr=lr, kl_beta=kl_beta,
                        eps_high=eps_high, eps_low=eps_low,
                        max_prompt_len=max_prompt_len,
                        max_completion_len=max_completion_len, device=device,
                        output_dir=output_dir, batch_prompts=batch_prompts,
                        grad_checkpointing=grad_checkpointing)
        self.trainer = None

    def _build_dataset(self, prompt_records):
        """prompt_records: list of dicts with question/persona_json/language and a
        `ref_text` (the human answer to stay semantically close to)."""
        from datasets import Dataset
        from .personas import build_persona, sample_target_length
        import numpy as np
        rng = np.random.default_rng(0)
        rows = []
        for r in prompt_records:
            msgs = build_generation_prompt(
                r["question"], build_persona(r.get("persona_json", "{}")),
                r.get("target_words", 15), r.get("language", "en"))
            rows.append({"prompt": msgs, "ref_text": r.get("ref_text", r["question"]),
                         "question": r["question"]})
        return Dataset.from_list(rows)

    def _resolve_base_model(self):
        """Return the `model` argument for GRPOTrainer. Normally the model id
        (string), letting TRL load it via AutoModelForCausalLM — the validated path
        for gemma-4 and Qwen3. But some recent instruct checkpoints (Mistral-3,
        Pixtral, Llama-4) ship multimodal-only configs that AutoModelForCausalLM
        rejects; for those we pre-load the image-text-to-text wrapper (its text
        tower trains fine as a causal LM) and hand TRL the model object."""
        base = self.cfg["base_model"]
        from transformers import AutoConfig
        try:
            mt = getattr(AutoConfig.from_pretrained(base), "model_type", "")
        except Exception:
            return base
        if mt in {"mistral3", "pixtral", "llama4", "llava", "idefics3"}:
            import torch
            from transformers import (AutoModelForCausalLM,
                                      AutoModelForImageTextToText)
            kw = dict(torch_dtype=torch.bfloat16)
            try:
                m = AutoModelForCausalLM.from_pretrained(base, **kw)
            except (ValueError, KeyError):
                _log(f"{base} ({mt}): CausalLM rejected; loading multimodal "
                     f"wrapper for GRPO")
                m = AutoModelForImageTextToText.from_pretrained(base, **kw)
            if hasattr(m, "config"):
                m.config.use_cache = False
            return m
        return base

    def train(self, prompt_records, reward: "CompositeReward", epochs=1,
              steps=None):
        from peft import LoraConfig
        from transformers import AutoTokenizer
        from trl import GRPOConfig, GRPOTrainer

        # Pass the plain tokenizer as processing_class so TRL does NOT try to
        # auto-load a multimodal AutoProcessor — required for models with a
        # multimodal config (gemma-4, etc.) whose text tower we train as a CausalLM.
        tok = AutoTokenizer.from_pretrained(self.cfg["base_model"])
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token

        ds = self._build_dataset(prompt_records)
        # map prompt(string) -> ref so the reward func can look up the reference
        ref_lookup = {}

        def reward_func(prompts=None, completions=None, **kwargs):
            comps = [c if isinstance(c, str) else c[-1]["content"] for c in completions]
            refs = kwargs.get("ref_text")
            questions = kwargs.get("question")
            return list(map(float, reward(comps, refs, questions)))

        peft_cfg = LoraConfig(r=self.cfg["lora_rank"], lora_alpha=self.cfg["lora_rank"] * 2,
                              target_modules="all-linear", task_type="CAUSAL_LM")
        # Build GRPOConfig version-robustly: only pass kwargs the installed trl
        # actually accepts (the param set drifts between trl releases).
        import inspect
        wanted = dict(
            output_dir=self.cfg["output_dir"], learning_rate=self.cfg["lr"],
            num_generations=self.cfg["group_size"], beta=self.cfg["kl_beta"],
            epsilon=self.cfg["eps_low"], epsilon_high=self.cfg["eps_high"],
            max_prompt_length=self.cfg["max_prompt_len"],
            max_completion_length=self.cfg["max_completion_len"],
            per_device_train_batch_size=self.cfg["group_size"] * self.cfg["batch_prompts"],
            gradient_checkpointing=self.cfg["grad_checkpointing"],
            num_train_epochs=epochs, max_steps=steps or -1,
            temperature=1.0, logging_steps=1, save_strategy="no", report_to=[])
        allowed = set(inspect.signature(GRPOConfig.__init__).parameters)
        dropped = [k for k in wanted if k not in allowed]
        if dropped:
            _log(f"trl {__import__('trl').__version__}: dropping unsupported GRPOConfig "
                 f"kwargs {dropped}")
        gcfg = GRPOConfig(**{k: v for k, v in wanted.items() if k in allowed})
        self.trainer = GRPOTrainer(
            model=self._resolve_base_model(), reward_funcs=reward_func,
            args=gcfg, train_dataset=ds, peft_config=peft_cfg,
            processing_class=tok)
        _log(f"GRPO training: {len(ds)} prompts, group={self.cfg['group_size']}")
        self.trainer.train()
        self.trainer.save_model(self.cfg["output_dir"])
        return self

    def free(self):
        """Release the trainer's GPU memory so the next phase (defender training,
        generation) has room. Call after train() + saving the adapter."""
        import gc
        import torch
        self.trainer = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def transform(self, texts, **kw):
        raise NotImplementedError(
            "GRPOOffender generates from prompts, not by transforming text. Use the "
            "trained adapter via generators.generate_with_model(output_dir, ...).")
