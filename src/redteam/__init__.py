"""Adversarial red-team framework for detecting LLM-generated survey open-ends.

Three components:
  * Generators (generators.py)  — frozen local open-weight model pool (diversity).
  * Offender   (offender.py)    — single RL-tuned evader (GRPO + LoRA).
  * Defender   (defender.py)    — iteratively hardened detector.
Tied together by the alternating loop (loop.py) and scored by eval.py.

Everything runs locally; no survey text leaves the host.
"""
__all__ = ["schema", "corpora", "personas", "generators", "defender",
           "reward", "offender", "loop", "eval", "features", "metrics"]
