# Too Perfect to Be Human

Code and aggregate results for the AAAI-27 paper *Too Perfect to Be Human:
Detecting LLM Contamination in Survey Open-Ends Depends on Respondent Satisficing* (Mao Li,
University of Michigan).

The paper asks whether a survey researcher can tell an LLM-written open-ended answer from a human one
when answers are short. A red-team framework trains an *offender* (a small instruction model tuned by
reinforcement learning to evade detection) against a *defender* (a detector retrained after each
round), and a held-out judge rates the informativeness of every answer. The detector's signal is
largely respondent effort, read off surface features; an adaptive offender evades by satisficing,
and evasion lowers informativeness.

## Layout

```
src/redteam/          the framework: corpora, generators, offender (GRPO + LoRA), defender, reward, judges, metrics
scripts/pipeline/     the experiment pipeline in order: corpus, generation, defender, offender, co-evolution, metrics, frontier
scripts/analysis/     the robustness and rebuttal analyses (r1a to r12): corner, joint operating points, register,
                      fairness, multi-trajectory frontier, large prompted models, judge validity, retrieval,
                      curvature, public prompts, per-program transfer, filter composition
scripts/figures/      the paper's four figures (the framework figure needs icon images that are not included)
configs/              generator pool and framework settings (the reward weights behind the paper are withheld)
results/              aggregate results behind the paper's numbers (JSON and CSV; see results/README.md)
tests/                smoke test
```

## What is released and what is not

Released: the framework code, the aggregate statistics, the judge
prompts (in `src/redteam/judge.py`) and the figure code. Withheld, as the paper says: the human
survey answers (access-restricted), the generator pool's answers (each was written from one
respondent's survey record), the trained offender adapters, the offender's generations, and the
exact reward weights of the guard terms (`--gamma`, `--delta`, `--zeta` are placeholders in
`scripts/pipeline/r2_coevolve.sh`).

## Running

The project is managed with `uv` (Python 3.12). The CPU steps run with `uv sync`; generation,
offender training and defender training need the `gen`, `offender` and `defender` extras and local
GPUs. All models run locally; no text is sent to any API. The human corpus is needed to rerun the
pipeline from the start; the analyses in `scripts/analysis/` that use only the released results run
as they are.

```bash
uv sync
uv run scripts/analysis/r1c_partial.py         # example: recompute the length-partial correlation from results/
```

## Citation

See `CITATION.cff`.
