"""R7: build a 200-response sample spanning the informativeness range (human /
generator / offender), score each with the gemma-31B informativeness judge
(per-response, saved), and emit a rater-facing file (id, question, response) with
NO scores for independent raters. English only, to keep the rating task clean.
"""
import glob, json, random
import pandas as pd

random.seed(11)
df = pd.read_parquet("data/paired_multi.parquet")
df = df[df.language == "en"]
human = df[df.label == "human"]
gen = df[df.label == "llm"]
offs = pd.concat([pd.read_parquet(f) for f in
                  sorted(glob.glob("artifacts/coevolve_multi_e4b_k20/offender_r*_responses.parquet"))])
offs = offs[offs.language == "en"] if "language" in offs.columns else offs

def take(d, n, src):
    s = d.sample(min(n, len(d)), random_state=11)[["question", "text"]].copy()
    s["source"] = src
    return s

sample = pd.concat([take(human, 70, "human"),
                    take(gen, 70, "generator"),
                    take(offs, 60, "offender")], ignore_index=True)
sample = sample.sample(frac=1, random_state=7).reset_index(drop=True)  # shuffle so source is hidden
sample["id"] = range(len(sample))
print(f"sample n={len(sample)} by source:\n{sample.source.value_counts()}")

# score with the held-out gemma-4-31B informativeness judge, per response
from redteam.judge import InProcessJudge
judge = InProcessJudge(model_id="google/gemma-4-31B-it")
scores = judge.informativeness(sample.question.tolist(), sample.text.tolist())
sample["judge_inf"] = [None if s is None else round(float(s), 4) for s in scores]

sample.to_json("results/judge_val_sample.json", orient="records", indent=1)
# rater-facing: id, question, response only (no source, no judge score)
rater = sample[["id", "question", "text"]].rename(columns={"text": "response"})
rater.to_json("results/judge_val_rater_items.json", orient="records", indent=1)
print("wrote results/judge_val_sample.json (with judge scores) + judge_val_rater_items.json (blind)")
print("judge scored:", sum(s is not None for s in scores), "/", len(scores))
