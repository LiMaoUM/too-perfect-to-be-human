"""R10 (AAAI-27 rebuttal): held-out informativeness score for every item in the
English paired corpus (8,543 human + 3,595 generator), via the local vLLM
gemma-4-31B judge. Writes one score per item, keyed by the item id of the restricted corpus,
so its output stays with that corpus; results/R10_informativeness_summary.csv is the released
per-program, per-item, per-source summary of it.
"""
import argparse, sys, time
import pandas as pd
sys.path.insert(0, "src")
from redteam.judge import VLLMJudge

ap = argparse.ArgumentParser()
ap.add_argument("--paired", default="data/paired_corpus.parquet")
ap.add_argument("--out", default="results/R10_informativeness_all.csv")
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--workers", type=int, default=16)
a = ap.parse_args()
d = pd.read_parquet(a.paired)
if a.limit:
    d = d.sample(a.limit, random_state=0)
j = VLLMJudge(max_workers=a.workers)
t0 = time.time()
scores = []
for i in range(0, len(d), 500):
    chunk = d.iloc[i:i+500]
    scores += j.informativeness(chunk.question.tolist(), chunk.text.tolist())
    print(f"[r10] {i+len(chunk)}/{len(d)} {time.time()-t0:.0f}s", flush=True)
out = pd.DataFrame({"uid": d.uid.values, "label": d.label.values, "source": d.source.values,
                    "corpus": d.corpus.values, "item_id": d.item_id.values,
                    "n_words": d.n_words.values, "judge_inf": scores})
out.to_csv(a.out, index=False)
print("missing", out.judge_inf.isna().sum(), "rate", len(d)/(time.time()-t0), "items/s")
print(out.groupby("label").judge_inf.describe())
