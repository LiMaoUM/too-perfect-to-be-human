"""R6b: convergent-validity audit of the informativeness judge (DA construct-validity).

The frontier rests on an LLM "informativeness" score. Reviewers ask: does it measure
real content, or just share biases with the offender/other LLM judges? Lacking human
ratings, we test convergent validity against NON-LLM, interpretable specificity
features: if the judge's score tracks content-word density / lexical specificity
INDEPENDENT of length, it is measuring content, not surface fluency or length. We
report corr(judge, feature) and partial corr controlling for length, per-response.
"""
import argparse, glob, json, re
import numpy as np, pandas as pd

STOP = set("the a an and or but of to in on at for with is are was were be been being am "
           "i me my we our you your it its this that these those he she they them his her "
           "do does did done have has had not no yes so as if then than too very just "
           "of off out up down over under again here there what which who when where how".split())


def feats(t):
    s = str(t); toks = re.findall(r"[A-Za-z']+", s.lower()); n = len(toks)
    content = [w for w in toks if w not in STOP and len(w) > 2]
    return {"length": len(s.split()),
            "n_content": len(content),
            "frac_content": len(content) / n if n else 0.0,
            "ttr": len(set(toks)) / n if n else 0.0,           # type-token ratio
            "nums": len(re.findall(r"\d", s)),
            "caps": len(re.findall(r"\b[A-Z][a-z]+", s))}      # capitalized-word proxy for named entities


def pear(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or x.std() == 0 or y.std() == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def partial(x, y, z):  # corr(x,y) controlling for z, via residuals
    x, y, z = map(lambda v: np.asarray(v, float), (x, y, z))
    def resid(a):
        b = np.polyfit(z, a, 1); return a - (b[0] * z + b[1])
    return pear(resid(x), resid(y))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paired", default="data/paired_multi.parquet")
    ap.add_argument("--offender-dir", default="artifacts/coevolve_multi_e4b_k20")
    ap.add_argument("--judge-model", default="google/gemma-4-31B-it")
    ap.add_argument("--n", type=int, default=250)
    ap.add_argument("--out", default="results/R6_judge_validity.json")
    a = ap.parse_args()

    df = pd.read_parquet(a.paired); df = df[df.label.isin(["human", "llm"])]
    human = df[df.label == "human"].sample(min(a.n, (df.label == "human").sum()), random_state=7)
    gen = df[df.label == "llm"].sample(min(a.n, (df.label == "llm").sum()), random_state=9)
    offs = [pd.read_parquet(f) for f in sorted(glob.glob(a.offender_dir + "/offender_r*_responses.parquet"))]
    off = pd.concat(offs).sample(min(a.n, sum(len(o) for o in offs)), random_state=3)
    pool = pd.concat([human[["text", "question"]], gen[["text", "question"]], off[["text", "question"]]],
                     ignore_index=True)

    from redteam.judge import InProcessJudge
    judge = InProcessJudge(model_id=a.judge_model)
    inf = judge.informativeness(pool.question.tolist(), pool.text.tolist())
    F = pd.DataFrame([feats(t) for t in pool.text])
    keep = [i for i, s in enumerate(inf) if s is not None]
    inf = np.array([inf[i] for i in keep]); F = F.iloc[keep].reset_index(drop=True)

    res = {"judge_model": a.judge_model, "n_scored": int(len(inf)), "raw_corr": {}, "partial_corr_controlling_length": {}}
    for col in ["length", "n_content", "frac_content", "ttr", "nums", "caps"]:
        res["raw_corr"][col] = round(pear(inf, F[col]), 3)
        if col != "length":
            res["partial_corr_controlling_length"][col] = round(partial(inf, F[col], F["length"]), 3)
    # headline: does judge track content-specificity independent of length?
    res["verdict_features"] = ("frac_content", "ttr", "caps", "nums")
    json.dump(res, open(a.out, "w"), indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
