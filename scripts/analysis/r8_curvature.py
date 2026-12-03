"""R8: zero-shot curvature/perplexity detectors (Fast-DetectGPT, Binoculars) on the
short-survey register, against the adaptive offender. Closes the 'you only tested an
encoder ensemble + retrieval' scope gap. We report each detector on human-vs-generator
(sanity: can it separate human from vanilla LLM at all on short text?) and human-vs-
offender (the test). English subset, for fairness to English-centric scorers.

Binoculars (Hans et al.): B = logPPL_obs(x) / X-PPL(obs,perf). Lower => machine.
Fast-DetectGPT (Bao et al., analytic/sampling-free): d = (logp(x) - E[logp]) / sd[logp]
  per-position under the reference model's own conditional. Higher => machine.
"""
import argparse, glob, json
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paired", default="data/paired_multi.parquet")
    ap.add_argument("--offender-dir", default="artifacts/coevolve_multi_e4b_k20")
    ap.add_argument("--obs", default="meta-llama/Llama-3.2-1B-Instruct")
    ap.add_argument("--perf", default="meta-llama/Llama-3.2-3B-Instruct")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--out", default="results/R8_curvature.json")
    a = ap.parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dev = "cuda"
    tok = AutoTokenizer.from_pretrained(a.obs)
    obs = AutoModelForCausalLM.from_pretrained(a.obs, torch_dtype=torch.bfloat16, device_map=dev).eval()
    perf = AutoModelForCausalLM.from_pretrained(a.perf, torch_dtype=torch.bfloat16, device_map=dev).eval()

    @torch.no_grad()
    def scores(text):
        ids = tok(str(text), return_tensors="pt", truncation=True, max_length=256).input_ids.to(dev)
        if ids.shape[1] < 3:
            return None
        lo = obs(ids).logits[0, :-1].float()          # observer logits over positions
        lp = perf(ids).logits[0, :-1].float()         # performer logits
        tgt = ids[0, 1:]
        log_obs = torch.log_softmax(lo, -1)
        # observer cross-entropy on actual tokens (log-perplexity)
        ce_obs = -log_obs[range(len(tgt)), tgt]        # per-token NLL under observer
        logppl = ce_obs.mean().item()
        # Binoculars cross-perplexity: E_{perf}[-log p_obs]
        p_perf = torch.softmax(lp, -1)
        xppl = (-(p_perf * log_obs).sum(-1)).mean().item()
        binoc = logppl / xppl if xppl > 0 else float("nan")   # lower => machine
        # Fast-DetectGPT analytic (reference = observer): d = (sum logp - sum mu)/sqrt(sum var)
        logp = log_obs[range(len(tgt)), tgt]                  # log p(x_i|x_<i)
        p_obs = torch.softmax(lo, -1)
        mu = (p_obs * log_obs).sum(-1)                        # expected log-prob
        var = (p_obs * (log_obs ** 2)).sum(-1) - mu ** 2
        d = (logp.sum() - mu.sum()) / (var.sum().clamp_min(1e-6).sqrt())
        return {"neg_binoc": -binoc, "fastdet": float(d)}     # higher => machine for both

    df = pd.read_parquet(a.paired); df = df[df.language == "en"]
    human = df[df.label == "human"].sample(min(a.n, (df.label=="human").sum()), random_state=7)
    gen = df[df.label == "llm"].sample(min(a.n, (df.label=="llm").sum()), random_state=9)
    offs = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(a.offender_dir+"/offender_r*_responses.parquet"))])
    offs = offs[offs.language == "en"].sample(min(a.n, len(offs[offs.language=="en"])), random_state=3)

    def collect(d):
        out = [scores(t) for t in d.text]
        return [s for s in out if s is not None]
    H, G, O = collect(human), collect(gen), collect(offs)

    def metric(key, pos):
        sh = np.array([x[key] for x in H]); sp = np.array([x[key] for x in pos])
        y = np.r_[np.zeros(len(sh)), np.ones(len(sp))]; s = np.r_[sh, sp]
        thr = np.quantile(sh, 0.99)
        return {"auroc": round(float(roc_auc_score(y, s)), 4),
                "tpr_at_1fpr": round(float((sp >= thr).mean()), 4)}
    res = {}
    for det in ("neg_binoc", "fastdet"):
        name = {"neg_binoc": "Binoculars", "fastdet": "Fast-DetectGPT"}[det]
        res[name] = {"vs_generators_sanity": metric(det, G), "vs_offender": metric(det, O)}
    res["models"] = {"observer": a.obs, "performer": a.perf}
    res["n"] = {"human": len(H), "generator": len(G), "offender": len(O)}
    json.dump(res, open(a.out, "w"), indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
