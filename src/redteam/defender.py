"""The Defender — a detector that scores P(text is machine-generated).

Two backends behind one interface so the loop can swap without churn:

  - StylometricDefender / TfidfDefender : cheap, CPU, retrains in seconds. Used
    as fast in-reward proxies and as always-available baselines. (Reused from the
    premise-check Tier-1.)
  - TransformerDefender : DeBERTa-v3-base or RoBERTa-base fine-tune. The Round-0
    bake-off (DESIGN_RL.md, Open Question #5) picks the backbone empirically.

The reward for the Offender uses an *ensemble* of held-in defenders, while >=2
defenders are held out for transfer evaluation — so the Offender cannot simply
overfit one proxy (RADAR/StealthRL recipe).

All `predict_proba`-style methods return P(machine) in [0,1], higher = more
machine-like, regardless of backend.
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler

from .features import feature_frame


def _log(m):
    print(f"[defender] {m}", file=sys.stderr, flush=True)


def _binary_labels(labels) -> np.ndarray:
    # human -> 0, anything machine (llm/offender) -> 1
    return np.array([0 if x == "human" else 1 for x in labels], dtype=int)


class StylometricDefender:
    name = "stylometric"

    def __init__(self):
        self.pipe = Pipeline([
            ("scale", StandardScaler()),
            ("lr", LogisticRegression(max_iter=5000, class_weight="balanced")),
        ])

    def fit(self, texts, labels):
        self.pipe.fit(feature_frame(pd.Series(list(texts))).to_numpy(), _binary_labels(labels))
        return self

    def predict_proba(self, texts) -> np.ndarray:
        return self.pipe.predict_proba(feature_frame(pd.Series(list(texts))).to_numpy())[:, 1]


class TfidfDefender:
    name = "tfidf"

    def __init__(self):
        self.pipe = Pipeline([
            ("tfidf", FeatureUnion([
                ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
                ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2,
                                         sublinear_tf=True, max_features=50000)),
            ])),
            ("lr", LogisticRegression(max_iter=5000, class_weight="balanced")),
        ])

    def fit(self, texts, labels):
        self.pipe.fit(list(map(str, texts)), _binary_labels(labels))
        return self

    def predict_proba(self, texts) -> np.ndarray:
        return self.pipe.predict_proba(list(map(str, texts)))[:, 1]


class TransformerDefender:
    """DeBERTa/RoBERTa fine-tune. Needs the `defender` extra (torch/transformers)."""
    def __init__(self, backbone="microsoft/deberta-v3-base", max_length=256,
                 epochs=3, lr=2e-5, batch_size=16, device=None):
        self.backbone = backbone
        self.name = "tf-" + backbone.split("/")[-1]
        self.max_length, self.epochs, self.lr, self.batch_size = max_length, epochs, lr, batch_size
        self.device = device
        self.model = self.tok = None

    def fit(self, texts, labels):
        import torch
        from torch.utils.data import DataLoader, Dataset
        from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                                  get_linear_schedule_with_warmup)

        dev = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(self.backbone)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.backbone, num_labels=2).to(dev)
        y = _binary_labels(labels)

        class DS(Dataset):
            def __init__(s, t, y, tok, ml):
                s.t, s.y, s.tok, s.ml = list(map(str, t)), y, tok, ml
            def __len__(s): return len(s.t)
            def __getitem__(s, i):
                e = s.tok(s.t[i], truncation=True, max_length=s.ml, padding="max_length",
                          return_tensors="pt")
                return {k: v.squeeze(0) for k, v in e.items()}, int(s.y[i])

        def collate(b):
            xs = {k: torch.stack([x[0][k] for x in b]) for k in b[0][0]}
            return xs, torch.tensor([x[1] for x in b])

        dl = DataLoader(DS(texts, y, self.tok, self.max_length), batch_size=self.batch_size,
                        shuffle=True, collate_fn=collate)
        opt = torch.optim.AdamW(self.model.parameters(), lr=self.lr)
        sched = get_linear_schedule_with_warmup(opt, 0, len(dl) * self.epochs)
        self.model.train()
        for ep in range(self.epochs):
            tot = 0.0
            for xs, yy in dl:
                xs = {k: v.to(dev) for k, v in xs.items()}
                out = self.model(**xs, labels=yy.to(dev))
                out.loss.backward()
                opt.step(); sched.step(); opt.zero_grad()
                tot += out.loss.item()
            _log(f"{self.name} epoch {ep+1}/{self.epochs} loss={tot/len(dl):.4f}")
        self.model.eval()
        return self

    def predict_proba(self, texts) -> np.ndarray:
        import torch
        dev = next(self.model.parameters()).device
        out = []
        for i in range(0, len(texts), 64):
            b = [str(x) for x in list(texts)[i:i + 64]]
            e = self.tok(b, truncation=True, max_length=self.max_length, padding=True,
                         return_tensors="pt").to(dev)
            with torch.no_grad():
                p = torch.softmax(self.model(**e).logits, -1)[:, 1]
            out.append(p.cpu().numpy())
        return np.concatenate(out)


class DefenderEnsemble:
    """Weighted average of member defenders' P(machine). Used as the in-reward
    proxy; keep its members DISJOINT from the held-out transfer defenders."""
    def __init__(self, members, weights=None):
        self.members = members
        self.weights = np.array(weights if weights is not None
                                else [1.0] * len(members), dtype=float)
        self.weights /= self.weights.sum()

    def predict_proba(self, texts) -> np.ndarray:
        P = np.stack([m.predict_proba(texts) for m in self.members], 1)
        return P @ self.weights


BACKENDS = {"stylometric": StylometricDefender, "tfidf": TfidfDefender,
            "transformer": TransformerDefender}
