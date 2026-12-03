"""Build the unified human corpus from the three datasets in ../data.

Usage:
    uv run scripts/pipeline/01_build_corpus.py --data ../data --out data/human_corpus.parquet \
        --languages en
"""
import argparse
from pathlib import Path

from redteam.corpora import load_all


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../data", help="dir containing SLE/ SRH/ smartphone/")
    ap.add_argument("--out", default="data/human_corpus.parquet")
    ap.add_argument("--languages", default="en",
                    help="comma list to keep (en,de,es,ko) or 'all'")
    args = ap.parse_args()

    langs = None if args.languages == "all" else set(args.languages.split(","))
    df = load_all(Path(args.data), languages=langs)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out)

    print(f"Built {args.out}: {len(df)} human responses")
    print("\nBy corpus:")
    print(df.groupby(["corpus", "item_id"]).size().to_string())
    print("\nBy language:", df.language.value_counts().to_dict())
    print("Word count: median %.0f, mean %.1f, p90 %.0f"
          % (df.n_words.median(), df.n_words.mean(), df.n_words.quantile(.9)))
    print("Short (<=50w): %d  | medium 51-150: %d  | long >150: %d"
          % ((df.n_words <= 50).sum(), df.n_words.between(51, 150).sum(),
             (df.n_words > 150).sum()))


if __name__ == "__main__":
    main()
