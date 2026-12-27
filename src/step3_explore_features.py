"""
STEP 3 - Explore the features
=============================

Input:  data/processed/products_clean.csv          (from Step 2)
Output: outputs/handcrafted_by_grade.png
        outputs/top_terms_per_grade.csv

What this script shows (assignment step 3: "extract features and show their relation
to the target", i.e. estimates of p(x_i | y)):
    1. The hand-made features, averaged per Nutri-Score grade.
       Do E products have more additives? Is sugar listed earlier?
    2. The words most typical of each grade, ranked with the chi-squared test
       (Lesson 7: a filter method for feature selection).
    3. How many features TF-IDF creates.

This is EXPLORATION only: here we look at all the data to understand it.
In Step 4 every feature is learned inside the cross-validation, on training data only.

How to run (from the repository root, virtual environment active):
    python src/step3_explore_features.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import chi2

from features import HANDCRAFTED_NAMES, HandcraftedFeatures, build_features

INPUT_CSV = Path("data/processed/products_clean.csv")
FIGURES_DIR = Path("outputs")
GRADES = ["a", "b", "c", "d", "e"]


def show_handcrafted(df: pd.DataFrame) -> None:
    """Print and plot the mean of each hand-made feature per grade."""
    values = HandcraftedFeatures().transform(df["ingredients_text"])
    table = pd.DataFrame(values, columns=HANDCRAFTED_NAMES)
    table["grade"] = df["nutriscore_grade"].str.upper().values
    means = table.groupby("grade").mean()

    print("=== Hand-made features: mean per grade ===")
    print("(pos_* = 1/position of the first matching ingredient; 1 = listed first, 0 = absent)\n")
    print(means.T.round(2).to_string())

    shown = ["n_ingredients", "n_additives", "pos_sugar", "pos_fat", "pos_fruit_veg", "pos_whole_grain"]
    fig, axes = plt.subplots(2, 3, figsize=(11, 6))
    for ax, name in zip(axes.ravel(), shown):
        means[name].plot.bar(ax=ax, color="#4C72B0")
        ax.set_title(name)
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=0)
    fig.suptitle("Hand-made features: mean per Nutri-Score grade")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "handcrafted_by_grade.png", dpi=120)


def show_top_terms(df: pd.DataFrame, top_n: int = 12) -> None:
    """Print the words most associated with each grade (chi-squared, one grade vs the rest)."""
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=5,
                                 token_pattern=r"(?u)\b[a-z][a-z0-9-]+\b")
    X = vectorizer.fit_transform(df["ingredients_text"])
    terms = np.array(vectorizer.get_feature_names_out())
    y = df["nutriscore_grade"].values

    rows = []
    print(f"\n=== Words most typical of each grade (chi-squared, top {top_n}) ===")
    for grade in GRADES:
        is_grade = (y == grade)
        scores, _ = chi2(X, is_grade)
        scores = np.nan_to_num(scores)
        # chi2 is high for words strongly linked to the grade OR to its absence;
        # keep only words that are MORE frequent in this grade than elsewhere.
        in_grade = np.asarray(X[is_grade].mean(axis=0)).ravel()
        elsewhere = np.asarray(X[~is_grade].mean(axis=0)).ravel()
        scores[in_grade <= elsewhere] = 0
        best = np.argsort(scores)[::-1][:top_n]
        print(f"  {grade.upper()}: {', '.join(terms[best])}")
        rows += [{"grade": grade.upper(), "rank": r + 1, "term": terms[i], "chi2": round(scores[i], 1)}
                 for r, i in enumerate(best)]
    pd.DataFrame(rows).to_csv(FIGURES_DIR / "top_terms_per_grade.csv", index=False)


def show_feature_counts(df: pd.DataFrame) -> None:
    """Print how many columns each kind of feature produces."""
    union = build_features()
    X = union.fit_transform(df["ingredients_text"])
    print("\n=== Size of the feature matrix ===")
    for name, transformer in union.transformer_list:
        n = len(transformer.get_feature_names_out())
        print(f"  {name:<12} {n:>7,} features")
    print(f"  {'total':<12} {X.shape[1]:>7,} features for {X.shape[0]:,} products")
    density = X.nnz / (X.shape[0] * X.shape[1])
    print(f"  Only {density:.2%} of the values are non-zero (a SPARSE matrix)")


def main() -> None:
    """Run the three explorations."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(INPUT_CSV, dtype=str).dropna(subset=["ingredients_text"])
    print(f"Loaded {len(df):,} clean products\n")

    show_handcrafted(df)
    show_top_terms(df)
    show_feature_counts(df)
    print(f"\nSaved {FIGURES_DIR / 'handcrafted_by_grade.png'} "
          f"and {FIGURES_DIR / 'top_terms_per_grade.csv'}")


if __name__ == "__main__":
    main()
