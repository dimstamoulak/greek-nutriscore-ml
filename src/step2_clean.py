"""
STEP 2 - Clean the dataset
==========================

Input:  data/raw/products_en.csv          (from Step 1: 40,000 products, 8,000 per grade)
Output: data/processed/products_clean.csv
        outputs/grade_distribution.png
        outputs/text_length_by_grade.png

What this script does, and why:
    1. Normalises the ingredient text (spaces, "Ingredients:" prefix, lower case).
    2. Removes lists that are probably NOT in English. Step 1 could only guess the
       language (the export has no language column), so we check again here.
    3. Removes empty, too short or absurdly long texts.
    4. Handles duplicates:
         - same text + same grade      -> keep one (otherwise the same product can end
           up in both train and test, which inflates the score: data leakage)
         - same text + different grades -> drop all of them (contradictory labels = noise)
    5. Builds a "brand_group" column for the train/test split BY BRAND (Step 4).
       Products without a brand get their own unique group, so they never share
       a group with unrelated products.
    6. Saves the clean table and two exploration charts.

How to run (from the repository root, virtual environment active):
    python src/step2_clean.py
"""

import re
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

INPUT_CSV = Path("data/raw/products_en.csv")
PROCESSED_DIR = Path("data/processed")
OUTPUT_CSV = PROCESSED_DIR / "products_clean.csv"
FIGURES_DIR = Path("outputs")

MIN_CHARS = 3        # shorter than this is not a real ingredient list
MAX_CHARS = 3000     # longer than this is usually several products or garbage

# Small word lists for the language check (with spaces to match whole words).
ENGLISH_MARKERS = [" sugar", " salt", " water", " flour", " milk", " oil", " and ",
                   " contains", " natural", " flavour", " flavor", " wheat",
                   " acid", " starch", " powder", " extract"]
FOREIGN_MARKERS = [" sucre", " farine", " eau ", " huile", " sel ", " lait ", " et ",   # French
                   " azúcar", " harina", " aceite", " leche", " y ",                    # Spanish
                   " zucker", " mehl", " wasser", " und ", " salz",                     # German
                   " zucchero", " farina", " acqua", " olio",                           # Italian
                   " suiker", " bloem", " en "]                                          # Dutch


def normalise_text(text: str) -> str:
    """Return a cleaned, lower-case version of one ingredient list.

    Example:
        "Ingredients:  Sugar,  COCOA butter ." -> "sugar, cocoa butter ."
    """
    text = str(text).strip()
    text = re.sub(r"^\s*ingredients?\s*:\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+", " ", text)          # many spaces / new lines -> one space
    return text.lower()


def english_score(text: str) -> int:
    """Number of English marker words minus number of foreign marker words.

    A positive score means "looks English". Crude, but transparent and fast.
    """
    padded = f" {text} "
    english = sum(marker in padded for marker in ENGLISH_MARKERS)
    foreign = sum(marker in padded for marker in FOREIGN_MARKERS)
    return english - foreign


def first_brand(brands_tags: str) -> str:
    """Return the first normalised brand tag, or '' if there is none.

    In the export, brands_tags look like "coca-cola,coca-cola-company".
    """
    if pd.isna(brands_tags) or not str(brands_tags).strip():
        return ""
    brand = str(brands_tags).split(",")[0].strip().lower()
    # Open Food Facts sometimes prefixes tags with a language code ("xx:tesco").
    # Remove it, so "xx:tesco" and "tesco" become the same brand (same split group).
    return re.sub(r"^[a-z]{2}:", "", brand)


def main() -> None:
    """Run all cleaning steps, print what each one removed, save the results."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(INPUT_CSV, dtype=str)
    print(f"Loaded {len(df):,} products from {INPUT_CSV}\n")
    required = {"code", "nutriscore_grade", "ingredients_text", "brands_tags"}
    missing = required - set(df.columns)
    if missing:
        raise SystemExit(f"{INPUT_CSV} is missing the columns {sorted(missing)}. "
                         f"Re-run Step 1 (python src/step1_fetch_products.py).")
    report = []                                   # (step, rows removed, rows left)

    # 1. Normalise text
    df["ingredients_text"] = df["ingredients_text"].fillna("").map(normalise_text)

    # 2. Language check
    df["english_score"] = df["ingredients_text"].map(english_score)
    before = len(df)
    df = df[df["english_score"] > 0]
    report.append(("Not English (language check)", before - len(df), len(df)))

    # 3. Length filter
    lengths = df["ingredients_text"].str.len()
    before = len(df)
    df = df[(lengths >= MIN_CHARS) & (lengths <= MAX_CHARS)]
    report.append((f"Too short (<{MIN_CHARS}) or too long (>{MAX_CHARS})", before - len(df), len(df)))

    # 4a. Contradictory duplicates: same text, different grades -> drop all
    grades_per_text = df.groupby("ingredients_text")["nutriscore_grade"].transform("nunique")
    before = len(df)
    df = df[grades_per_text == 1]
    report.append(("Same text, different grades (contradictory)", before - len(df), len(df)))

    # 4b. Exact duplicates: same text, same grade -> keep the first
    before = len(df)
    df = df.drop_duplicates(subset=["ingredients_text", "nutriscore_grade"])
    report.append(("Same text, same grade (duplicates)", before - len(df), len(df)))

    # 5. Brand groups for the split by brand
    df["brand"] = df["brands_tags"].map(first_brand)
    no_brand = df["brand"] == ""
    df["brand_group"] = df["brand"].where(~no_brand, "no-brand-" + df["code"].astype(str))

    # Keep only the columns the next steps need
    columns = ["code", "product_name", "brand", "brand_group", "nutriscore_grade",
               "ingredients_text", "categories_tags"]
    df = df[[c for c in columns if c in df.columns]].reset_index(drop=True)
    df.to_csv(OUTPUT_CSV, index=False)

    # ---------------- Report ----------------
    print("=== What each cleaning step removed ===")
    for step, removed, left in report:
        print(f"  {step:<48} -{removed:>6,}   -> {left:>6,} left")

    print(f"\nSaved {len(df):,} clean products to {OUTPUT_CSV}")

    print("\nProducts per grade after cleaning:")
    counts = df["nutriscore_grade"].str.upper().value_counts().sort_index()
    print(counts.to_string())

    n_groups = df["brand_group"].nunique()
    print(f"\nProducts without a brand: {no_brand.sum():,} ({no_brand.mean():.0%}), "
          f"each in its own group")
    print(f"Brand groups for the split: {n_groups:,}")
    print("Largest brands (number of products):")
    print(df.loc[df["brand"] != "", "brand"].value_counts().head(10).to_string())

    df["n_chars"] = df["ingredients_text"].str.len()
    print("\nMedian ingredient-text length per grade (characters):")
    print(df.groupby(df["nutriscore_grade"].str.upper())["n_chars"].median().to_string())

    # ---------------- Charts ----------------
    fig, ax = plt.subplots(figsize=(6, 4))
    counts.plot.bar(ax=ax, color="#4C72B0")
    ax.set_title("Products per Nutri-Score grade (after cleaning)")
    ax.set_xlabel("Grade")
    ax.set_ylabel("Products")
    ax.tick_params(axis="x", rotation=0)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "grade_distribution.png", dpi=120)

    fig, ax = plt.subplots(figsize=(7, 4))
    order = sorted(df["nutriscore_grade"].str.upper().unique())
    data = [df.loc[df["nutriscore_grade"].str.upper() == g, "n_chars"] for g in order]
    ax.boxplot(data, showfliers=False)
    ax.set_xticks(range(1, len(order) + 1))      # works on old and new matplotlib
    ax.set_xticklabels(order)
    ax.set_title("Length of the ingredient list per grade")
    ax.set_xlabel("Grade")
    ax.set_ylabel("Characters")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "text_length_by_grade.png", dpi=120)
    print(f"\nCharts saved in {FIGURES_DIR}/")


if __name__ == "__main__":
    main()
