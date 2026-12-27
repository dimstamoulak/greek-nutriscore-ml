"""
STEP 1 - Build the dataset from the Open Food Facts full CSV export
===================================================================

Project question (agreed with the course tutors):
    Predict a product's Nutri-Score (A-E) ONLY from its ingredient list (text).

Why the CSV export and not the search API?
    The search API returned "503 Service Temporarily Unavailable" (overloaded servers)
    and allows only ~10 requests per minute. For large amounts of data, Open Food Facts
    publishes a nightly export of the WHOLE database as one compressed CSV
    (~0.9 GB compressed, ~9 GB uncompressed, tab-separated, UTF-8).
    One download, no rate limits, and it does not load their search servers.

What this script does:
    1. Downloads the export to data/raw/ (only once; skipped if the file exists).
    2. Reads it in chunks of 100,000 rows WITHOUT decompressing it to disk,
       keeping only the columns we need (memory-friendly).
    3. Keeps products that have a Nutri-Score A-E and an ENGLISH ingredient list.
    4. Caps each grade at MAX_PER_GRADE products (random sample) to keep training fast.
    5. Saves data/raw/products_en.csv and prints a summary.

How to run (from the repository root, with the virtual environment active):
    python src/step1_fetch_products.py
    Download: a few minutes (depends on your connection).
    Reading the file: about 10-30 minutes. Progress is printed as it goes.
"""

import csv
import gzip
import os
from pathlib import Path

import pandas as pd
import requests

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
EXPORT_URL = "https://static.openfoodfacts.org/data/en.openfoodfacts.org.products.csv.gz"

# Identify ourselves politely (optional for this static file). You can set the
# OFF_CONTACT_EMAIL environment variable so your e-mail is never stored in the code.
CONTACT_EMAIL = os.environ.get("OFF_CONTACT_EMAIL", "anonymous")
USER_AGENT = f"NutriScoreFromIngredients/0.3 ({CONTACT_EMAIL})"

RAW_DIR = Path("data/raw")
EXPORT_FILE = RAW_DIR / "openfoodfacts_products.csv.gz"
OUTPUT_CSV = RAW_DIR / "products_en.csv"

GRADES = ["a", "b", "c", "d", "e"]
MAX_PER_GRADE = 8000        # keep at most this many products per grade (random sample)
CHUNK_SIZE = 100_000        # rows read at a time
RANDOM_STATE = 42           # makes the random sample reproducible

# Used only if the export has no language column: products sold in these countries
# are likely to have an English ingredient list.
ENGLISH_COUNTRIES = ("en:united-kingdom", "en:united-states", "en:ireland",
                     "en:canada", "en:australia", "en:new-zealand")
COMMON_ENGLISH_WORDS = (" sugar", " salt", " water", " flour", " milk", " oil",
                        " and ", " contains", " natural flavo")


def download_export() -> None:
    """Download the full CSV export once, showing progress. Skips if already present."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    if EXPORT_FILE.exists():
        size_gb = EXPORT_FILE.stat().st_size / 1e9
        print(f"Export already downloaded: {EXPORT_FILE} ({size_gb:.2f} GB)")
        return

    partial = EXPORT_FILE.with_suffix(".part")
    print(f"Downloading {EXPORT_URL}")
    with requests.get(EXPORT_URL, headers={"User-Agent": USER_AGENT},
                      stream=True, timeout=60) as response:
        response.raise_for_status()
        total = int(response.headers.get("content-length", 0))
        done, next_report = 0, 0
        with open(partial, "wb") as file:
            for block in response.iter_content(chunk_size=1024 * 1024):   # 1 MB at a time
                file.write(block)
                done += len(block)
                if done >= next_report:
                    pct = f" ({done / total:.0%})" if total else ""
                    print(f"  {done / 1e9:.2f} GB downloaded{pct}")
                    next_report += 100 * 1024 * 1024                     # every 100 MB
    partial.rename(EXPORT_FILE)      # rename only when complete: no half files
    print("Download finished.")


def read_header() -> list[str]:
    """Return the column names (first line) of the export."""
    with gzip.open(EXPORT_FILE, "rt", encoding="utf-8") as file:
        return file.readline().rstrip("\n").split("\t")


def looks_english(text: pd.Series) -> pd.Series:
    """Rough check that an ingredient list is written in English (fallback only)."""
    lower = " " + text.str.lower()
    return lower.apply(lambda t: any(word in t for word in COMMON_ENGLISH_WORDS))


def main() -> None:
    """Download the export, filter it chunk by chunk, sample, save and summarise."""
    download_export()

    header = read_header()
    print(f"\nThe export has {len(header)} columns.")

    # Pick the ingredient-text column and how to recognise English.
    if "ingredients_text_en" in header:
        text_col, strategy = "ingredients_text_en", "column ingredients_text_en"
    elif "lang" in header:
        text_col, strategy = "ingredients_text", "lang == 'en'"
    else:
        text_col, strategy = "ingredients_text", "English-speaking countries + English words"
    print(f"Ingredient text from '{text_col}'; English detected by: {strategy}")

    wanted = ["code", "product_name", "brands", "brands_tags", "nutriscore_grade",
              "additives_tags", "categories_tags", "countries_tags", "lang", text_col]
    usecols = [c for c in wanted if c in header]
    missing = [c for c in wanted if c not in header]
    if missing:
        print(f"(Columns not in this export, skipped: {missing})")

    kept_parts = []
    rows_read = 0
    reader = pd.read_csv(
        EXPORT_FILE, sep="\t", usecols=usecols, dtype=str, chunksize=CHUNK_SIZE,
        quoting=csv.QUOTE_NONE,      # the export uses tabs, quotes are just text
        on_bad_lines="skip",         # a few malformed lines exist; skip them
        encoding="utf-8", compression="gzip",
    )
    for chunk in reader:
        rows_read += len(chunk)
        chunk = chunk[chunk["nutriscore_grade"].isin(GRADES)]
        text = chunk[text_col].fillna("").str.strip()
        chunk = chunk[text.str.len() > 0]

        if strategy.startswith("lang"):
            chunk = chunk[chunk["lang"] == "en"]
        elif strategy.startswith("English-speaking"):
            countries = chunk.get("countries_tags", pd.Series("", index=chunk.index)).fillna("")
            sold_in_english_country = countries.apply(
                lambda c: any(country in c for country in ENGLISH_COUNTRIES))
            chunk = chunk[sold_in_english_country & looks_english(chunk[text_col].fillna(""))]

        kept_parts.append(chunk)
        kept_so_far = sum(len(p) for p in kept_parts)
        print(f"  read {rows_read:>9,} rows | kept {kept_so_far:>7,}")

    df = pd.concat(kept_parts, ignore_index=True).rename(columns={text_col: "ingredients_text"})
    df = df.drop_duplicates(subset="code")
    print(f"\nProducts with a grade A-E and an English ingredient list: {len(df):,}")
    print(df["nutriscore_grade"].str.upper().value_counts().sort_index())

    # Cap each grade with a reproducible random sample (keeps training fast).
    # Shuffle all rows once (reproducibly), then keep the first MAX_PER_GRADE of each grade.
    # (groupby(...).apply(...) is avoided on purpose: in pandas 3 it drops the
    #  grouping column, which would lose nutriscore_grade.)
    df = (df.sample(frac=1, random_state=RANDOM_STATE)
            .groupby("nutriscore_grade")
            .head(MAX_PER_GRADE)
            .reset_index(drop=True))
    df.to_csv(OUTPUT_CSV, index=False)

    # ---------------- Summary ----------------
    print(f"\nSaved {len(df):,} products (max {MAX_PER_GRADE:,} per grade) to {OUTPUT_CSV}")
    print("\nProducts per grade in the saved file:")
    print(df["nutriscore_grade"].str.upper().value_counts().sort_index())

    brands = df["brands_tags"].fillna("")
    print(f"\nProducts with a brand: {(brands.str.len() > 0).mean():.0%}")
    print(f"Different brands:      {brands[brands.str.len() > 0].str.split(',').str[0].nunique():,}")

    lengths = df["ingredients_text"].str.len()
    print(f"Ingredient text length: median {lengths.median():.0f} characters")

    print("\nThree random examples:")
    for _, row in df.sample(3, random_state=1).iterrows():
        print(f"  [{row['nutriscore_grade'].upper()}] {row['product_name']} ({row['brands']})")
        print(f"      {str(row['ingredients_text'])[:150]}...")


if __name__ == "__main__":
    main()
