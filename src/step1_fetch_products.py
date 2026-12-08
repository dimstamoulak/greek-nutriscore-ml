"""
STEP 1 - Download food products sold in Greece from Open Food Facts
===================================================================

Project question:
    Can we estimate a product's Nutri-Score (A-E) WITHOUT its nutrition table,
    using only its ingredient list?

What this script does:
    1. Calls the Open Food Facts search API (v2) for products sold in Greece.
    2. Saves every page of results as a JSON file in data/raw/off_pages/
       (so if you run it again, pages already downloaded are NOT requested again).
    3. Builds one table (one row per product) and saves it as data/raw/products_greece.csv
    4. Prints a short summary: how many products, how many have a Nutri-Score,
       an ingredient list, and nutrition values.

API rules we respect (see the Open Food Facts API documentation):
    - At most 10 search requests per minute  -> we wait 7 seconds between pages.
    - A custom User-Agent "AppName/Version (ContactEmail)" -> set YOUR email below.
    - Ask only for the fields we need (the "fields" parameter).

How to run:
    1. Put your e-mail in CONTACT_EMAIL below.
    2. python step1_fetch_products.py
    (100 pages x 100 products = up to 10,000 products, about 12 minutes)
"""

import json
import time
from pathlib import Path

import pandas as pd
import requests

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
CONTACT_EMAIL = "your.email@example.com"          # <-- CHANGE THIS
USER_AGENT = f"GreekNutriScoreML/0.1 ({CONTACT_EMAIL})"

SEARCH_URL = "https://world.openfoodfacts.org/api/v2/search"
COUNTRY = "en:greece"
PAGE_SIZE = 100
MAX_PAGES = 100                 # safety limit; raise it if Greece has more products
SECONDS_BETWEEN_REQUESTS = 7    # 60 / 7 = about 8.5 requests per minute (< 10)

RAW_DIR = Path("data/raw")
PAGES_DIR = RAW_DIR / "off_pages"
OUTPUT_CSV = RAW_DIR / "products_greece.csv"

# Only the fields we need (keeps the requests light for the servers)
FIELDS = [
    "code", "product_name", "brands", "categories_tags",
    "ingredients_text", "ingredients_tags", "additives_tags",
    "nutriments", "nutriscore_grade", "nova_group", "countries_tags",
]

# Nutrition values per 100 g that we keep from the "nutriments" object
NUTRIENTS = [
    "energy-kcal_100g", "fat_100g", "saturated-fat_100g", "carbohydrates_100g",
    "sugars_100g", "fiber_100g", "proteins_100g", "salt_100g",
]


def fetch_page(page: int) -> dict:
    """Return one page of search results, from the local cache or from the API.

    Each page is saved to data/raw/off_pages/page_XXX.json the first time,
    so re-running the script never downloads the same page twice.
    """
    cache_file = PAGES_DIR / f"page_{page:03d}.json"
    if cache_file.exists():
        return json.loads(cache_file.read_text(encoding="utf-8"))

    params = {
        "countries_tags": COUNTRY,
        "fields": ",".join(FIELDS),
        "page_size": PAGE_SIZE,
        "page": page,
    }
    headers = {"User-Agent": USER_AGENT}

    # Try up to 3 times: the public API sometimes fails temporarily.
    for attempt in range(1, 4):
        try:
            response = requests.get(SEARCH_URL, params=params, headers=headers, timeout=60)
            response.raise_for_status()
            data = response.json()
            cache_file.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
            time.sleep(SECONDS_BETWEEN_REQUESTS)          # respect the rate limit
            return data
        except (requests.RequestException, ValueError) as error:
            wait = 30 * attempt
            print(f"  page {page}: attempt {attempt} failed ({error}). Waiting {wait}s...")
            time.sleep(wait)

    raise RuntimeError(f"Could not download page {page} after 3 attempts.")


def flatten(product: dict) -> dict:
    """Turn one product (nested JSON) into one flat row for the table."""
    nutriments = product.get("nutriments") or {}
    row = {
        "code": product.get("code"),
        "product_name": product.get("product_name"),
        "brands": product.get("brands"),
        "nutriscore_grade": product.get("nutriscore_grade"),
        "nova_group": product.get("nova_group"),
        "ingredients_text": product.get("ingredients_text"),
        # Lists are stored as text separated by "|" so they fit in a CSV cell.
        # ingredients_tags are NORMALISED by Open Food Facts (e.g. "en:sugar"),
        # so the same ingredient has the same name whatever the label's language.
        "ingredients_tags": "|".join(product.get("ingredients_tags") or []),
        "additives_tags": "|".join(product.get("additives_tags") or []),
        "categories_tags": "|".join(product.get("categories_tags") or []),
    }
    for nutrient in NUTRIENTS:
        row[nutrient] = nutriments.get(nutrient)
    return row


def main() -> None:
    PAGES_DIR.mkdir(parents=True, exist_ok=True)
    if "example.com" in CONTACT_EMAIL:
        print("Please put your own e-mail in CONTACT_EMAIL first (API rule).")
        return

    rows = []
    for page in range(1, MAX_PAGES + 1):
        data = fetch_page(page)
        products = data.get("products", [])
        if page == 1:
            print(f"Open Food Facts reports {data.get('count')} products sold in Greece.")
        if not products:
            print(f"Page {page} is empty -> all products downloaded.")
            break
        rows.extend(flatten(p) for p in products)
        print(f"  page {page}: {len(products)} products (total so far: {len(rows)})")

    df = pd.DataFrame(rows).drop_duplicates(subset="code")
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"\nSaved {len(df)} unique products to {OUTPUT_CSV}")

    # ---------------- Quick summary: what do we actually have? ----------------
    has_grade = df["nutriscore_grade"].isin(list("abcde"))
    has_ingredients = df["ingredients_tags"].str.len() > 0
    has_nutrients = df[NUTRIENTS].notna().all(axis=1)

    print("\n=== What is in the data? ===")
    print(f"Products with a Nutri-Score (A-E):        {has_grade.sum():>6} ({has_grade.mean():.0%})")
    print(f"Products with an ingredient list:         {has_ingredients.sum():>6} ({has_ingredients.mean():.0%})")
    print(f"Products with all 8 nutrition values:     {has_nutrients.sum():>6} ({has_nutrients.mean():.0%})")
    print(f"Usable for the main question (grade + ingredients): "
          f"{(has_grade & has_ingredients).sum()}")

    print("\nNutri-Score distribution (products that have one):")
    print(df.loc[has_grade, "nutriscore_grade"].str.upper().value_counts().sort_index())

    print("\nOther values found in 'nutriscore_grade' (e.g. missing / not applicable):")
    print(df.loc[~has_grade, "nutriscore_grade"].value_counts(dropna=False).head(10))


if __name__ == "__main__":
    main()
