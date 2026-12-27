"""
Feature extraction for ingredient lists
=======================================

This module turns an ingredient list (text) into numbers a model can use.
It is imported by the exploration script (Step 3) and by the model scripts (Step 4).

Three kinds of features, as agreed with the course tutors:

1. TF-IDF on WORDS (1- and 2-word phrases, e.g. "sugar", "palm oil")
2. TF-IDF on CHARACTER n-grams (3-5 letters, e.g. "sug", "ugar"), which are robust to
   typos and spelling variants ("flavour" / "flavor", "e330" / "e-330")
3. HAND-MADE features from the structure of the list:
     - how many ingredients, how long the text is
     - how many additives (E-numbers, e.g. E330) and how many percentages are written
     - WHERE key ingredients appear (sugar, salt, fats, ...). In the EU, ingredients are
       listed in DESCENDING ORDER OF WEIGHT, so an ingredient listed first is the main one.
       A plain TF-IDF ignores order, so we add it explicitly.

Important: all of this is wrapped as scikit-learn transformers, so it can go inside a
Pipeline. The TF-IDF vocabulary is then learned ONLY from the training data of each
split (no data leakage into the test set).
"""

import re

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import MaxAbsScaler

# Groups of key ingredients: name -> words that signal it (lower case).
KEY_INGREDIENTS = {
    "sugar": ["sugar", "syrup", "dextrose", "glucose", "fructose", "sucrose", "honey", "molasses"],
    "salt": ["salt", "sodium"],
    "fat": ["palm oil", "palm fat", "butter", "cream", "fat", "lard", "shortening"],
    "sweetener": ["aspartame", "sucralose", "acesulfame", "stevia", "saccharin", "sweetener"],
    "whole_grain": ["whole grain", "wholegrain", "wholemeal", "whole wheat", "oat", "bran"],
    "fruit_veg": ["fruit", "vegetable", "tomato", "apple", "carrot", "onion", "potato",
                  "berry", "berries", "orange", "lemon", "pea", "bean", "lentil", "spinach"],
    "milk": ["milk", "cheese", "yogurt", "yoghurt", "whey"],
    "cocoa": ["cocoa", "chocolate"],
    "water": ["water"],
}

E_NUMBER = re.compile(r"\be[\s-]?(\d{3,4})[a-z]?\b")    # e330, e 330, e-330, e150d
BRACKET_CONTENT = re.compile(r"\(([^()]*)\)")            # text inside ( )
BARE_CODE = re.compile(r"\b(\d{3,4})[a-z]?\b(?!\s?%)")   # 330 or 150d, but not "100%"
PERCENTAGE = re.compile(r"(\d+(?:[.,]\d+)?)\s?%")       # 45%, 12.5 %, 3,2%
PARENTHESES = re.compile(r"\([^()]*\)|\[[^\[\]]*\]")    # (sub-ingredients), [ ... ]


def top_level_ingredients(text: str) -> list[str]:
    """Split an ingredient list into its top-level ingredients.

    Sub-ingredients in brackets are removed first, so that
    "chocolate (sugar, cocoa), milk" -> ["chocolate", "milk"].
    """
    previous = None
    while previous != text:                    # remove nested brackets, inner first
        previous = text
        text = PARENTHESES.sub("", text)
    parts = re.split(r"[,;]", text)
    return [p.strip(" .:*") for p in parts if p.strip(" .:*")]


def count_additives(text: str) -> int:
    """Count the different additive codes in an ingredient list.

    Two ways of writing them are recognised:
      - with an E:  "e330", "e-330", "E 150d"        (EU style)
      - without:    "food acids (330, 331)"          (Australia / New Zealand style)
    Bare numbers count only inside brackets and only in the additive range 100-1599,
    so quantities like "(5%)" or "(100%)" are not mistaken for additives.
    """
    codes = set(E_NUMBER.findall(text))
    for content in BRACKET_CONTENT.findall(text):
        codes.update(c for c in BARE_CODE.findall(content) if 100 <= int(c) <= 1599)
    return len(codes)


def position_score(ingredients: list[str], words: list[str]) -> float:
    """1 / position of the first ingredient containing one of `words`, or 0 if absent.

    Listed 1st -> 1.0, 2nd -> 0.5, 10th -> 0.1, absent -> 0.
    Bigger means "more of it" (descending order of weight).
    """
    for i, ingredient in enumerate(ingredients, start=1):
        if any(word in ingredient for word in words):
            return 1.0 / i
    return 0.0


def handcrafted_features(text: str) -> dict[str, float]:
    """Compute the hand-made features of one (lower-case) ingredient list."""
    ingredients = top_level_ingredients(text)
    percentages = [float(p.replace(",", ".")) for p in PERCENTAGE.findall(text)]
    features = {
        "n_ingredients": len(ingredients),
        "n_chars": len(text),
        "n_additives": count_additives(text),
        "n_percentages": len(percentages),
        "max_percentage": max(percentages) if percentages else 0.0,
    }
    for name, words in KEY_INGREDIENTS.items():
        features[f"pos_{name}"] = position_score(ingredients, words)
    return features


HANDCRAFTED_NAMES = list(handcrafted_features("water").keys())


class HandcraftedFeatures(BaseEstimator, TransformerMixin):
    """scikit-learn transformer: list of texts -> matrix of hand-made features.

    It learns nothing from the data (fit does nothing), so it cannot leak information.
    """

    def fit(self, X, y=None):
        """Nothing to learn; present so the class works inside a Pipeline."""
        return self

    def transform(self, X):
        """Return an array of shape (n_texts, n_features)."""
        rows = [handcrafted_features(str(text)) for text in X]
        return np.array([[row[name] for name in HANDCRAFTED_NAMES] for row in rows])

    def get_feature_names_out(self, input_features=None):
        """Feature names, used when we inspect what a model learned."""
        return np.array(HANDCRAFTED_NAMES)


def build_features(words: bool = True, chars: bool = True, handcrafted: bool = True) -> FeatureUnion:
    """Return a FeatureUnion that combines the chosen kinds of features.

    The switches let Step 4 compare, for example, "TF-IDF only" against
    "TF-IDF + hand-made features" (an ablation study).
    All outputs are non-negative, so they also work with Multinomial Naive Bayes.
    """
    parts = []
    if words:
        parts.append(("words", TfidfVectorizer(
            ngram_range=(1, 2),     # single words and pairs ("palm oil")
            min_df=3,               # ignore phrases seen in fewer than 3 products
            sublinear_tf=True,      # 1 + log(count): repeated words count less
            token_pattern=r"(?u)\b[a-z][a-z0-9-]+\b",
        )))
    if chars:
        parts.append(("chars", TfidfVectorizer(
            analyzer="char_wb",     # character n-grams inside word boundaries
            ngram_range=(3, 5),
            min_df=5,
            sublinear_tf=True,
            max_features=50_000,    # keep memory and training time reasonable
        )))
    if handcrafted:
        parts.append(("handcrafted", Pipeline([
            ("extract", HandcraftedFeatures()),
            ("scale", MaxAbsScaler()),   # scale to [0, 1] like TF-IDF; keeps values >= 0
        ])))
    return FeatureUnion(parts)
