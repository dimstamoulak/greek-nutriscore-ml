# Greek Nutri-Score ML

Can we estimate the Nutri-Score (A–E) of a food product **without its nutrition table**, using only its ingredient list?

MSc in Artificial Intelligence (NCSR Demokritos & University of Piraeus) · Machine Learning course project.

## The question

The Nutri-Score is computed from a product's nutrition table with a known formula. Many products, however, have an ingredient list but an incomplete nutrition table. We compare three settings:

| Experiment | What the model sees | Role |
| --- | --- | --- |
| A | All nutrition values per 100 g | Upper bound |
| B | Front-of-pack values only (energy, fat, sugars, salt) | Partial information |
| C | Ingredient list + product category | **Main question** |

Methods: Multinomial Naive Bayes, Logistic Regression (softmax), kNN, SVM, Decision Tree / Random Forest, plus clustering and PCA for exploration.
Evaluation: stratified k-fold cross-validation, macro-F1, confusion matrix, accuracy within ±1 grade.

## Data

[Open Food Facts](https://world.openfoodfacts.org), products sold in Greece, downloaded through the public API (v2).
Data © Open Food Facts contributors, available under the [Open Database License (ODbL)](https://opendatacommons.org/licenses/odbl/1-0/).

The raw data is **not** stored in this repository. Run the download script to get it (see below).

## Repository structure

```
greek-nutriscore-ml/
├── README.md              this file
├── requirements.txt       Python packages
├── src/                   Python scripts, one per step
│   └── step1_fetch_products.py
├── notebooks/             Jupyter notebooks (the final end-to-end notebook goes here)
├── data/                  downloaded and processed data (ignored by git)
│   ├── raw/
│   └── processed/
├── outputs/               figures and result tables
└── reports/               slides and the final report
```

## How to run

```bash
# 1. Create and activate a virtual environment (Python 3.12)
py -3.12 -m venv .venv          # Windows
.venv\Scripts\activate          # Windows
# python3.12 -m venv .venv && source .venv/bin/activate   # macOS / Linux

# 2. Install the packages
pip install -r requirements.txt

# 3. Download the data (set your e-mail in the script first)
python src/step1_fetch_products.py
```

Run every command from the repository's root folder.

## Team

- Name Surname (GitHub: @username)

## Status

- [x] Step 0: repository setup
- [ ] Step 1: data collection
- [ ] Stage 1: idea and plan (2 slides)
- [ ] Step 2: cleaning and exploration
- [ ] Step 3: features
- [ ] Step 4: models and evaluation
- [ ] Step 5: notebook, report, presentation
