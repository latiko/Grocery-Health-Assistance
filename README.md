# 🛒 AI Grocery & Product Health Assistant

Word2Vec product search with PySpark, plus a transparent rule-based health check for allergies, intolerances and nutrition goals.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/<your-username>/<your-repo>/blob/main/grocery_health_assistant_word2vec.ipynb)

> ⚠️ **Disclaimer:** This is an educational prototype. It relies on crowd-sourced data that can be wrong, outdated or incomplete. It is **not medical advice** and must **never** replace reading the physical product label, especially if you have a food allergy.

---

## What it does

Shoppers with allergies, intolerances or nutrition goals have to read small, dense ingredient lists in the store. Mistakes can be costly and the process is slow. This project prototypes an assistant that:

1. **Finds products** from a free-text description (e.g. *"dark chocolate cocoa sugar"*) using Word2Vec document embeddings and cosine similarity.
2. **Looks up a product by barcode**, with or without leading zeros.
3. **Checks the product against a personal health profile** (allergies, intolerances, ingredients to avoid, per-100 g sugar/fat/saturated fat/salt limits) and returns one of four verdicts:

| Verdict | Meaning |
|---|---|
| ❌ Confirmed conflict | A profile item is in the ingredients or declared allergens, or a nutrition limit is exceeded |
| ⚠️ Potential conflict | The data carries a traces / cross-contamination warning |
| ❓ Insufficient information | The ingredient list or nutrition value needed for the check is missing |
| ✅ Appears suitable | Nothing found in the available data (this does **not** guarantee safety) |

The health check is **rule-based, not a model prediction**, so every verdict can be traced to a specific ingredient, allergen field or nutrition value.

## How it works

```
Open Food Facts export (.csv.gz)
        │  stream, filter English products with ingredients, clean, sample 25,000
        ▼
Spark DataFrame ──► tokenise + remove stop words ──► Word2Vec (100-dim, skip-gram)
                                                          │
                          document vector = mean of word vectors
                                                          ▼
 query ──► same cleaning + embedding ──► cosine similarity ──► top-50 products
                                                          │
                                                          ▼
                                   health profile check (rules + FSA thresholds)
```

- **Data:** ~25,000 English-language products with ingredient lists, from the [Open Food Facts](https://world.openfoodfacts.org/data) export. Each product is a "document": `title` is the product name and `body` is categories plus ingredients.
- **Model:** Spark ML `Word2Vec` (`vectorSize=100`, `minCount=5`, `windowSize=5`, `maxIter=10`, seed 42).
- **Ranking:** the query is embedded the same way as the documents and compared by cosine similarity. The notebook implements it twice (a Spark UDF and a NumPy `cossim` version) and compares the two.
- **Health thresholds:** "high" sugar, fat, saturated fat and salt follow the [UK FSA front-of-pack guidance](https://www.food.gov.uk/business-guidance/front-of-pack-nutrition-labelling-guidance) (per 100 g: sugars > 22.5 g, fat > 17.5 g, saturates > 5 g, salt > 1.5 g).

## Results

There are no human relevance labels, so search quality is measured with a transparent **lexical proxy**: for each of 8 test queries, a keyword pattern defines what a relevant product's title or category should contain. Precision@50 is compared with the **base rate**, the share of all products matching the pattern, which is what random ranking would achieve.

| Query | P@10 | P@50 | Random baseline | Lift |
|---|---|---|---|---|
| dark chocolate cocoa | 0.9 | 0.84 | 0.068 | 12.3× |
| peanut butter spread | 0.9 | 0.60 | 0.021 | 28.2× |
| yogurt probiotic cultures | 0.9 | 0.78 | 0.038 | 20.4× |
| whole grain breakfast cereal | 0.9 | 0.86 | 0.058 | 14.9× |
| tomato pasta sauce | 0.8 | 0.82 | 0.105 | 7.8× |
| orange juice fruit drink | 0.7 | 0.58 | 0.131 | 4.4× |
| potato chips crisps salted | 1.0 | 1.00 | 0.155 | 6.5× |
| cheddar cheese cow milk | 0.8 | 0.84 | 0.083 | 10.2× |

**Mean precision@50: 0.79 vs. 0.08 for random ranking.** Figures come from a single run and will vary slightly with the version of the Open Food Facts export.

## Quick start

### Option A: Google Colab (easiest)

Click the **Open in Colab** badge above and choose *Runtime → Run all*. Java is preinstalled in Colab.

### Option B: Run locally

**Requirements:** Python 3.9+, Java 11 or 17 (Spark needs a JRE) and about 4 GB of free RAM.

```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook grocery_health_assistant_word2vec.ipynb
```

On first run the notebook streams the start of the Open Food Facts export, stops as soon as it has enough usable English products (it scanned about 50,000 rows in the reference run, with a safety cap of 1.5M), filters them and saves `data/off_products_clean.csv`. Later runs reuse that file. If the download fails, the error message explains how to point `DATA_URL` at a manually downloaded copy.

## Usage examples

Search for products and check them against a profile:

```python
profile = HealthProfile(
    "Alex",
    allergies=["peanut"],
    intolerances=["lactose"],
    max_sugar_g=22.5,
)

recommend("dark chocolate cocoa sugar", profile)   # top-50 search + a verdict for each product
check_barcode("0041190053759", profile)            # check one product by barcode
```

Supported allergen groups: peanut, tree nuts, milk, lactose, gluten, egg, soy, fish, shellfish and sesame. Any other term (e.g. `"kiwi"`) is matched as a literal ingredient.

## Repository structure

```
├── grocery_health_assistant_word2vec.ipynb   # the full project
├── requirements.txt
├── README.md
├── LICENSE
├── .gitignore
├── data/      # created at runtime (not committed): cleaned dataset
└── outputs/   # created at runtime: top-50 sample query + search evaluation CSVs
```

## Limitations

- **Data quality:** Open Food Facts is crowd-sourced. Ingredient lists and allergen fields can be missing, wrong or out of date, and the "English" filter is a simple heuristic.
- **Allergen coverage:** only 10 allergen groups have dedicated rules. The EU's 14 major allergens (e.g. celery, mustard, lupin, sulphites) are not all covered.
- **String matching:** the check matches words in the ingredient text. It does not understand every synonym, language or spelling, and it cannot see anything the label doesn't state.
- **Small Word2Vec vocabulary:** the model learns about 2,160 words from ingredient text, so some neighbours are noisy (e.g. truncated or rare tokens) and results for broad queries can include loosely related products.
- **Proxy evaluation:** the keyword patterns overlap with the query words, so the lift numbers show the model ranks better than chance, not that it matches human relevance judgements.
- **No image recognition:** photo input is a documented extension point (`identify_product`), not an implemented feature.
- **Sampling:** the 25,000 products are drawn from the first rows of a continuously updated export, not from the whole database, so the sample is not representative of all products and exact numbers will differ between runs.

## Ideas for future work

- Barcode scanning from photos (e.g. `pyzbar`) or front-of-pack recognition with a pretrained CNN/CLIP model
- Cover all 14 EU allergens and multilingual ingredient lists
- Compare against sentence-level embeddings or TF-IDF baselines
- Human-labelled relevance judgements for a stronger evaluation

## Data and attribution

Product data comes from [Open Food Facts](https://world.openfoodfacts.org/), made available under the [Open Database License (ODbL)](https://opendatacommons.org/licenses/odbl/1-0/), with individual contents under the [Database Contents License (DbCL)](https://opendatacommons.org/licenses/dbcl/1-0/). Attribution is required, and the cleaned dataset is not included in this repository. It is rebuilt from the original export by the notebook.

## References

- Open Food Facts: <https://world.openfoodfacts.org/data>
- Spark ML Word2Vec: <https://spark.apache.org/docs/latest/ml-features.html#word2vec>
- UK FSA front-of-pack labelling guidance: <https://www.food.gov.uk/business-guidance/front-of-pack-nutrition-labelling-guidance>

## License

The code is released under the [MIT License](LICENSE). The data keeps its own licence (ODbL / DbCL, see above).
