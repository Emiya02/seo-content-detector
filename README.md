# SEO Content Quality Analyzer

This project analyzes website content to assess SEO quality. It extracts text from raw HTML, computes readability and content features, detects near-duplicate pages, and trains a baseline Random Forest model to classify content quality.

Setup
- Clone the repository:
  git clone <repo_url>
  cd leadwalnut
- Create a virtual environment and install dependencies:
  python -m venv venv
  venv\Scripts\Activate.ps1  # (PowerShell)
  pip install -r requirements.txt

Quick start
- Place your raw CSV as `data.csv` (columns: `url`, `html_content`).
- Run the notebook `untitled:Untitled-1.ipynb` cells in order to parse, extract features, detect duplicates, and train the model.

Key technical decisions
- Parsing: BeautifulSoup with selective extraction from `<article>`/`<main>` and fallback to `<p>` tags to capture main content.
- Similarity: cosine similarity over embeddings (when available) or TF-IDF fallback; default duplicate threshold = 0.80; Streamlit uses 0.75 for realtime checks.
- Model: RandomForest on lightweight numeric features (word_count, sentence_count, Flesch Reading Ease) for fast baseline predictions.

Results
- The notebook outputs `data/extracted_content.csv`, `data/features.csv`, and `data/duplicates.csv`. A trained model is saved as `models/quality_model.pkl`. Example metrics produced during development: accuracy ~0.88 on a held-out test split (small-sample demonstration).

Limitations
- Embeddings require a compatible environment (sentence-transformers may need `tf-keras` or PyTorch); currently the pipeline falls back to TF-IDF when embeddings are unavailable.
- The synthetic labels are heuristics and should be replaced with human-labeled data for production.
- TF-IDF re-fitting at runtime can cause small inconsistencies compared to a persisted vectorizer.

License & notes
- This project is a starting point for SEO content quality analysis—customize features and models for production workloads.
# SEO Content Quality Analyzer

A minimal scaffold for an SEO content quality analyzer in Python.

Project structure

- data/ - place datasets, raw & processed content here
- notebooks/ - exploratory notebooks and experiments
- models/ - serialized models and vector stores
- requirements.txt - Python dependencies
- .gitignore - files and folders to ignore in git
- README.md - this file

Quick start

1. Create and activate a virtual environment:

   python -m venv venv
   venv\Scripts\Activate.ps1   # PowerShell

2. Install dependencies:

   pip install -r requirements.txt

3. Open `notebooks/` and start exploring with Jupyter:

   jupyter notebook

Notes / next steps

- Add an ETL notebook to `notebooks/` that loads `data/` and performs cleaning.
- Add model training code under `models/` and save checkpoints there.
- Consider adding a requirements-dev.txt for linters and formatters.
