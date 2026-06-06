# Gradient Boosting Allocation Optimizer - Streamlit Model

This is a flat Streamlit deployment package for the trained pure-NumPy Gradient Boosting + Constraint Optimizer allocation model.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Included model

The app loads `model_bundle.pkl.gz` by default. You can also upload a different `model_bundle.pkl.gz` in the sidebar.

## What it does

The model scores Allocate and Review rows using separate classifiers and FLM-count regressors, then a deterministic optimizer enforces:

- Allocate/Review rows only
- Left DC / DC pool limits
- Alloc. Rec. + 1 FLM cap
- FLM multiples
- below-FLM leftover rule
- Class + Line + raw-unit DC Avail bucket budget groups

## Streamlit dependency note

The Streamlit app does not use scikit-learn. Model inference is handled by `pure_gb.py` using NumPy.
