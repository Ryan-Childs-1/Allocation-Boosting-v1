from __future__ import annotations

import json
import tempfile
import traceback
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from data_io import read_allocation_file, dataframe_to_csv_bytes
from gb_features import build_base
from optimizer import predict_with_optimizer
from pure_gb import AllocationGBBundle

st.set_page_config(page_title="GB Allocation Optimizer", layout="wide")

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL = BASE_DIR / "model_bundle.pkl.gz"
MANIFEST_PATH = BASE_DIR / "streamlit_model_manifest.json"
PROCESSING_PATH = BASE_DIR / "processing_report.json"
TRAINING_JSON_PATH = BASE_DIR / "training_results.json"
TRAINING_MD_PATH = BASE_DIR / "TRAINING_RESULTS.md"


def load_json(path: Path, default: Any = None) -> Any:
    try:
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        pass
    return {} if default is None else default


@st.cache_resource(show_spinner=False)
def load_bundle(path: str) -> AllocationGBBundle:
    return AllocationGBBundle.load(path)


def save_upload(uploaded_file) -> Path:
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded_file.name).suffix)
    tmp.write(uploaded_file.getbuffer())
    tmp.close()
    return Path(tmp.name)


def normalize_final_alloc_for_display(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in ["Final Alloc.", "Final Alloc", "final_alloc", "FINAL ALLOC"]:
        if c in out.columns:
            out[c] = out[c].astype("object")
    return out


manifest = load_json(MANIFEST_PATH)
processing_report = load_json(PROCESSING_PATH)
training_results = load_json(TRAINING_JSON_PATH)

st.title("🎯 Gradient Boosting Allocation Optimizer")
st.caption(
    "Pure NumPy model scoring in Streamlit: separate Allocate/Review classifiers and FLM-count models, then a deterministic optimizer."
)

with st.sidebar:
    st.header("Model")
    uploaded_model = st.file_uploader("Optional: upload model_bundle.pkl.gz", type=["gz", "pkl"])
    model_path = save_upload(uploaded_model) if uploaded_model is not None else DEFAULT_MODEL

    if st.button("Reload model"):
        load_bundle.clear()

    st.divider()
    st.header("Prediction settings")
    eligible_only = st.checkbox("Only predict Allocate/Review rows", value=True)
    show_input_preview = st.checkbox("Show input preview", value=True)
    max_preview_rows = st.number_input("Preview rows", min_value=25, max_value=1000, value=100, step=25)

bundle = None
try:
    if model_path and model_path.exists():
        bundle = load_bundle(str(model_path))
        st.sidebar.success("Model loaded")
    else:
        st.sidebar.error("No model_bundle.pkl.gz found.")
except Exception as exc:
    st.sidebar.error(f"Model failed to load: {exc}")

# Quick model cards
if bundle is not None:
    m = bundle.metadata
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Training rows", f"{int(m.get('rows', 0)):,}")
    c2.metric("Model type", "Pure NumPy GB")
    c3.metric("Allocate threshold", m.get("allocate_threshold", ""))
    c4.metric("Review threshold", m.get("review_threshold", ""))


tabs = st.tabs(["Predict", "Model details", "Training results", "Deployment notes"])

with tabs[0]:
    st.subheader("Predict Final Alloc")
    upload = st.file_uploader("Upload allocation workbook or CSV", type=["csv", "xlsx", "xlsb"])

    if upload is not None:
        try:
            path = save_upload(upload)
            df = read_allocation_file(path)
            df = normalize_final_alloc_for_display(df)
            st.success(f"Loaded {len(df):,} rows and {len(df.columns):,} columns")

            try:
                base_check = build_base(df)
                section_counts = base_check["section_type"].value_counts().to_dict()
                eligible_count = int(base_check["section_type"].isin(["allocate", "review"]).sum())
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Allocate rows", int(section_counts.get("allocate", 0)))
                c2.metric("Review rows", int(section_counts.get("review", 0)))
                c3.metric("Eligible rows", eligible_count)
                c4.metric("Ignored rows", int(len(df) - eligible_count))
            except Exception:
                st.info("Column detection will run during prediction.")

            if show_input_preview:
                st.dataframe(df.head(int(max_preview_rows)), use_container_width=True)

            if st.button("Run Gradient Boosting Optimizer", type="primary", disabled=bundle is None):
                with st.status("Running prediction...", expanded=True) as status:
                    try:
                        status.write("Building features and detecting Allocate/Review rows...")
                        out, audit, summary = predict_with_optimizer(df, bundle, eligible_only=eligible_only)
                        out = normalize_final_alloc_for_display(out)
                        status.write("Validating constraints and preparing downloads...")
                        status.update(label="Prediction complete", state="complete")
                    except Exception as exc:
                        status.update(label="Prediction failed", state="error")
                        st.exception(exc)
                        st.code(traceback.format_exc())
                        st.stop()

                c1, c2, c3, c4, c5, c6 = st.columns(6)
                c1.metric("Rows", f"{summary.get('rows', 0):,}")
                c2.metric("Eligible", f"{summary.get('eligible_rows', 0):,}")
                c3.metric("Ignored", f"{summary.get('ignored_rows', 0):,}")
                c4.metric("Allocated", f"{summary.get('allocated_rows', 0):,}")
                c5.metric("Total Final Alloc", f"{summary.get('total_final_alloc', 0):,}")
                c6.metric("Cap violations", summary.get("alloc_rec_cap_violations", 0))

                st.subheader("Completed allocation preview")
                st.dataframe(out.head(300), use_container_width=True)

                st.subheader("Audit")
                if audit is not None and not audit.empty:
                    audit_view = audit.copy()
                    if "reason" in audit_view.columns:
                        reasons = sorted(audit_view["reason"].dropna().astype(str).unique().tolist())
                        selected_reasons = st.multiselect("Filter reason", reasons, default=reasons)
                        if selected_reasons:
                            audit_view = audit_view[audit_view["reason"].astype(str).isin(selected_reasons)]
                    if "section_type" in audit_view.columns:
                        sections = sorted(audit_view["section_type"].dropna().astype(str).unique().tolist())
                        selected_sections = st.multiselect("Filter section", sections, default=sections)
                        if selected_sections:
                            audit_view = audit_view[audit_view["section_type"].astype(str).isin(selected_sections)]
                    st.dataframe(audit_view.head(2000), use_container_width=True)
                else:
                    st.info("No eligible rows were predicted, so the audit is empty.")

                st.download_button(
                    "Download completed CSV",
                    dataframe_to_csv_bytes(out),
                    "completed_allocation.csv",
                    "text/csv",
                )
                st.download_button(
                    "Download audit CSV",
                    dataframe_to_csv_bytes(audit if audit is not None else pd.DataFrame()),
                    "gb_optimizer_audit.csv",
                    "text/csv",
                )
                st.download_button(
                    "Download summary JSON",
                    json.dumps(summary, indent=2).encode("utf-8"),
                    "prediction_summary.json",
                    "application/json",
                )
        except Exception as exc:
            st.exception(exc)

with tabs[1]:
    st.subheader("Model details")
    if bundle is None:
        st.info("Load a model bundle to view model details.")
    else:
        st.markdown("### Bundle metadata")
        st.json(bundle.metadata)
        st.markdown("### Models in bundle")
        st.write(", ".join(bundle.models.keys()))
        st.markdown("### Feature columns")
        features = bundle.feature_stats.get("feature_columns", [])
        st.write(f"Feature count: **{len(features)}**")
        st.dataframe(pd.DataFrame({"feature": features}), use_container_width=True)

    if manifest:
        st.markdown("### Streamlit model manifest")
        st.json(manifest)

with tabs[2]:
    st.subheader("Training and validation results")
    if processing_report:
        st.markdown("### Processing report")
        st.json(processing_report)
    if training_results:
        st.markdown("### Training results JSON")
        st.json(training_results)
    if TRAINING_MD_PATH.exists():
        st.markdown("### Training results markdown")
        st.markdown(TRAINING_MD_PATH.read_text(encoding="utf-8"))

with tabs[3]:
    st.markdown(
        """
### Deployment notes

This app is designed for Streamlit deployment without scikit-learn. The trained model is stored as `model_bundle.pkl.gz` and scored by the included pure NumPy model code.

Included hard constraints:

- Only Allocate/Review rows are predicted when enabled.
- Final allocation cannot exceed remaining Left DC / DC pool.
- Final allocation cannot exceed `Alloc. Rec. + 1 FLM`.
- Full allocations are FLM multiples.
- Below-FLM leftover allocation is limited to one qualifying row per budget group.
- Budget groups use Class + Line + raw-unit DC Avail bucket.

Required files for deployment:

```text
app.py
model_bundle.pkl.gz
pure_gb.py
optimizer.py
gb_features.py
data_io.py
schema.py
requirements.txt
runtime.txt
```
"""
    )
