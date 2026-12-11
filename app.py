from __future__ import annotations

from pathlib import Path
import io

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

APP_DIR = Path(__file__).parent
SAMPLE_PATH = APP_DIR / "data" / "sample_customers.csv"

st.set_page_config(
    page_title="Customer Segmentation Studio",
    page_icon="👥",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
.block-container {padding-top: 1.5rem; padding-bottom: 2rem;}
[data-testid="stMetric"] {background: #1118270a; padding: 14px 16px; border-radius: 12px;}
</style>
""", unsafe_allow_html=True)


def load_sample() -> pd.DataFrame:
    return pd.read_csv(SAMPLE_PATH)


def clean_column_names(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    result.columns = [
        str(col).strip().lower().replace(" ", "_").replace("-", "_")
        for col in result.columns
    ]
    return result


def prepare_features(df: pd.DataFrame, selected_features: list[str]):
    if len(selected_features) < 2:
        raise ValueError("Select at least two features for segmentation.")

    work = df[selected_features].copy()
    numeric_cols = work.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_cols = [col for col in selected_features if col not in numeric_cols]

    transformers = []
    if numeric_cols:
        numeric_pipeline = Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])
        transformers.append(("numeric", numeric_pipeline, numeric_cols))

    if categorical_cols:
        categorical_pipeline = Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ])
        transformers.append(("categorical", categorical_pipeline, categorical_cols))

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
    matrix = preprocessor.fit_transform(work)
    if matrix.shape[1] == 0:
        raise ValueError("The selected features do not contain usable values.")
    if not np.isfinite(matrix).all():
        raise ValueError("Some selected feature values could not be processed. Check the uploaded data.")
    return matrix, preprocessor, numeric_cols, categorical_cols


def profile_segments(data: pd.DataFrame, segment_col: str, features: list[str]) -> pd.DataFrame:
    numeric = data[features].select_dtypes(include=["number"]).columns.tolist()
    if numeric:
        profile = data.groupby(segment_col)[numeric].mean().round(2)
        profile.insert(0, "customer_count", data.groupby(segment_col).size())
        profile.insert(1, "customer_share_pct", (data.groupby(segment_col).size() / len(data) * 100).round(1))
        return profile.reset_index()
    counts = data.groupby(segment_col).size().rename("customer_count").reset_index()
    counts["customer_share_pct"] = (counts["customer_count"] / len(data) * 100).round(1)
    return counts


st.title("👥 Customer Segmentation Studio")
st.caption("Discover customer groups using clustering, explore their behavior, and export segment assignments.")

with st.sidebar:
    st.header("1. Customer data")
    source = st.radio("Choose dataset", ["Sample customers", "Upload CSV / Excel"])
    uploaded = None
    if source == "Upload CSV / Excel":
        uploaded = st.file_uploader("Upload customer data", type=["csv", "xlsx", "xls"])

if source == "Sample customers":
    raw_df = load_sample()
elif uploaded is not None:
    try:
        raw_df = pd.read_csv(uploaded) if uploaded.name.lower().endswith(".csv") else pd.read_excel(uploaded)
    except Exception as exc:
        st.error(f"Could not read the uploaded file: {exc}")
        st.stop()
else:
    st.info("Upload a CSV or Excel customer dataset, or choose the included sample dataset.")
    st.stop()

df = clean_column_names(raw_df)
if df.empty:
    st.error("The dataset contains no rows.")
    st.stop()

st.subheader("Dataset preview")
st.dataframe(df.head(10), use_container_width=True, hide_index=True)
st.caption(f"{len(df):,} customer records · {len(df.columns)} columns")

excluded_candidates = {"customer_id", "id", "customerid", "name", "email", "phone"}
available_features = [
    col for col in df.columns
    if col not in excluded_candidates and df[col].nunique(dropna=True) > 1
]
if len(available_features) < 2:
    st.error("At least two usable feature columns are needed. Add behavioral or demographic columns.")
    st.stop()

with st.sidebar:
    st.divider()
    st.header("2. Segmentation settings")
    default_features = [c for c in ["age", "annual_income", "spending_score", "purchase_frequency", "avg_order_value"] if c in available_features]
    if len(default_features) < 2:
        default_features = available_features[:min(5, len(available_features))]
    features = st.multiselect("Features used for clustering", available_features, default=default_features)
    k = st.slider("Number of customer segments (K)", min_value=2, max_value=10, value=4)
    random_state = st.number_input("Random seed", min_value=0, max_value=9999, value=42, step=1)
    run_button = st.button("Run customer segmentation", type="primary", use_container_width=True)

if not features:
    st.warning("Choose at least two features in the sidebar.")
    st.stop()

# Run once by default so the dashboard is useful immediately; button allows explicit reruns.
try:
    matrix, preprocessor, numeric_features, categorical_features = prepare_features(df, features)
    if len(df) <= k:
        st.error(f"At least {k + 1} customer rows are required for K={k}.")
        st.stop()

    model = KMeans(n_clusters=int(k), random_state=int(random_state), n_init=10)
    labels = model.fit_predict(matrix)
    results = df.copy()
    results["segment"] = [f"Segment {label + 1}" for label in labels]

    unique_labels = np.unique(labels)
    score = None
    if len(unique_labels) > 1 and len(df) > len(unique_labels) and len(df) <= 10000:
        score = float(silhouette_score(matrix, labels))
    elif len(df) > 10000:
        score = float(silhouette_score(matrix, labels, sample_size=5000, random_state=int(random_state)))

except Exception as exc:
    st.error(f"Segmentation could not be completed: {exc}")
    st.info("Try selecting different features, checking missing values, or reducing the number of segments.")
    st.stop()

counts = results["segment"].value_counts().sort_index()
avg_size = len(results) / k

m1, m2, m3, m4 = st.columns(4)
m1.metric("Customers analyzed", f"{len(results):,}")
m2.metric("Segments created", f"{k}")
m3.metric("Largest segment", f"{counts.max():,}")
m4.metric("Silhouette score", f"{score:.3f}" if score is not None else "N/A")

st.divider()
left, right = st.columns(2)
with left:
    st.subheader("Customer distribution")
    distribution = counts.rename_axis("segment").reset_index(name="customers")
    fig = px.bar(distribution, x="segment", y="customers", color="segment", text="customers",
                 labels={"segment": "Customer segment", "customers": "Customers"})
    fig.update_layout(showlegend=False, margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(fig, use_container_width=True)

with right:
    st.subheader("Segment visualization (PCA)")
    if matrix.shape[1] >= 2:
        coords = PCA(n_components=2, random_state=int(random_state)).fit_transform(matrix)
        scatter = pd.DataFrame({"PC1": coords[:, 0], "PC2": coords[:, 1], "segment": results["segment"].values})
        fig = px.scatter(scatter, x="PC1", y="PC2", color="segment", opacity=0.75,
                         labels={"PC1": "Principal component 1", "PC2": "Principal component 2"})
        fig.update_layout(margin=dict(l=10, r=10, t=20, b=10))
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("PCA visualization requires at least two encoded feature columns.")

st.subheader("Segment characteristics")
profile = profile_segments(results, "segment", features)
st.dataframe(profile, use_container_width=True, hide_index=True)

numeric_profile_cols = results[features].select_dtypes(include=["number"]).columns.tolist()
if numeric_profile_cols:
    selected_metric = st.selectbox("Compare segments by numeric feature", numeric_profile_cols)
    comparison = results.groupby("segment", as_index=False)[selected_metric].mean()
    fig = px.bar(comparison, x="segment", y=selected_metric, color="segment",
                 labels={selected_metric: selected_metric.replace("_", " ").title()})
    fig.update_layout(showlegend=False, margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(fig, use_container_width=True)

st.subheader("Customer-level segment assignments")
st.dataframe(results, use_container_width=True, hide_index=True)
csv_data = results.to_csv(index=False).encode("utf-8")
st.download_button(
    "⬇️ Download customer segments (CSV)",
    data=csv_data,
    file_name="customer_segment_assignments.csv",
    mime="text/csv",
)

with st.expander("Methodology and interpretation"):
    st.write("**Algorithm:** K-Means clustering.")
    st.write("**Preprocessing:** Numeric features are median-imputed and standardized. Categorical features are most-frequent-imputed and one-hot encoded.")
    st.write("**Visualization:** PCA projects the encoded feature space into two dimensions for exploration.")
    st.write("**Silhouette score:** A higher value generally indicates more separated clusters; use it alongside business context.")
    st.write("Segment numbers are labels, not rankings. Review the profile table to assign meaningful business names such as high-value, occasional, or price-sensitive customers.")
