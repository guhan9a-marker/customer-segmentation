# Customer Segmentation Studio

A deployable Streamlit application that groups customers based on behavioral and demographic attributes using K-Means clustering.

## Features

- Upload customer data from CSV or Excel.
- Included synthetic sample customer dataset.
- Select numeric and categorical features for clustering.
- Configure the number of clusters (K) and random seed.
- Automatic preprocessing: missing-value imputation, numeric scaling, categorical one-hot encoding.
- K-Means clustering with silhouette score.
- Customer segment distribution and PCA scatter plot.
- Segment profile table and numeric feature comparison.
- Export customer-level segment assignments to CSV.

## Quick start

Requires Python 3.10 or newer.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

Open the local URL printed by Streamlit (normally http://localhost:8501).

## Input data

Upload `.csv`, `.xlsx`, or `.xls` files. Each row should represent one customer.

Recommended columns include:
- `customer_id` (identifier; excluded from clustering by default)
- `age`
- `gender`
- `annual_income`
- `spending_score`
- `purchase_frequency`
- `avg_order_value`
- `preferred_category`
- `region`

The app normalizes column names to lowercase with underscores. It automatically excludes common identifier fields (`customer_id`, `id`, `customerid`, `name`, `email`, `phone`) from the feature choices.

You can use your own column names: select the appropriate usable columns in the sidebar.

## Methodology

1. Choose features that represent customer behavior or demographics.
2. Numeric values are median-imputed and standardized.
3. Categorical values are mode-imputed and one-hot encoded.
4. K-Means creates the requested number of segments.
5. PCA provides a two-dimensional exploratory visualization.
6. Segment profiles help translate cluster numbers into actionable customer groups.

Cluster labels are arbitrary. Interpret them using the segment profile, not the segment number. K-Means is sensitive to feature selection and K; compare several values and validate findings with business knowledge.

## Deploy on Streamlit Community Cloud

1. Push this project to a GitHub repository.
2. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/).
3. Create an app and select the repository and branch.
4. Set the main file path to `app.py`.
5. Deploy. Dependencies are installed from `requirements.txt`.

## Docker

```bash
docker build -t customer-segmentation .
docker run --rm -p 8501:8501 customer-segmentation
```

Open http://localhost:8501.

## Project structure

```text
customer_segmentation_project/
├── app.py
├── requirements.txt
├── README.md
├── Dockerfile
├── .gitignore
└── data/
    └── sample_customers.csv
```

## Data privacy

The sample dataset is synthetic. Do not upload personally identifiable customer information to a public demo deployment. Use anonymized or approved datasets and follow your organization's privacy requirements.
