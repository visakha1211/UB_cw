
# Streamlit App — Personal Loan Propensity (Universal Bank)

**How to deploy on Streamlit Cloud**
1. Create a GitHub repo and upload these files to the root (no folders).
2. (Optional) Add `UniversalBank.csv` to the root so the app runs without uploading.
3. On Streamlit Cloud, set **Main file** to `app.py`.
4. Launch!

**Tabs**
- **Customer Insights (5 charts)**: deciles, heatmap, age trend, CD composition.
- **Train & Evaluate**: Decision Tree, Random Forest, Gradient Boosted Trees; metrics table; ROC; confusion matrices; feature importances; 5-fold CV AUC.
- **Predict**: Upload CSV, score, download with predicted label & probability.

**Note**
- No pinned versions in `requirements.txt` to minimize dependency conflicts.
