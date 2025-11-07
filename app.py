
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, roc_curve, confusion_matrix)

st.set_page_config(page_title="Personal Loan Propensity — Universal Bank",
                   layout="wide")

@st.cache_data
def load_csv(file):
    df = pd.read_csv(file)
    df.columns = [c.strip().replace(" ", "_") for c in df.columns]
    return df

def ensure_columns(df):
    needed = ["ID","Personal_Loan","Age","Experience","Income","ZIP_Code","Family",
              "CCAvg","Education","Mortgage","Securities_Account","CD_Account",
              "Online","CreditCard"]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        st.warning(f"Missing columns detected: {missing}.")
    return df

def decile_labels(n=10):
    return [f"D{d}" for d in range(1, n+1)]

def rate(series):
    return float(series.mean()) if len(series)>0 else np.nan

def binned_rate(df, by_col, target="Personal_Loan", bins=10):
    x = df[by_col]
    q = pd.qcut(x.rank(method="first"), q=bins, labels=decile_labels(bins))
    g = df.groupby(q)[target].apply(rate).reset_index(name="accept_rate")
    g["group"] = g[q.name].astype(str)
    return g[["group","accept_rate"]]

def confusion_matrix_plot(y_true, y_pred, title="Confusion Matrix"):
    cm = confusion_matrix(y_true, y_pred, labels=[0,1])
    fig, ax = plt.subplots()
    im = ax.imshow(cm, cmap="viridis")
    for (i, j), val in np.ndenumerate(cm):
        ax.text(j, i, f"{val}", ha="center", va="center", color="w")
    ax.set_xticks([0,1]); ax.set_yticks([0,1])
    ax.set_xticklabels(["Pred 0","Pred 1"]); ax.set_yticklabels(["True 0","True 1"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    st.pyplot(fig)

def feature_importance_plot(clf, feature_names, title):
    if not hasattr(clf, "feature_importances_"):
        st.info("This model does not expose feature_importances_.")
        return
    imps = clf.feature_importances_
    order = np.argsort(imps)[::-1]
    fig, ax = plt.subplots(figsize=(10,5))
    ax.bar(range(len(imps)), imps[order])
    ax.set_xticks(range(len(imps)))
    ax.set_xticklabels(np.array(feature_names)[order], rotation=90)
    ax.set_ylabel("Importance")
    ax.set_title(title)
    st.pyplot(fig)

def model_metrics(y_true, proba, y_pred):
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1-Score": f1_score(y_true, y_pred, zero_division=0),
        "AUC": roc_auc_score(y_true, proba)
    }

def cv_auc(model, X, y, folds=5, seed=42):
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    aucs = []
    for tr_idx, te_idx in skf.split(X, y):
        X_tr, X_te = X.iloc[tr_idx], X.iloc[te_idx]
        y_tr, y_te = y.iloc[tr_idx], y.iloc[te_idx]
        m = model.__class__(**model.get_params())
        m.fit(X_tr, y_tr)
        if hasattr(m, "predict_proba"):
            proba = m.predict_proba(X_te)[:,1]
        else:
            dfv = m.decision_function(X_te)
            proba = (dfv - dfv.min())/(dfv.max()-dfv.min()+1e-9)
        aucs.append(roc_auc_score(y_te, proba))
    return float(np.mean(aucs))

st.sidebar.header("Data")
st.sidebar.caption("If you don't upload a file, the app tries to load 'UniversalBank.csv' from the working directory.")
up = st.sidebar.file_uploader("Upload Universal Bank CSV", type=["csv"])

if up is not None:
    df = load_csv(up)
else:
    try:
        df = load_csv("UniversalBank.csv")
    except Exception:
        st.error("No dataset found. Please upload the CSV to proceed.")
        st.stop()

df = ensure_columns(df)

st.sidebar.subheader("Train/Test Split")
test_size = st.sidebar.slider("Test size", 0.1, 0.4, 0.2, 0.05)
random_state = st.sidebar.number_input("Random state", value=42, step=1)

target_col = "Personal_Loan"
X = df.drop(columns=["ID", target_col], errors="ignore")
y = df[target_col]

from sklearn.utils.validation import check_random_state
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size,
                                                    random_state=random_state, stratify=y)

tab1, tab2, tab3 = st.tabs(["📊 Customer Insights (5 complex charts)",
                            "🤖 Train & Evaluate Models",
                            "📤 Predict on New Data"])

with tab1:
    st.subheader("Customer Insights to Improve Conversion")
    c1, c2 = st.columns(2)

    with c1:
        st.markdown("**1) Acceptance Rate by Income Decile**")
        g = binned_rate(df, "Income", target_col, bins=10)
        fig, ax = plt.subplots()
        ax.bar(g["group"], g["accept_rate"]); ax.set_ylim(0,1)
        ax.set_xlabel("Income Decile"); ax.set_ylabel("Acceptance Rate")
        ax.set_title("Higher income → higher propensity")
        st.pyplot(fig)

    with c2:
        st.markdown("**2) Acceptance Rate by CCAvg Decile**")
        g2 = binned_rate(df, "CCAvg", target_col, bins=10)
        fig2, ax2 = plt.subplots()
        ax2.bar(g2["group"], g2["accept_rate"]); ax2.set_ylim(0,1)
        ax2.set_xlabel("CCAvg Decile"); ax2.set_ylabel("Acceptance Rate")
        ax2.set_title("High spenders respond more")
        st.pyplot(fig2)

    c3, c4 = st.columns(2)
    with c3:
        st.markdown("**3) Heatmap: Income Bin × Education (Acceptance Rate)**")
        inc_bins = pd.qcut(df["Income"].rank(method="first"), q=8)
        pivot = df.assign(inc_bin=inc_bins).pivot_table(index="inc_bin", columns="Education",
                                                        values=target_col, aggfunc="mean")
        fig3, ax3 = plt.subplots()
        im = ax3.imshow(pivot.values, aspect="auto")
        ax3.set_xticks(range(len(pivot.columns))); ax3.set_xticklabels(pivot.columns)
        ax3.set_yticks(range(len(pivot.index))); ax3.set_yticklabels([str(i) for i in pivot.index])
        ax3.set_xlabel("Education (1=UG,2=G,3=Adv)"); ax3.set_ylabel("Income Bin")
        ax3.set_title("Cluster hot-spots")
        fig3.colorbar(im, ax=ax3, fraction=0.046, pad=0.04)
        st.pyplot(fig3)

    with c4:
        st.markdown("**4) Age vs Acceptance (Smoothed line)**")
        tmp = df[["Age", target_col]].sort_values("Age")
        win = max(5, int(len(tmp)*0.03))
        tmp["smooth_rate"] = tmp[target_col].rolling(win, min_periods=1).mean()
        fig4, ax4 = plt.subplots()
        ax4.plot(tmp["Age"], tmp["smooth_rate"]); ax4.set_ylim(0,1)
        ax4.set_xlabel("Age"); ax4.set_ylabel("Acceptance Rate (rolling)")
        ax4.set_title("Life-stage receptivity")
        st.pyplot(fig4)

    st.markdown("**5) Acceptance Composition by CD Account (Stacked)**")
    ct = pd.crosstab(df["CD_Account"], df[target_col], normalize="index")
    fig5, ax5 = plt.subplots()
    bottom = np.zeros(len(ct))
    labels = list(ct.columns); x = np.arange(len(ct))
    for i, lab in enumerate(labels):
        ax5.bar(x, ct[lab].values, bottom=bottom, label=f"Loan={lab}")
        bottom += ct[lab].values
    ax5.set_xticks(x); ax5.set_xticklabels(ct.index.astype(str))
    ax5.set_xlabel("CD_Account (0/1)"); ax5.set_ylabel("Proportion")
    ax5.set_title("CD holders convert more"); ax5.legend()
    st.pyplot(fig5)

with tab2:
    st.subheader("Train & Evaluate (DT, RF, GBT)")
    cols = st.columns(3)
    with cols[0]:
        max_depth = st.number_input("Decision Tree: max_depth (0=None)", value=0, min_value=0, step=1)
    with cols[1]:
        n_estimators = st.number_input("Random Forest: n_estimators", value=200, min_value=50, step=50)
    with cols[2]:
        gb_learning_rate = st.number_input("GB Trees: learning_rate", value=0.1, format="%.2f", step=0.05)

    if st.button("Run All Models"):
        dt = DecisionTreeClassifier(random_state=random_state, max_depth=(None if max_depth==0 else max_depth))
        rf = RandomForestClassifier(random_state=random_state, n_estimators=int(n_estimators))
        gb = GradientBoostingClassifier(random_state=random_state, learning_rate=float(gb_learning_rate))

        models = {"Decision Tree": dt, "Random Forest": rf, "Gradient Boosted Trees": gb}

        results = {}
        roc_curves = {}

        for name, mdl in models.items():
            mdl.fit(X_train, y_train)
            if hasattr(mdl, "predict_proba"):
                proba_tr = mdl.predict_proba(X_train)[:,1]
                proba_te = mdl.predict_proba(X_test)[:,1]
            else:
                df_tr = mdl.decision_function(X_train)
                df_te = mdl.decision_function(X_test)
                proba_tr = (df_tr - df_tr.min())/(df_tr.max()-df_tr.min()+1e-9)
                proba_te = (df_te - df_te.min())/(df_te.max()-df_te.min()+1e-9)
            pred_tr = (proba_tr>=0.5).astype(int)
            pred_te = (proba_te>=0.5).astype(int)

            met_te = {
                "Accuracy": accuracy_score(y_test, pred_te),
                "Precision": precision_score(y_test, pred_te, zero_division=0),
                "Recall": recall_score(y_test, pred_te, zero_division=0),
                "F1-Score": f1_score(y_test, pred_te, zero_division=0),
                "AUC": roc_auc_score(y_test, proba_te)
            }
            met_tr = {
                "Accuracy": accuracy_score(y_train, pred_tr)
            }
            cvauc = cv_auc(mdl, X, y, folds=5, seed=random_state)

            results[name] = {
                "Training Accuracy": met_tr["Accuracy"],
                "Testing Accuracy": met_te["Accuracy"],
                "Precision": met_te["Precision"],
                "Recall": met_te["Recall"],
                "F1-Score": met_te["F1-Score"],
                "AUC Value": met_te["AUC"],
                "CV AUC (5-fold)": cvauc
            }

            fpr, tpr, _ = roc_curve(y_test, proba_te)
            roc_curves[name] = (fpr, tpr, met_te["AUC"])
            models[name] = mdl

        st.markdown("### Performance Summary")
        perf_df = pd.DataFrame(results).T.round(4)
        st.dataframe(perf_df, use_container_width=True)

        st.markdown("### ROC Curves (Test Set)")
        fig, ax = plt.subplots()
        colors = ["C0","C1","C2"]
        for i, (name, (fpr, tpr, aucv)) in enumerate(roc_curves.items()):
            ax.plot(fpr, tpr, label=f"{name} (AUC={aucv:.3f})", color=colors[i%3])
        ax.plot([0,1],[0,1],"--")
        ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
        ax.set_title("ROC Comparison"); ax.legend()
        st.pyplot(fig)

        st.markdown("### Confusion Matrices")
        for name, mdl in models.items():
            if hasattr(mdl, "predict_proba"):
                proba_tr = mdl.predict_proba(X_train)[:,1]
            else:
                df_tr = mdl.decision_function(X_train)
                proba_tr = (df_tr - df_tr.min())/(df_tr.max()-df_tr.min()+1e-9)
            pred_tr = (proba_tr>=0.5).astype(int)
            confusion_matrix_plot(y_train, pred_tr, f"{name} — Training")

            if hasattr(mdl, "predict_proba"):
                proba_te = mdl.predict_proba(X_test)[:,1]
            else:
                df_te = mdl.decision_function(X_test)
                proba_te = (df_te - df_te.min())/(df_te.max()-df_te.min()+1e-9)
            pred_te = (proba_te>=0.5).astype(int)
            confusion_matrix_plot(y_test, pred_te, f"{name} — Testing")

        st.markdown("### Feature Importances")
        for name, mdl in models.items():
            feature_importance_plot(mdl, X.columns.tolist(), f"{name} — Feature Importances")

        best_name = max(results.items(), key=lambda kv: kv[1]["AUC Value"])[0]
        st.success(f"Best model by Test AUC: {best_name}")
        st.session_state["best_model_name"] = best_name
        st.session_state["best_model"] = models[best_name]
        st.session_state["feature_names"] = X.columns.tolist()

with tab3:
    st.subheader("Upload New Data & Score")
    algo = st.selectbox("Choose model for scoring",
                        ["Use best model from Tab 2 (if available)", "Decision Tree", "Random Forest", "Gradient Boosted Trees"])
    new_up = st.file_uploader("Upload new CSV to score", type=["csv"], key="score_uploader")

    if new_up is not None:
        new_df = load_csv(new_up)
        new_df = ensure_columns(new_df)

        if algo == "Use best model from Tab 2 (if available)" and "best_model" in st.session_state:
            clf = st.session_state["best_model"]
            feats = st.session_state.get("feature_names", [c for c in new_df.columns if c not in ["ID","Personal_Loan"]])
        else:
            if algo == "Decision Tree":
                clf = DecisionTreeClassifier(random_state=random_state)
            elif algo == "Random Forest":
                clf = RandomForestClassifier(random_state=random_state, n_estimators=200)
            else:
                clf = GradientBoostingClassifier(random_state=random_state)
            clf.fit(X, y)
            feats = X.columns.tolist()

        X_new = new_df[feats].copy()
        if hasattr(clf, "predict_proba"):
            proba = clf.predict_proba(X_new)[:,1]
        else:
            dfv = clf.decision_function(X_new)
            proba = (dfv - dfv.min())/(dfv.max()-dfv.min()+1e-9)
        pred = (proba>=0.5).astype(int)

        out = new_df.copy()
        out["Predicted_Personal_Loan"] = pred
        out["Probability"] = proba

        st.markdown("### Preview of Scored Data")
        st.dataframe(out.head(50), use_container_width=True)

        csv = out.to_csv(index=False).encode("utf-8")
        st.download_button("Download Scored CSV", data=csv, file_name="scored_universal_bank.csv", mime="text/csv")
    else:
        st.info("Upload a CSV file to score.")
