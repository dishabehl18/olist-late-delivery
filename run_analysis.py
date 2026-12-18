"""Predicting late deliveries (and their root causes) on the Olist e-commerce dataset.

Pipeline:
  1. Load Olist CSVs into SQLite and build one row per delivered order with SQL.
  2. Clean data, engineer features that are KNOWN AT ORDER TIME (no leakage).
  3. Temporal train/test split (train = earlier orders, test = latest 20%).
  4. Compare baseline vs Logistic Regression vs Random Forest vs Gradient Boosting
     with forward-chaining (time-series) CV on the training period.
  5. Evaluate best model on the held-out later period, pick the decision threshold
     from out-of-fold predictions only, compute permutation importance.
  6. Root-cause analysis (late rate by month / distance / state, seller dispatch vs
     carrier transit time, effect on review score) and save plots + summary.

Usage:
    python run_analysis.py --data_dir data/olist
"""
import argparse
import sqlite3
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import TimeSeriesSplit, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
TABLES = {
    "olist_orders_dataset.csv": "orders",
    "olist_order_items_dataset.csv": "order_items",
    "olist_customers_dataset.csv": "customers",
    "olist_sellers_dataset.csv": "sellers",
    "olist_products_dataset.csv": "products",
    "olist_order_reviews_dataset.csv": "order_reviews",
    "olist_geolocation_dataset.csv": "geolocation",
}
NUM_FEATURES = [
    "est_days", "distance_km", "same_state", "n_items", "n_sellers", "total_price",
    "total_freight", "freight_ratio", "total_weight_g", "total_volume_cm3",
    "purchase_month", "purchase_dow", "purchase_hour",
    "seller_prior_n", "seller_prior_late_rate",
    "platform_late_rate_30d", "platform_n_30d",
]
CAT_FEATURES = ["customer_state", "seller_state", "category"]


# ----------------------------------------------------------------------------
# 1. Data loading (SQL)
# ----------------------------------------------------------------------------
def build_base_table(data_dir: Path, db_path: Path, sql_path: Path) -> pd.DataFrame:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()
    con = sqlite3.connect(db_path)
    for fname, table in TABLES.items():
        path = data_dir / fname
        if not path.exists():
            sys.exit(f"Missing {path}. Download the Olist dataset from Kaggle (see README).")
        print(f"  loading {fname} -> {table}")
        pd.read_csv(path).to_sql(table, con, index=False, chunksize=50_000)
    con.executescript(sql_path.read_text())
    df = pd.read_sql("SELECT * FROM analysis_base", con)
    con.close()
    return df


# ----------------------------------------------------------------------------
# 2. Cleaning + features
# ----------------------------------------------------------------------------
def haversine(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = (np.sin((p2 - p1) / 2) ** 2
         + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2)
    return 2 * r * np.arcsin(np.sqrt(a))


def clean(df: pd.DataFrame) -> pd.DataFrame:
    for c in ["purchase_ts", "carrier_ts", "delivered_ts", "estimated_ts"]:
        df[c] = pd.to_datetime(df[c], errors="coerce")
    n0 = len(df)
    df = df.dropna(subset=["purchase_ts", "delivered_ts", "estimated_ts"])
    df = df[df["delivered_ts"] > df["purchase_ts"]]
    df = df[df["estimated_ts"] > df["purchase_ts"]]
    print(f"  cleaning: {n0} -> {len(df)} orders")
    df = df.sort_values("purchase_ts").reset_index(drop=True)
    # Target: delivered after the estimated delivery date
    df["is_late"] = (df["delivered_ts"] > df["estimated_ts"]).astype(int)
    return df


def add_order_time_features(df: pd.DataFrame) -> pd.DataFrame:
    df["est_days"] = (df["estimated_ts"] - df["purchase_ts"]).dt.total_seconds() / 86400
    df["distance_km"] = haversine(df["cust_lat"], df["cust_lng"], df["sell_lat"], df["sell_lng"])
    df["same_state"] = (df["customer_state"] == df["seller_state"]).astype(int)
    df["freight_ratio"] = df["total_freight"] / df["total_price"].replace(0, np.nan)
    df["purchase_month"] = df["purchase_ts"].dt.month
    df["purchase_dow"] = df["purchase_ts"].dt.dayofweek
    df["purchase_hour"] = df["purchase_ts"].dt.hour
    return df


def add_seller_history(df: pd.DataFrame, prior_rate: float, smooth: float = 10.0) -> pd.DataFrame:
    """Seller's late rate using ONLY orders already DELIVERED before this order was placed.

    That is information a platform actually has at order time, so it is not leakage.
    The rate is smoothed toward `prior_rate` (computed on the training period only).
    """
    purchase = df["purchase_ts"].values
    delivered = df["delivered_ts"].values
    late = df["is_late"].values
    n_prior = np.zeros(len(df))
    late_prior = np.zeros(len(df))
    for _, idx in df.groupby("seller_id").indices.items():
        order = np.argsort(delivered[idx])
        d_sorted = delivered[idx][order]
        cum_late = np.cumsum(late[idx][order])
        k = np.searchsorted(d_sorted, purchase[idx], side="left")
        n_prior[idx] = k
        late_prior[idx] = np.where(k > 0, cum_late[np.maximum(k - 1, 0)], 0)
    df["seller_prior_n"] = n_prior
    df["seller_prior_late_rate"] = (late_prior + smooth * prior_rate) / (n_prior + smooth)
    return df


def add_platform_recent(df: pd.DataFrame, prior_rate: float, window_days: int = 30,
                        smooth: float = 50.0) -> pd.DataFrame:
    """Platform-wide late rate over the last `window_days`, using only orders already
    DELIVERED before this order was placed (known at order time, so no leakage).
    Captures regime shifts (e.g. holiday peaks, strikes) that a static model misses."""
    purchase = df["purchase_ts"].values
    order = np.argsort(df["delivered_ts"].values)
    d_sorted = df["delivered_ts"].values[order]
    cum = np.concatenate([[0], np.cumsum(df["is_late"].values[order])])
    hi = np.searchsorted(d_sorted, purchase, side="left")
    lo = np.searchsorted(d_sorted, purchase - np.timedelta64(window_days, "D"), side="left")
    n = hi - lo
    late = cum[hi] - cum[lo]
    df["platform_n_30d"] = n
    df["platform_late_rate_30d"] = (late + smooth * prior_rate) / (n + smooth)
    return df


# ----------------------------------------------------------------------------
# 3-5. Modeling
# ----------------------------------------------------------------------------
def make_pipeline(model) -> Pipeline:
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("sc", StandardScaler())]), NUM_FEATURES),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="missing")),
                          ("oh", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                               min_frequency=100, sparse_output=False))]),
         CAT_FEATURES),
    ])
    return Pipeline([("pre", pre), ("model", model)])


def get_models():
    return {
        "Baseline (predict prior)": DummyClassifier(strategy="prior"),
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=12,
                                                min_samples_leaf=20, class_weight="balanced",
                                                n_jobs=-1, random_state=SEED),
        "Gradient Boosting": HistGradientBoostingClassifier(class_weight="balanced",
                                                            random_state=SEED),
    }


def run_models(df, out, log):
    cutoff = df["purchase_ts"].quantile(0.8)
    train_mask = df["purchase_ts"] <= cutoff
    prior = df.loc[train_mask, "is_late"].mean()
    df = add_seller_history(df, prior_rate=prior)
    df = add_platform_recent(df, prior_rate=prior)

    train, test = df[train_mask], df[~train_mask]
    X_tr, y_tr = train[NUM_FEATURES + CAT_FEATURES], train["is_late"]
    X_te, y_te = test[NUM_FEATURES + CAT_FEATURES], test["is_late"]
    log(f"Temporal split at {cutoff:%Y-%m-%d}: train={len(train)} orders "
        f"(late rate {y_tr.mean():.3f}), test={len(test)} orders (late rate {y_te.mean():.3f})")

    # Forward-chaining CV: each fold trains on the past and validates on the next period,
    # which mimics deployment (random CV would mix old and new orders and look too optimistic).
    cv = TimeSeriesSplit(n_splits=5)
    rows, best_name, best_auc = [], None, -1
    for name, model in get_models().items():
        res = cross_validate(make_pipeline(model), X_tr, y_tr, cv=cv, n_jobs=1,
                             scoring={"roc_auc": "roc_auc", "pr_auc": "average_precision",
                                      "f1": "f1"})
        row = {"model": name,
               "cv_roc_auc": res["test_roc_auc"].mean(), "cv_roc_auc_std": res["test_roc_auc"].std(),
               "cv_pr_auc": res["test_pr_auc"].mean(), "cv_f1_at_0.5": res["test_f1"].mean()}
        rows.append(row)
        log(f"  CV {name:26s} ROC-AUC {row['cv_roc_auc']:.3f} (+/-{row['cv_roc_auc_std']:.3f})  "
            f"PR-AUC {row['cv_pr_auc']:.3f}")
        if row["cv_roc_auc"] > best_auc and not name.startswith("Baseline"):
            best_name, best_auc = name, row["cv_roc_auc"]
    pd.DataFrame(rows).to_csv(out / "cv_results.csv", index=False)
    log(f"Best model by CV ROC-AUC: {best_name}")

    # Decision threshold chosen on out-of-fold predictions (train period only)
    best = make_pipeline(get_models()[best_name])
    oof_y, oof_p = [], []
    for tr_i, va_i in cv.split(X_tr):
        m = make_pipeline(get_models()[best_name]).fit(X_tr.iloc[tr_i], y_tr.iloc[tr_i])
        oof_p.append(m.predict_proba(X_tr.iloc[va_i])[:, 1])
        oof_y.append(y_tr.iloc[va_i].values)
    oof_y, oof = np.concatenate(oof_y), np.concatenate(oof_p)
    prec, rec, thr = precision_recall_curve(oof_y, oof)
    f1s = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-9, None)
    threshold = float(thr[np.argmax(f1s)])

    best.fit(X_tr, y_tr)
    proba = best.predict_proba(X_te)[:, 1]
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_te, pred).ravel()
    log(f"\nHeld-out test (later period), model = {best_name}, threshold = {threshold:.3f}")
    log(f"  ROC-AUC {roc_auc_score(y_te, proba):.3f} | PR-AUC {average_precision_score(y_te, proba):.3f} "
        f"| precision {precision_score(y_te, pred):.3f} | recall {recall_score(y_te, pred):.3f} "
        f"| F1 {f1_score(y_te, pred):.3f}")
    log(f"  Confusion matrix [TN FP FN TP]: {tn} {fp} {fn} {tp}")
    log(f"  (A no-skill model has PR-AUC about equal to the late rate = {y_te.mean():.3f})")

    fpr, tpr, _ = roc_curve(y_te, proba)
    plt.figure(figsize=(5, 4.5))
    plt.plot(fpr, tpr, label=f"{best_name} (AUC {roc_auc_score(y_te, proba):.2f})")
    plt.plot([0, 1], [0, 1], "k--", label="No skill")
    plt.xlabel("False positive rate"); plt.ylabel("True positive rate")
    plt.title("ROC curve on held-out later period"); plt.legend(); plt.tight_layout()
    plt.savefig(out / "roc_curve.png", dpi=150); plt.close()

    # Permutation importance on raw features (test sample)
    samp = X_te.sample(min(5000, len(X_te)), random_state=SEED)
    imp = permutation_importance(best, samp, y_te.loc[samp.index], scoring="roc_auc",
                                 n_repeats=3, random_state=SEED, n_jobs=1)
    imp_df = (pd.DataFrame({"feature": samp.columns, "importance": imp.importances_mean})
              .sort_values("importance", ascending=False))
    imp_df.to_csv(out / "permutation_importance.csv", index=False)
    top = imp_df.head(12).iloc[::-1]
    plt.figure(figsize=(6, 4.5))
    plt.barh(top["feature"], top["importance"])
    plt.xlabel("Drop in ROC-AUC when shuffled"); plt.title("Top predictors of late delivery")
    plt.tight_layout(); plt.savefig(out / "feature_importance.png", dpi=150); plt.close()
    log("\nTop predictors (permutation importance, drop in ROC-AUC):")
    for _, r in imp_df.head(8).iterrows():
        log(f"  {r['feature']:24s} {r['importance']:.4f}")
    return df


# ----------------------------------------------------------------------------
# 6. Root-cause analysis
# ----------------------------------------------------------------------------
def bar(series, title, ylabel, path, rotate=0, horizontal=False):
    plt.figure(figsize=(8, 4))
    (series.plot.barh if horizontal else series.plot.bar)()
    plt.title(title)
    (plt.xlabel if horizontal else plt.ylabel)(ylabel)
    plt.xticks(rotation=rotate); plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


def root_cause(df, out, log):
    log("\n--- Root-cause analysis (descriptive, whole dataset) ---")
    log(f"Overall late rate: {df['is_late'].mean():.3%} of {len(df)} delivered orders")

    ym = df["purchase_ts"].dt.to_period("M").astype(str)
    g = df.groupby(ym)["is_late"].agg(["mean", "size"]).query("size >= 200")
    g.to_csv(out / "late_rate_by_month.csv")
    bar(g["mean"], "Late-delivery rate by purchase month", "Late rate", out / "late_by_month.png", 90)

    dist_bin = pd.qcut(df["distance_km"], 10, duplicates="drop")
    g = df.groupby(dist_bin, observed=True)["is_late"].mean()
    g.index = [f"{int(i.left)}-{int(i.right)}" for i in g.index]
    g.to_csv(out / "late_rate_by_distance.csv")
    bar(g, "Late rate by seller-customer distance (km, deciles)", "Late rate",
        out / "late_by_distance.png", 45)

    g = (df.groupby("customer_state")["is_late"].agg(["mean", "size"])
         .query("size >= 200").sort_values("mean"))
    g.to_csv(out / "late_rate_by_customer_state.csv")
    bar(g["mean"], "Late rate by customer state (>=200 orders)", "Late rate",
        out / "late_by_state.png", horizontal=True)

    g = (df.groupby("category")["is_late"].agg(["mean", "size"])
         .query("size >= 300").sort_values("mean", ascending=False))
    g.to_csv(out / "late_rate_by_category.csv")
    log("Highest late-rate categories (>=300 orders): "
        + ", ".join(f"{i} ({r['mean']:.1%})" for i, r in g.head(3).iterrows()))

    # Which stage causes the delay? seller dispatch vs carrier transit
    df["dispatch_days"] = (df["carrier_ts"] - df["purchase_ts"]).dt.total_seconds() / 86400
    df["transit_days"] = (df["delivered_ts"] - df["carrier_ts"]).dt.total_seconds() / 86400
    st = (df.groupby("is_late")[["dispatch_days", "transit_days", "est_days", "distance_km"]]
          .median().rename(index={0: "on_time", 1: "late"}))
    st.to_csv(out / "stage_medians.csv")
    log("\nMedian days by stage (seller dispatch = purchase->carrier pickup, "
        "transit = pickup->customer):\n" + st.round(2).to_string())
    st[["dispatch_days", "transit_days"]].plot.bar(stacked=True, figsize=(5, 4))
    plt.title("Median time by stage: late vs on-time"); plt.ylabel("days"); plt.xticks(rotation=0)
    plt.tight_layout(); plt.savefig(out / "stage_medians.png", dpi=150); plt.close()

    rv = df.dropna(subset=["review_score"]).groupby("is_late")["review_score"].agg(["mean", "size"])
    rv.index = ["on_time", "late"]
    rv.to_csv(out / "review_by_lateness.csv")
    log("\nAverage review score:\n" + rv.round(3).to_string())
    bar(rv["mean"], "Average review score: on-time vs late", "Mean review score (1-5)",
        out / "review_by_lateness.png")


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/olist", type=Path)
    ap.add_argument("--results_dir", default="results", type=Path)
    ap.add_argument("--db", default="data/olist.sqlite", type=Path)
    ap.add_argument("--sample", type=int, default=0, help="optional: subsample N orders (quick test)")
    args = ap.parse_args()
    args.results_dir.mkdir(parents=True, exist_ok=True)

    lines = []

    def log(msg=""):
        print(msg)
        lines.append(msg)

    print("Step 1: SQL dataset")
    df = build_base_table(args.data_dir, args.db, Path(__file__).parent / "sql" / "build_dataset.sql")
    print("Step 2: cleaning and features")
    df = add_order_time_features(clean(df))
    if args.sample:
        df = df.sample(min(args.sample, len(df)), random_state=SEED).sort_values("purchase_ts").reset_index(drop=True)
    print("Step 3-5: modeling")
    df = run_models(df, args.results_dir, log)
    print("Step 6: root-cause analysis")
    root_cause(df, args.results_dir, log)
    (args.results_dir / "summary.txt").write_text("\n".join(lines))
    print(f"\nDone. Outputs saved in {args.results_dir}/")


if __name__ == "__main__":
    main()
