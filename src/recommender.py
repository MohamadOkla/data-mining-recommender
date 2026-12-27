"""Shared logic for the notebooks and the Streamlit app: rules, recommendations, updates, segments."""
import math
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import apriori, fpgrowth, association_rules

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed"
BASKET, NEW, MODEL = DATA / "basket.csv", DATA / "new_transactions.csv", DATA / "segment_model.joblib"
COLS = ["InvoiceNo", "StockCode", "Description", "Quantity", "InvoiceDate", "UnitPrice", "TotalPrice", "CustomerID"]
RFM_COLS = ["Recency", "Frequency", "Monetary", "TotalItems", "UniqueProducts"]


def load_transactions():
    frames = [pd.read_csv(p, usecols=COLS, dtype={"InvoiceNo": str, "StockCode": str, "CustomerID": str},
                          parse_dates=["InvoiceDate"]) for p in (BASKET, NEW) if p.exists()]
    return pd.concat(frames, ignore_index=True)


def basket_matrix(df, min_support, window=None):
    if window:
        last = df.groupby("InvoiceNo")["InvoiceDate"].max().nlargest(window).index
        df = df[df["InvoiceNo"].isin(last)]
    df = df.drop_duplicates(["InvoiceNo", "Description"])
    n = df["InvoiceNo"].nunique()
    rows_all = pd.Series(np.arange(n), index=df["InvoiceNo"].unique())
    counts = df["Description"].value_counts()
    df = df[df["Description"].isin(counts[counts >= min_support * n].index)]
    cols, items = pd.factorize(df["Description"])
    values = np.zeros((n, len(items)), dtype=bool)
    values[rows_all[df["InvoiceNo"]].to_numpy(), cols] = True
    return pd.DataFrame(values, columns=items)


def prune_redundant(rules):
    """Drop a rule when a shorter antecedent gives the same consequent with no lower confidence."""
    best = {(r.antecedents, r.consequents): r.confidence for r in rules.itertuples()}
    keep = [not any(c == r.consequents and a < r.antecedents and conf >= r.confidence
                    for (a, c), conf in best.items()) if len(r.antecedents) > 1 else True
            for r in rules.itertuples()]
    return rules[keep]


def mine_rules(matrix, min_support=0.015, min_confidence=0.3, algorithm=fpgrowth, prune=True):
    extra = {"low_memory": True} if algorithm is apriori else {}
    itemsets = algorithm(matrix, min_support=min_support, use_colnames=True, max_len=3, **extra)
    columns = ["antecedents", "consequents", "support", "confidence", "lift"]
    if itemsets.empty:
        return itemsets, pd.DataFrame(columns=columns)
    rules = association_rules(itemsets, metric="confidence", min_threshold=min_confidence)
    rules = rules[rules["lift"] > 1][columns]
    if prune:
        rules = prune_redundant(rules)
    return itemsets, rules.sort_values(["lift", "confidence"], ascending=False).reset_index(drop=True)


def recommend(cart, rules, k=5, owned=(), boost=None):
    """Rank by confidence * log(1 + lift) * (1 + support), optionally weighted by segment popularity."""
    cart, skip, found = set(cart), set(cart) | set(owned), {}
    for r in rules.itertuples():
        if not r.antecedents <= cart:
            continue
        for item in r.consequents - skip:
            score = r.confidence * math.log1p(r.lift) * (1 + r.support)
            if boost:
                score *= 1 + boost.get(item, 0)
            if item not in found or score > found[item]["score"]:
                found[item] = {"product": item, "score": score, "support": r.support,
                               "confidence": r.confidence, "lift": r.lift,
                               "because": ", ".join(sorted(r.antecedents))}
    return sorted(found.values(), key=lambda x: -x["score"])[:k]


def rfm_table(df):
    df = df.dropna(subset=["CustomerID"])
    ref = df["InvoiceDate"].max() + pd.Timedelta(days=1)
    rfm = df.groupby("CustomerID").agg(
        Last=("InvoiceDate", "max"), Frequency=("InvoiceNo", "nunique"), Monetary=("TotalPrice", "sum"),
        TotalItems=("Quantity", "sum"), UniqueProducts=("StockCode", "nunique"))
    rfm["Recency"] = (ref - rfm.pop("Last")).dt.days
    return rfm[RFM_COLS]


def segment_customers(df):
    """Assign every customer to a saved K-Means segment using the current transactions."""
    model = joblib.load(MODEL)
    rfm = rfm_table(df)
    x = model["pca"].transform(model["scaler"].transform(np.log1p(rfm[RFM_COLS])))
    rfm["Segment"] = [model["names"][c] for c in model["kmeans"].predict(x)]
    return rfm


def popularity(df, customers):
    """Share of a customer group's invoices that contain each product."""
    part = df[df["CustomerID"].isin(customers)].drop_duplicates(["InvoiceNo", "Description"])
    return (part["Description"].value_counts() / max(part["InvoiceNo"].nunique(), 1)).to_dict()


def add_transaction(items, history, customer_id=None):
    now = pd.Timestamp.now()
    info = history.drop_duplicates("Description", keep="last").set_index("Description")
    rows = pd.DataFrame({
        "InvoiceNo": f"NEW{now:%Y%m%d%H%M%S%f}", "StockCode": info.loc[list(items), "StockCode"].values,
        "Description": list(items), "Quantity": 1, "InvoiceDate": now,
        "UnitPrice": info.loc[list(items), "UnitPrice"].values,
        "TotalPrice": info.loc[list(items), "UnitPrice"].values, "CustomerID": customer_id})
    rows[COLS].to_csv(NEW, mode="a", header=not NEW.exists(), index=False)
