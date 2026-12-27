import sys
import time
from pathlib import Path
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))
from src import recommender as rec

REP = ROOT / "report"
st.set_page_config(page_title="نظام التوصية الديناميكي", page_icon="🛒", layout="wide")


@st.cache_data(show_spinner="جاري تحميل البيانات...")
def load(stamp):
    return rec.load_transactions()


@st.cache_data(show_spinner="جاري استخراج القواعد...")
def mine(stamp, support, confidence, window):
    start = time.time()
    rules = rec.mine_rules(rec.basket_matrix(load(stamp), support, window), support, confidence)[1]
    return rules, time.time() - start


@st.cache_data(show_spinner="جاري تحليل الزبائن...")
def segments(stamp):
    return rec.segment_customers(load(stamp))


def csv(name):
    path = REP / f"{name}.csv"
    return pd.read_csv(path) if path.exists() else None


if not rec.BASKET.exists() or not rec.MODEL.exists():
    st.error("شغّل الـ notebooks من 01 إلى 05 أولاً.")
    st.stop()

stamp = rec.NEW.stat().st_mtime if rec.NEW.exists() else 0
df = load(stamp)

st.sidebar.header("إعدادات القواعد")
support = st.sidebar.slider("Support", 0.01, 0.05, 0.015, 0.005, format="%.3f")
confidence = st.sidebar.slider("Confidence", 0.1, 0.9, 0.3, 0.05)
window = st.sidebar.number_input("Sliding Window: آخر N فاتورة (0 = الكل)", 0, 50000, 0, 1000) or None
rules, seconds = mine(stamp, support, confidence, window)
seg = segments(stamp)

customer = st.sidebar.selectbox("الزبون", ["زائر"] + sorted(seg.index))
new_only = st.sidebar.checkbox("اقتراح منتجات لم يشترها من قبل", True)
customer_id = None if customer == "زائر" else customer
owned, boost = set(), None
if customer_id:
    name = seg.loc[customer_id, "Segment"]
    st.sidebar.info(f"مجموعة الزبون: {name}")
    boost = rec.popularity(df, seg.index[seg["Segment"] == name])
    if new_only:
        owned = set(df.loc[df["CustomerID"] == customer_id, "Description"])

cart = st.session_state.setdefault("cart", [])
popular = df["Description"].value_counts().index.tolist()
price = df.drop_duplicates("Description", keep="last").set_index("Description")["UnitPrice"]

st.title("🛒 نظام التوصية الديناميكي")
store, people, compare, quality, dash = st.tabs(["المتجر", "الزبائن", "مقارنة الخوارزميات", "تقييم التوصيات", "لوحة التحكم"])

with store:
    product = st.selectbox("ابحث عن منتج", popular, format_func=lambda p: f"{p} — £{price[p]:.2f}")
    if st.button("أضف إلى السلة", type="primary") and product not in cart:
        cart.append(product)
        st.rerun()

    left, right = st.columns([2, 3])
    with left:
        st.subheader(f"السلة ({len(cart)})")
        for item in list(cart):
            text, remove = st.columns([5, 1])
            text.write(item)
            if remove.button("✕", key=f"del_{item}"):
                cart.remove(item)
                st.rerun()
        if st.button("إتمام الشراء", disabled=not cart):
            try:
                before = {(r.antecedents, r.consequents) for r in rules.itertuples()}
                old = [x["product"] for x in rec.recommend(cart, rules, owned=owned, boost=boost)]
                start = time.time()
                rec.add_transaction(cart, df, customer_id)
                stamp = rec.NEW.stat().st_mtime
                updated = mine(stamp, support, confidence, window)[0]
                segments(stamp)
                after = {(r.antecedents, r.consequents) for r in updated.itertuples()}
                st.session_state.update_info = {
                    "seconds": time.time() - start, "added": len(after - before), "removed": len(before - after),
                    "before": old, "after": [x["product"] for x in rec.recommend(cart, updated, owned=owned, boost=boost)]}
                st.session_state.cart = []
                st.rerun()
            except (OSError, KeyError, ValueError) as error:
                st.error(f"تعذر حفظ العملية: {error}")
    with right:
        st.subheader("قد يعجبك أيضاً")
        found = rec.recommend(cart, rules, owned=owned, boost=boost)
        for x in found:
            with st.container(border=True):
                st.markdown(f"**{x['product']}** — £{price.get(x['product'], 0):.2f}")
                st.caption(f"لأنك أضفت: {x['because']}")
                st.caption(f"Support {x['support']:.1%} | Confidence {x['confidence']:.0%} | Lift {x['lift']:.1f}")
        if not found:
            st.caption("لا توجد قاعدة مطابقة، هذه الأكثر مبيعاً:")
            for item in [p for p in popular if p not in cart and p not in owned][:5]:
                st.write("•", item)

    info = st.session_state.get("update_info")
    if info:
        st.divider()
        st.subheader("أثر آخر تحديث")
        a, b, c = st.columns(3)
        a.metric("زمن التحديث (ثانية)", f"{info['seconds']:.1f}")
        b.metric("قواعد جديدة", info["added"])
        c.metric("قواعد اختفت", info["removed"])
        st.write("**التوصيات قبل:**", "، ".join(info["before"]) or "لا يوجد")
        st.write("**التوصيات بعد:**", "، ".join(info["after"]) or "لا يوجد")

with people:
    st.bar_chart(seg["Segment"].value_counts())
    st.dataframe(seg.groupby("Segment")[rec.RFM_COLS].median().round(1))
    st.scatter_chart(seg, x="Recency", y="Frequency", color="Segment")
    if customer_id:
        st.subheader(f"مؤشرات الزبون {customer_id}")
        for col, label, value in zip(st.columns(3), ["Recency", "Frequency", "Monetary"], seg.loc[customer_id, rec.RFM_COLS[:3]]):
            col.metric(label, f"{value:,.0f}")

with compare:
    for title, name in [("التجميع", "clustering_scores"), ("قواعد الارتباط", "rules_compare"), ("تأثير Contamination", "contamination")]:
        table = csv(name)
        if table is not None:
            st.subheader(title)
            st.dataframe(table, hide_index=True)

with quality:
    table = csv("evaluation")
    if table is None:
        st.info("شغّل 05_evaluation أولاً.")
    else:
        st.caption("تقييم على تقسيم زمني 80/20 ناتج عن notebook 05، ولا يتغير مع مشتريات التطبيق.")
        st.dataframe(table, hide_index=True)
        for metric in ["precision", "recall", "hit_rate"]:
            st.subheader(metric)
            st.bar_chart(table.pivot(index="method", columns="K", values=metric).rename(columns=str), stack=False)

with dash:
    a, b, c, d = st.columns(4)
    a.metric("الفواتير", f"{df['InvoiceNo'].nunique():,}")
    b.metric("المنتجات", f"{df['Description'].nunique():,}")
    c.metric("القواعد الحالية", len(rules))
    d.metric("زمن الاستخراج (ثانية)", f"{seconds:.1f}")
    st.subheader("أكثر المنتجات تكراراً")
    st.bar_chart(df["Description"].value_counts().head(10), horizontal=True)
    st.subheader("الفواتير الشهرية")
    st.line_chart(df.drop_duplicates("InvoiceNo").set_index("InvoiceDate").resample("MS").size())
    st.subheader("أقوى القواعد")
    view = rules.head(30).copy()
    for col in ("antecedents", "consequents"):
        view[col] = view[col].map(", ".join)
    st.dataframe(view, hide_index=True)
