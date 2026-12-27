# Dynamic Recommendation System (Data Mining Project)

## الفكرة والأهداف
نظام توصية ديناميكي يعتمد على سلة المشتريات وسلوك العملاء: يقترح منتجات، ويشرح السبب، ويتحدث مع المشتريات الجديدة.

## البيانات
Online Retail (Kaggle: tunguz/online-retail). ضع `Online_Retail.csv` في `data/raw/`.

## التشغيل (Windows)
```
python -m venv venv
venv\Scripts\activate
python -m pip install -r requirements.txt
```
ثم شغّل الـ notebooks بالترتيب (Restart & Run All): 01 ← 05، ثم:
```
streamlit run app/app.py
```

## المراحل والخوارزميات
| الملف | المحتوى | الخوارزميات |
|---|---|---|
| 01_preprocessing | استكشاف وتنظيف وترميز وتقييس | log1p, StandardScaler |
| 02_anomaly_pca | كشف الشذوذ وتقليل الأبعاد | Isolation Forest, PCA |
| 03_clustering | تجميع العملاء والمنتجات | K-Means, Hierarchical (Ward) |
| 04_association_rules | القواعد والشبكة والنافذة المنزلقة | Apriori, FP-Growth |
| 05_evaluation | تقييم التوصيات بتقسيم زمني | Precision@K, Recall@K, HitRate@K |
| src/recommender.py | القواعد والتوصية والتحديث المشترك | |
| app/app.py | واجهة Streamlit | |

## النتائج
- 522504 سطراً بعد التنظيف، 489 قاعدة، 3 مكونات PCA تحفظ 93.1% من التباين.
- Silhouette للعملاء: K-Means 0.316 والهرمي 0.252.
- HitRate@5: القواعد 32% والأكثر مبيعاً 16%.
- التفاصيل والجداول في `report/`.

## العمل الجماعي
اعمل على فرع خاص ثم Pull Request، ولا ترفع ملفات البيانات.
