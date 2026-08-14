import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
 
df = pd.concat(pd.read_excel("online_retail_II.xlsx", sheet_name=None).values(), ignore_index=True)
df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
df = df.dropna(subset=["Customer ID"])
df = df[~df["Invoice"].astype(str).str.startswith("C")]        
df = df[(df["Quantity"] > 0) & (df["Price"] > 0)]               
df["Sales"] = df["Quantity"] * df["Price"]
 
cutoff = df["InvoiceDate"].max() - pd.DateOffset(months=3)
past, future = df[df["InvoiceDate"] <= cutoff], df[df["InvoiceDate"] > cutoff]
 
FEATURES = ["Recency", "Frequency", "Monetary", "AvgOrderValue", "Tenure"]
rfm = past.groupby("Customer ID").agg(
    Recency=("InvoiceDate", lambda x: (cutoff - x.max()).days),
    Frequency=("Invoice", "nunique"),
    Monetary=("Sales", "sum"),
    AvgOrderValue=("Sales", "mean"),
    Tenure=("InvoiceDate", lambda x: (cutoff - x.min()).days),
).reset_index()
rfm["Churned"] = (~rfm["Customer ID"].isin(future["Customer ID"])).astype(int)
print(f"Customers: {len(rfm):,}  |  Churn rate: {rfm['Churned'].mean():.1%}")
 
rfm["Segment"] = KMeans(n_clusters=4, random_state=42, n_init=10).fit_predict(StandardScaler().fit_transform(rfm[FEATURES]))
print("\nSegment averages:\n", rfm.groupby("Segment")[FEATURES + ["Churned"]].mean().round(1))
 
X_train, X_test, y_train, y_test = train_test_split(
    rfm[FEATURES], rfm["Churned"], test_size=0.25, random_state=42, stratify=rfm["Churned"])
scaler = StandardScaler().fit(X_train)
model = LogisticRegression(max_iter=1000, class_weight="balanced").fit(scaler.transform(X_train), y_train)
y_pred = model.predict(scaler.transform(X_test))
 
print(f"\nBaseline accuracy:  {max(y_test.mean(), 1 - y_test.mean()):.1%}")
print(f"Model accuracy:     {accuracy_score(y_test, y_pred):.1%}")
print(f"Precision (churn):  {precision_score(y_test, y_pred):.1%}")
print(f"Recall (churn):     {recall_score(y_test, y_pred):.1%}")
print(f"F1 (churn):         {f1_score(y_test, y_pred):.1%}")

cm = confusion_matrix(y_test, y_pred)
labels = ["Stayed", "Churned"] 
sns.heatmap(cm, annot=True, fmt="", xticklabels=labels, yticklabels=labels, cmap="Blues")
plt.xlabel("Predicted"); 
plt.ylabel("Actual"); 
plt.title("Churn Confusion Matrix")
plt.show()
