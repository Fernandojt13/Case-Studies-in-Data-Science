import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
 
DATE_COLS = ["order_purchase_timestamp", "order_delivered_customer_date", "order_estimated_delivery_date"]
orders = pd.read_csv("olist_orders_dataset.csv", parse_dates=DATE_COLS)
orders = orders[orders["order_status"] == "delivered"].dropna(subset=["order_delivered_customer_date"])
 
items = pd.read_csv("olist_order_items_dataset.csv").groupby("order_id").agg(
    OrderValue=("price", "sum"), FreightValue=("freight_value", "sum"), NumItems=("order_item_id", "count"))
payments = pd.read_csv("olist_order_payments_dataset.csv").groupby("order_id").agg(
    Installments=("payment_installments", "max"),
    PaymentType=("payment_type", lambda x: x.value_counts().idxmax()),)
customers = pd.read_csv("olist_customers_dataset.csv")[["customer_id", "customer_state"]]
 
df = orders.merge(items, on="order_id").merge(payments, on="order_id").merge(customers, on="customer_id")
df["Late"] = (df["order_delivered_customer_date"] > df["order_estimated_delivery_date"]).astype(int)
df["PurchaseMonth"] = df["order_purchase_timestamp"].dt.month
df["PurchaseWeekday"] = df["order_purchase_timestamp"].dt.weekday
top_states = df["customer_state"].value_counts().nlargest(5).index
df["CustState"] = np.where(df["customer_state"].isin(top_states), df["customer_state"], "OTHER")
print(f"Orders: {len(df):,}  |  Late rate: {df['Late'].mean():.1%}")
 
SEG_FEATURES = ["OrderValue", "FreightValue", "NumItems", "Installments"]
df["Segment"] = KMeans(n_clusters=4, random_state=42, n_init=10).fit_predict(StandardScaler().fit_transform(df[SEG_FEATURES]))
print("\nSegment averages:\n", df.groupby("Segment")[SEG_FEATURES + ["Late"]].mean().round(1))
 
X = pd.get_dummies(df[["OrderValue", "FreightValue", "NumItems", "Installments", "PurchaseMonth", "PurchaseWeekday", "PaymentType", "CustState"]],
    columns=["PaymentType", "CustState"], drop_first=True,)
X_train, X_test, y_train, y_test = train_test_split(X, df["Late"], test_size=0.25, random_state=42, stratify=df["Late"])
scaler = StandardScaler().fit(X_train)
model = LogisticRegression(max_iter=1000, class_weight="balanced").fit(scaler.transform(X_train), y_train)
y_pred = model.predict(scaler.transform(X_test))
 
print(f"\nBaseline accuracy (always 'on time'):{max(y_test.mean(), 1 - y_test.mean()):.1%}")
print(f"Model accuracy:{accuracy_score(y_test, y_pred):.1%}")
print(f"Precision (late):{precision_score(y_test, y_pred):.1%}")
print(f"Recall (late):{recall_score(y_test, y_pred):.1%}")
print(f"F1 (late):{f1_score(y_test, y_pred):.1%}")
 
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt="d", xticklabels=["On time", "Late"], yticklabels=["On time", "Late"], cmap="Blues")
plt.xlabel("Predicted"); 
plt.ylabel("Actual"); 
plt.title("Late-Delivery Confusion Matrix"); 
plt.show()