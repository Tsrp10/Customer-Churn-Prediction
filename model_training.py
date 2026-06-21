# Customer Churn Prediction Project
import pandas as pd

# Load dataset
df = pd.read_excel("customer_churn.xlsx")

# Remove unnecessary columns
drop_cols = [
    "CustomerID",
    "Count",
    "Country",
    "State",
    "Lat Long",
    "Churn Label",
    "Churn Reason"
]

df.drop(columns=drop_cols, inplace=True)

print(df.head())
print(df.shape)

print(df.dtypes)

df["Total Charges"] = pd.to_numeric(
    df["Total Charges"],
    errors="coerce"
)

print(df.isnull().sum())

df.dropna(inplace=True)

print(df.shape)

# Encode categorical columns
from sklearn.preprocessing import LabelEncoder

le = LabelEncoder()

for col in df.columns:
    if df[col].dtype == "object":
        df[col] = le.fit_transform(df[col])

print(df.head())
print(df.dtypes)

X = df.drop("Churn Value", axis=1)

y = df["Churn Value"]

print("X Shape:", X.shape)
print("y Shape:", y.shape)


# Split dataset into training and testing sets
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Training Data:", X_train.shape)
print("Testing Data:", X_test.shape)

# Train Logistic Regression model
from sklearn.linear_model import LogisticRegression
lr = LogisticRegression(max_iter=1000)
lr.fit(X_train, y_train)
pred_lr = lr.predict(X_test)
print("Logistic Regression Model Trained Successfully")

# Train Random Forest model
from sklearn.metrics import accuracy_score

acc_lr = accuracy_score(y_test, pred_lr)

print("Logistic Regression Accuracy:", acc_lr)

from sklearn.metrics import recall_score, roc_auc_score

recall_lr = recall_score(y_test, pred_lr)

prob_lr = lr.predict_proba(X_test)[:, 1]

roc_lr = roc_auc_score(y_test, prob_lr)

print("Logistic Regression Recall:", recall_lr)
print("Logistic Regression ROC-AUC:", roc_lr)

from sklearn.ensemble import RandomForestClassifier

rf = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

rf.fit(X_train, y_train)

pred_rf = rf.predict(X_test)

acc_rf = accuracy_score(y_test, pred_rf)

recall_rf = recall_score(y_test, pred_rf)

prob_rf = rf.predict_proba(X_test)[:, 1]

roc_rf = roc_auc_score(y_test, prob_rf)

print("\nRandom Forest Results")
print("Accuracy:", acc_rf)
print("Recall:", recall_rf)
print("ROC-AUC:", roc_rf)

from xgboost import XGBClassifier

xgb = XGBClassifier(
    random_state=42,
    eval_metric="logloss"
)

xgb.fit(X_train, y_train)

pred_xgb = xgb.predict(X_test)

acc_xgb = accuracy_score(y_test, pred_xgb)

recall_xgb = recall_score(y_test, pred_xgb)

prob_xgb = xgb.predict_proba(X_test)[:, 1]

roc_xgb = roc_auc_score(y_test, prob_xgb)

print("\nXGBoost Results")
print("Accuracy:", acc_xgb)
print("Recall:", recall_xgb)
print("ROC-AUC:", roc_xgb)

from sklearn.metrics import confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

cm = confusion_matrix(y_test, pred_rf)

plt.figure(figsize=(6,4))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues"
)

plt.title("Random Forest Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.savefig("images/confusion_matrix.png")

plt.show()