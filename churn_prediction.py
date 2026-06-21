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

# Convert Total Charges to numeric
df["Total Charges"] = pd.to_numeric(df["Total Charges"], errors="coerce")

# Remove missing values
df.dropna(inplace=True)
import pandas as pd

df = pd.read_excel("customer_churn.xlsx")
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

print("Shape After Cleaning:")
print(df.shape)

print("\nRemaining Columns:")
print(df.columns.tolist())

import matplotlib.pyplot as plt
import seaborn as sns

plt.figure(figsize=(6,4))
sns.countplot(x="Churn Value", data=df)

plt.title("Customer Churn Distribution")
plt.xlabel("Churn")
plt.ylabel("Number of Customers")

plt.savefig("images/churn_distribution.png")
plt.show()

print("\nChurn Count:")
print(df["Churn Value"].value_counts())

plt.figure(figsize=(8,5))

sns.countplot(
    x="Contract",
    hue="Churn Value",
    data=df
)

plt.title("Contract Type vs Churn")
plt.xticks(rotation=20)
plt.savefig("images/contract_vs_churn.png")
plt.show()
plt.figure(figsize=(8,5))

sns.boxplot(
    x="Churn Value",
    y="Monthly Charges",
    data=df
)

plt.title("Monthly Charges vs Churn")
plt.savefig("images/monthly_charges_vs_churn.png")
plt.show()
plt.figure(figsize=(8,5))

sns.boxplot(
    x="Churn Value",
    y="Tenure Months",
    data=df
)

plt.title("Tenure Months vs Churn")
plt.savefig("images/tenure_vs_churn.png")
plt.show()