# LAB 04: Apriori Association Rule Mining
# Run from this folder: python code.py
# Install: pip install pandas mlxtend

import pandas as pd
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules

# Step 1: Read transaction data
data = pd.read_csv("transactions.csv")
transactions = data["Items"].apply(lambda value: value.split(";")).tolist()

print("Transactions:")
for transaction_id, items in zip(data["TransactionID"], transactions):
    print(transaction_id, ":", items)

# Step 2: Convert transactions into True/False columns
encoder = TransactionEncoder()
encoded_array = encoder.fit(transactions).transform(transactions)
df = pd.DataFrame(encoded_array, columns=encoder.columns_)

print("\nBoolean Transaction Dataset:")
print(df)

# Step 3: Find frequent itemsets
frequent_itemsets = apriori(
    df,
    min_support=0.4,
    use_colnames=True
)

print("\nFrequent Itemsets:")
print(frequent_itemsets)

# Step 4: Generate association rules
rules = association_rules(
    frequent_itemsets,
    metric="confidence",
    min_threshold=0.6
)

print("\nAssociation Rules:")
if rules.empty:
    print("No rules satisfy the selected thresholds.")
else:
    print(rules[["antecedents", "consequents", "support", "confidence", "lift"]])
