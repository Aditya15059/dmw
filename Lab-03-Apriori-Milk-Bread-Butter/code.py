from pathlib import Path
import inspect
import pandas as pd
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules

DATA_DIR = Path(__file__).resolve().parent
df = pd.read_csv(DATA_DIR / "transactions.csv")

# TID is only a transaction identifier, not an item.
transactions = [row.dropna().tolist() for _, row in df.drop(columns=["TID"]).iterrows()]

encoder = TransactionEncoder()
encoded = encoder.fit(transactions).transform(transactions)
basket = pd.DataFrame(encoded, columns=encoder.columns_)

frequent = apriori(basket, min_support=0.2, use_colnames=True)
print("FREQUENT ITEMSETS\n", frequent)

# Support both older and newer mlxtend association_rules signatures.
params = inspect.signature(association_rules).parameters
if "num_itemsets" in params:
    rules = association_rules(
        frequent, num_itemsets=len(basket),
        metric="confidence", min_threshold=0.5
    )
else:
    rules = association_rules(
        frequent, metric="confidence", min_threshold=0.5
    )

print("\nASSOCIATION RULES")
if rules.empty:
    print("No rules found for the selected thresholds.")
else:
    print(rules[["antecedents", "consequents", "support", "confidence", "lift"]])
