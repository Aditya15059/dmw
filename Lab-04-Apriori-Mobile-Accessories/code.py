from pathlib import Path
import pandas as pd
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules

df = pd.read_csv(Path(__file__).resolve().parent / "transactions.csv")
transactions = [items.split(", ") for items in df["Items Purchased"]]
encoder = TransactionEncoder()
encoded = encoder.fit(transactions).transform(transactions)
basket = pd.DataFrame(encoded, columns=encoder.columns_)

print("TRANSACTIONS")
print(df.to_string(index=False))
print("\nONE-HOT ENCODED DATA")
print(basket.astype(int).to_string(index=False))

frequent = apriori(basket, min_support=0.2, use_colnames=True)
print("\nFREQUENT ITEMSETS")
print(frequent.to_string(index=False))
if not frequent.empty:
    rules = association_rules(frequent, metric="confidence", min_threshold=0.5)
    print("\nASSOCIATION RULES")
    if rules.empty:
        print("No rules meet the selected confidence threshold.")
    else:
        print(rules[["antecedents","consequents","support","confidence","lift"]].to_string(index=False))
