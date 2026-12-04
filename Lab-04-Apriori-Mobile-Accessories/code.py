import pandas as pd
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules

df = pd.read_csv("transactions.csv")
# Skip TID because it identifies the transaction; it is not a purchased item.
transactions = [row.iloc[1:].dropna().tolist() for _, row in df.iterrows()]

encoder = TransactionEncoder()
encoded = encoder.fit(transactions).transform(transactions)
basket = pd.DataFrame(encoded, columns=encoder.columns_)
frequent = apriori(basket, min_support=0.2, use_colnames=True)
rules = association_rules(frequent, metric="confidence", min_threshold=0.5)

print("FREQUENT ITEMSETS\n", frequent)
print("\nASSOCIATION RULES\n", rules[["antecedents", "consequents", "support", "confidence", "lift"]])
