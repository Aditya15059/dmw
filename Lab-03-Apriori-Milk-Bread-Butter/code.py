import pandas as pd
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules
df = pd.read_csv("transactions.csv")
transactions = [r.dropna().tolist() for _, r in df.iterrows()]
te = TransactionEncoder()
basket = pd.DataFrame(te.fit(transactions).transform(transactions), columns=te.columns_)
freq = apriori(basket, min_support=0.2, use_colnames=True)
rules = association_rules(freq, metric="confidence", min_threshold=0.5)
print("FREQUENT ITEMSETS\n", freq)
print("\nRULES\n", rules[["antecedents","consequents","support","confidence","lift"]])
