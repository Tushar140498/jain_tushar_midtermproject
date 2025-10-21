"""
Brute Force + Apriori + FP-Growth Frequent Itemset Mining & Association Rule Generator
Description:
This script allows the user to select one of five datasets:
WholeFoods, Starbucks, Walmart, Target, or DollarTree.
It asks for minimum support and confidence values,
then runs Brute Force, Apriori, and FP-Growth algorithms
to find frequent itemsets and generate association rules,
printing them along with execution times.
"""

import pandas as pd
import itertools
import math
import os
import time
from mlxtend.frequent_patterns import apriori, fpgrowth, association_rules
from mlxtend.preprocessing import TransactionEncoder

# ----------------------------------------------------
# Configuration
# ----------------------------------------------------
DATASETS = {
    1: ("WholeFoods", "WholeFoods_Transactions.csv"),
    2: ("Starbucks", "Starbucks_Transactions.csv"),
    3: ("Walmart", "Walmart_Transactions.csv"),
    4: ("Target", "Target_Transactions.csv"),
    5: ("DollarTree", "DollarTree_Transactions.csv")
}

# ----------------------------------------------------
# Functions (Existing)
# ----------------------------------------------------
def load_transactions(file_path):
    """Load transactions from a CSV file."""
    try:
        df = pd.read_csv(file_path)
        if "Transaction" not in df.columns:
            raise ValueError("CSV file must contain a 'Transaction' column.")
        transactions = df["Transaction"].fillna("").astype(str).apply(
            lambda s: [x.strip() for x in s.split(",") if x.strip()]
        )
        return list(transactions)
    except FileNotFoundError:
        print(f"Error: File not found - {file_path}")
        return []
    except Exception as e:
        print(f"Error loading {file_path}: {e}")
        return []


def brute_force_frequent_itemsets(transactions, min_support_count):
    """Brute force enumeration of frequent itemsets."""
    items = sorted({item for t in transactions for item in t})
    item_supports = {}
    frequent_itemsets = []
    k = 1

    while True:
        combos = list(itertools.combinations(items, k))
        k_counts = {}
        for combo in combos:
            combo_set = set(combo)
            count = sum(1 for t in transactions if combo_set.issubset(t))
            if count >= min_support_count:
                k_counts[combo] = count

        if not k_counts:
            break

        for combo, count in k_counts.items():
            item_supports[combo] = count
        frequent_itemsets.append(k_counts)

        k += 1
        if k > len(items):
            break

    return frequent_itemsets, item_supports


def generate_association_rules(item_supports, transactions, min_confidence):
    """Generate association rules from frequent itemsets."""
    n_transactions = len(transactions)
    rules = []

    for itemset, itemset_count in item_supports.items():
        if len(itemset) < 2:
            continue

        for r in range(1, len(itemset)):
            for antecedent in itertools.combinations(itemset, r):
                antecedent = tuple(sorted(antecedent))
                consequent = tuple(sorted(set(itemset) - set(antecedent)))

                antecedent_count = sum(1 for t in transactions if set(antecedent).issubset(t))
                if antecedent_count == 0:
                    continue

                confidence = itemset_count / antecedent_count

                if confidence >= min_confidence:
                    rules.append({
                        "antecedent": antecedent,
                        "consequent": consequent,
                        "confidence": round(confidence, 3)
                    })
    return rules


# ----------------------------------------------------
# Functions for Apriori & FP-Growth
# ----------------------------------------------------
def preprocess_transactions(transactions):
    """Convert transactions into one-hot encoded DataFrame."""
    te = TransactionEncoder()
    te_ary = te.fit(transactions).transform(transactions)
    return pd.DataFrame(te_ary, columns=te.columns_)


def run_frequent_itemset_mining(df, min_support, algorithm="apriori"):
    """Run Apriori or FP-Growth algorithm."""
    if algorithm == "apriori":
        return apriori(df, min_support=min_support, use_colnames=True)
    elif algorithm == "fpgrowth":
        return fpgrowth(df, min_support=min_support, use_colnames=True)
    else:
        raise ValueError("Invalid algorithm. Choose 'apriori' or 'fpgrowth'.")


def print_rules(rules, min_confidence):
    """Print rules for Apriori/FP-Growth."""
    rules = rules[rules['confidence'] >= min_confidence]
    if rules.empty:
        print("No association rules found.\n")
        return
    for _, r in rules.iterrows():
        antecedent = ", ".join(sorted(r['antecedents']))
        consequent = ", ".join(sorted(r['consequents']))
        print(f"{antecedent} -> {consequent} "
              f"(support={round(r['support'], 3)}, confidence={round(r['confidence'], 3)}, lift={round(r['lift'], 3)})")
    print()



def main():
    print("Available Datasets:")
    for num, (name, _) in DATASETS.items():
        print(f"{num}. {name}")

    while True:
        try:
            choice = int(input("\nEnter the number of the dataset you want to analyze (1-5): ").strip())
            if choice in DATASETS:
                break
            else:
                print("Invalid selection. Please choose a number between 1 and 5.")
        except ValueError:
            print("Invalid input. Please enter a numeric value between 1 and 5.")

    dataset_name, file_path = DATASETS[choice]
    if not os.path.exists(file_path):
        print(f"Error: File '{file_path}' not found.")
        return

    transactions = load_transactions(file_path)
    if not transactions:
        print("No transactions loaded. Please check your CSV file.")
        return

    while True:
        try:
            support_input = float(input("\nEnter minimum support percentage (e.g., 30 for 30%): ").strip())
            if 0 < support_input <= 100:
                break
        except ValueError:
            print("Invalid input.")

    while True:
        try:
            confidence_input = float(input("Enter minimum confidence percentage (e.g., 60 for 60%): ").strip())
            if 0 < confidence_input <= 100:
                break
        except ValueError:
            print("Invalid input.")

    min_support_frac = support_input / 100
    min_confidence = confidence_input / 100
    n_transactions = len(transactions)
    min_support_count = math.ceil(min_support_frac * n_transactions)

    print(f"\nDataset: {dataset_name}")
    print(f"Transactions: {n_transactions}")
    print(f"Support ≥ {support_input}%  ({min_support_count} transactions)")
    print(f"Confidence ≥ {confidence_input}%\n")

    # ==========================================================
    # 1️⃣ Brute Force
    # ==========================================================
    print("=== Brute Force Algorithm ===")
    start = time.time()
    frequent_itemsets, item_supports = brute_force_frequent_itemsets(transactions, min_support_count)
    brute_time = time.time() - start

    for kset in frequent_itemsets:
        for itemset, count in kset.items():
            support = round(count / n_transactions, 3)
            items_str = ", ".join(itemset)
            print(f"{{{items_str}}} (support={support})")

    rules = generate_association_rules(item_supports, transactions, min_confidence)
    print("\nAssociation Rules:")
    for r in rules:
        antecedent = ", ".join(r['antecedent'])
        consequent = ", ".join(r['consequent'])
        print(f"{antecedent} -> {consequent} (confidence={r['confidence']})")

    print(f"\nBrute Force execution time: {brute_time:.3f} seconds\n")

    # ==========================================================
    # 2️⃣ Apriori
    # ==========================================================
    print("=== Apriori Algorithm ===")
    df = preprocess_transactions(transactions)
    start = time.time()
    apriori_itemsets = run_frequent_itemset_mining(df, min_support_frac, "apriori")
    apriori_rules = association_rules(apriori_itemsets, metric="confidence", min_threshold=min_confidence)
    apriori_time = time.time() - start

    print("Frequent Itemsets:")
    for _, row in apriori_itemsets.iterrows():
        print(f"{{{', '.join(sorted(row['itemsets']))}}} (support={round(row['support'], 3)})")

    print("\nAssociation Rules:")
    print_rules(apriori_rules, min_confidence)
    print(f"Apriori execution time: {apriori_time:.3f} seconds\n")

    # ==========================================================
    # 3️⃣ FP-Growth
    # ==========================================================
    print("=== FP-Growth Algorithm ===")
    start = time.time()
    fpg_itemsets = run_frequent_itemset_mining(df, min_support_frac, "fpgrowth")
    fpg_rules = association_rules(fpg_itemsets, metric="confidence", min_threshold=min_confidence)
    fpg_time = time.time() - start

    print("Frequent Itemsets:")
    for _, row in fpg_itemsets.iterrows():
        print(f"{{{', '.join(sorted(row['itemsets']))}}} (support={round(row['support'], 3)})")

    print("\nAssociation Rules:")
    print_rules(fpg_rules, min_confidence)
    print(f"FP-Growth execution time: {fpg_time:.3f} seconds\n")

    # ==========================================================
    # Comparison Summary
    # ==========================================================
    print("=== Execution Time Summary ===")
    print(f"Brute Force: {brute_time:.3f} sec")
    print(f"Apriori:     {apriori_time:.3f} sec")
    print(f"FP-Growth:   {fpg_time:.3f} sec\n")


if __name__ == "__main__":
    main()
