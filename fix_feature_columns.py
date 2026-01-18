import pandas as pd
import pickle

# Load the CSV to get column names
df = pd.read_csv('UNSW_NB15_testing-set.csv', nrows=1, encoding='cp1252')

# Get all columns except id, attack_cat, and label
all_cols = df.columns.tolist()
print(f"Total columns in CSV: {len(all_cols)}")
print(f"Columns: {all_cols[:10]}...")

# Find and remove id, attack_cat, label columns
exclude_cols = []
for col in all_cols:
    col_lower = col.lower().strip()
    # Remove BOM characters and check
    col_clean = col_lower.replace('\ufeff', '').replace('ï»¿', '')
    if col_clean in ['id', 'attack_cat', 'label'] or 'id' == col_clean:
        exclude_cols.append(col)

feature_columns = [c for c in all_cols if c not in exclude_cols]

print(f"\nExcluded columns: {exclude_cols}")
print(f"Total feature columns: {len(feature_columns)}")
print(f"First 10 features: {feature_columns[:10]}")

# Save to pickle
with open('models/feature_columns.pkl', 'wb') as f:
    pickle.dump(feature_columns, f)

print("\n✓ Feature columns saved to models/feature_columns.pkl")

# Verify
with open('models/feature_columns.pkl', 'rb') as f:
    loaded = pickle.load(f)
    print(f"✓ Verified: {len(loaded)} features loaded back successfully")
