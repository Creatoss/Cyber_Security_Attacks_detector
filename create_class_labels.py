import pickle

# Class labels mapping from model output
class_labels = [
    "DoS",           # 0
    "Exploits",      # 1
    "Fuzzers",       # 2
    "Generic",       # 3
    "Normal",        # 4
    "Other Attacks"  # 5
]

# Save to pickle
with open('models/class_labels.pkl', 'wb') as f:
    pickle.dump(class_labels, f)

print(f"✓ Class labels saved: {class_labels}")

# Verify
with open('models/class_labels.pkl', 'rb') as f:
    loaded = pickle.load(f)
    print(f"✓ Verified: {loaded}")
