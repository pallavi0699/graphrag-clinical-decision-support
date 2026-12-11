import pandas as pd
import re

DATASET_PATH = "evaluation_dataset.csv"
OUTPUT_PATH = "evaluation_dataset_normalized.csv"

# Load dataset
df = pd.read_csv(DATASET_PATH)

def normalize_label(label):

    if pd.isna(label):
        return label

    label = label.strip()

    # --- Remove episode specifiers ---
    label = re.sub(r",.*", "", label)

    # --- Remove common trailing phrases ---
    remove_phrases = [
        "with psychotic symptoms",
        "without psychotic symptoms",
        "with melancholia",
        "with rapid cycling",
        "current episode perinatal",
        "unspecified severity",
        "moderate",
        "mild",
        "severe"
    ]

    for phrase in remove_phrases:
        label = label.replace(phrase, "")

    label = label.strip()

    # --- Standard manual mappings ---
    mapping = {
        "Major depressive episode": "Current depressive episode",
        "Major depressive disorder": "Current depressive episode",
        "Persistent depressive disorder": "Persistent depressive disorder",
        "Seasonal affective disorder": "Recurrent depressive disorder",
        "Postpartum depression": "Current depressive episode",
        "Sedative withdrawal state": "Sedative withdrawal",
        "Stimulant intoxication": "Stimulant intoxication",
        "Hypersomnolence disorder": "Hypersomnia disorder",
        "Insomnia": "Insomnia disorder",
        "Circadian rhythm sleep wake disorder": "Circadian rhythm sleep-wake disorder",
        "Social pragmatic communication disorder": "Social (pragmatic) communication disorder",
        "Opioid withdrawal state": "Opioid withdrawal",
        "Disorders due to use of unspecified substance": "Substance use disorder"
    }

    if label in mapping:
        label = mapping[label]

    return label.strip()

# Apply normalization
df["ground_truth"] = df["ground_truth"].apply(normalize_label)

# Save
df.to_csv(OUTPUT_PATH, index=False)

print("Normalization complete.")
print(f"Saved as {OUTPUT_PATH}")