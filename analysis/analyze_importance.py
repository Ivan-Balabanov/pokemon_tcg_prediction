
import csv
import joblib
from collections import defaultdict
from pathlib import Path

model_path = Path("tcg_test/tcg_winner_model.joblib")

data = joblib.load(model_path)
vectorizer = data["vectorizer"]
model = data["model"]

feature_names = vectorizer.get_feature_names_out()
importances = model.feature_importances_

features = sorted(
    zip(feature_names, importances),
    key=lambda x: x[1],
    reverse=True,
)

# Save all feature importances.
with open("feature_importance.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["feature", "importance"])
    writer.writerows(features)

# Aggregate the importance of each card across both players.
card_importance = defaultdict(float)

for feature, importance in features:
    if feature.startswith("p0_card_"):
        card_id = feature[len("p0_card_"):]
        card_importance[card_id] += importance

    elif feature.startswith("p1_card_"):
        card_id = feature[len("p1_card_"):]
        card_importance[card_id] += importance

ranked_cards = sorted(
    card_importance.items(),
    key=lambda x: x[1],
    reverse=True,
)

with open("card_importance.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["card_id", "importance"])
    writer.writerows(ranked_cards)

print("\nTop 30 cards:")
for card_id, importance in ranked_cards[:30]:
    print(f"{card_id}: {importance:.6f}")

print("\nSaved:")
print("feature_importance.csv")
print("card_importance.csv")
