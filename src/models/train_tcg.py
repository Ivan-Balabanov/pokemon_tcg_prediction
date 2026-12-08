import csv
from sklearn.inspection import permutation_importance
import argparse
import json
from collections import Counter
from itertools import islice
from pathlib import Path

import ijson
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.feature_extraction import DictVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split


def read_rewards(path):
    with path.open("rb") as f:
        return next(ijson.items(f, "rewards"), None)


def first_players(path):
    with path.open("rb") as f:
        return next(
            iter(ijson.items(
                f,
                "steps.item.item.visualize.item.current.players"
            )),
            None
        )


def card_id(card):
    if isinstance(card, (str, int, float)):
        return str(card)

    if isinstance(card, dict):
        for key in ("card_id", "cardId", "id", "code", "name"):
            value = card.get(key)

            if isinstance(value, (str, int, float)):
                return str(value)

    return None


def deck_cards(player):
    if not isinstance(player, dict):
        return []

    deck = player.get("deck")

    if isinstance(deck, dict):
        deck = deck.get("cards", deck.get("card_list", []))

    if not isinstance(deck, list):
        return []

    return [
        value
        for card in deck
        if (value := card_id(card)) is not None
    ]


def features_from_players(players):
    if not isinstance(players, list) or len(players) < 2:
        return None

    decks = [
        deck_cards(players[0]),
        deck_cards(players[1])
    ]

    if not decks[0] or not decks[1]:
        return None

    counts = [Counter(decks[0]), Counter(decks[1])]

    features = {
        "unique_card_difference": (
            len(counts[0]) - len(counts[1])
        ),
        "unique_card_total": (
            len(counts[0]) + len(counts[1])
        ),
    }

    all_cards = set(counts[0]) | set(counts[1])

    for cid in all_cards:
        p0 = counts[0].get(cid, 0)
        p1 = counts[1].get(cid, 0)

        features[f"card_{cid}_difference"] = p0 - p1
        features[f"card_{cid}_total"] = p0 + p1

    return features


def label_from(rewards):
    if not isinstance(rewards, list) or len(rewards) < 2:
        return None

    try:
        a, b = float(rewards[0]), float(rewards[1])
    except (TypeError, ValueError):
        return None

    if a == b:
        return None

    # 0 = player 1 wins
    # 1 = player 0 wins
    return int(a > b)


def load_card_names(path):
    if not path.exists():
        print(f"Card name map not found: {path}")
        return {}

    with path.open("r", newline="", encoding="utf-8") as f:
        return {
            row["card_id"]: row["card_names"]
            for row in csv.DictReader(f)
        }

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--data", required=True)
    parser.add_argument("--output", default="tcg_model")
    parser.add_argument("--trees", type=int, default=200)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=0)

    args = parser.parse_args()

    if not 0 < args.test_size < 1:
        raise SystemExit("--test-size must be between 0 and 1.")

    root = Path(args.data)
    output = Path(args.output)

    if not root.exists():
        raise SystemExit(f"Data folder does not exist: {root}")

    output.mkdir(parents=True, exist_ok=True)

    files = (
        p for p in root.rglob("*.json")
        if p.is_file()
    )

    if args.limit > 0:
        files = islice(files, args.limit)

    rows = []
    labels = []
    skipped = Counter()
    scanned = 0

    for path in files:
        scanned += 1

        try:
            rewards = read_rewards(path)
            label = label_from(rewards)

            if label is None:
                skipped["missing_or_tied_rewards"] += 1
                continue

            players = first_players(path)

            if players is None:
                skipped["missing_initial_players"] += 1
                continue

            features = features_from_players(players)

            if features is None:
                skipped["missing_player_decks"] += 1
                continue

            rows.append(features)
            labels.append(label)

        except (OSError, ValueError, TypeError, ijson.common.JSONError):
            skipped["parse_errors"] += 1

        if scanned % 50 == 0:
            print(
                f"Scanned {scanned}; "
                f"usable {len(rows)}; "
                f"skipped {sum(skipped.values())}",
                flush=True,
            )

    print(f"\nScanned files: {scanned}")
    print(f"Usable matches: {len(rows)}")
    print(f"Skipped: {dict(skipped)}")

    counts = Counter(labels)

    print(
        "Labels (0=player 1 wins, 1=player 0 wins): "
        f"{dict(counts)}"
    )

    if (
        len(rows) < 20
        or len(counts) != 2
        or min(counts.values()) < 2
    ):
        raise SystemExit(
            "Not enough usable matches from both outcome classes. "
            "Check the JSON structure and deck extraction."
        )

    vectorizer = DictVectorizer(sparse=True)
    X = vectorizer.fit_transform(rows)
    y = np.asarray(labels, dtype=np.int8)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=args.test_size,
        random_state=args.seed,
        stratify=y,
    )

    model = ExtraTreesClassifier(
        n_estimators=args.trees,
        max_features="sqrt",
        min_samples_leaf=2,
        class_weight="balanced",
        n_jobs=-1,
        random_state=args.seed,
    )

    print(
        f"\nTraining on {X_train.shape[0]} matches; "
        f"testing on {X_test.shape[0]} matches; "
        f"{X.shape[1]} features..."
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    print("\nCalculating permutation importance...")

    permutation = permutation_importance(
        model,
        X_test.toarray(),
        y_test,
        n_repeats=10,
        random_state=args.seed,
        scoring="roc_auc",
        n_jobs=1,
    )

    feature_names = vectorizer.get_feature_names_out()

    card_map_path = (
        Path(__file__).resolve().parent
        / "tcg_audit"
        / "card_id_map.csv"
    )
    card_names = load_card_names(card_map_path)

    importance_rows = []

    for i, feature in enumerate(feature_names):
        card_name = ""

        if feature.startswith(("p0_card_", "p1_card_")):
            card_id_value = feature.rsplit("_", 1)[-1]
            card_name = card_names.get(card_id_value, "")

        importance_rows.append({
            "feature": feature,
            "card_name": card_name,
            "random_forest_importance": float(
                model.feature_importances_[i]
            ),
            "permutation_mean": float(
                permutation.importances_mean[i]
            ),
            "permutation_std": float(
                permutation.importances_std[i]
            ),
        })

    importance_rows.sort(
        key=lambda row: row["permutation_mean"],
        reverse=True,
    )

    with (output / "feature_importance.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "feature",
                "card_name",
                "random_forest_importance",
                "permutation_mean",
                "permutation_std",
            ],
        )
        writer.writeheader()
        writer.writerows(importance_rows)

    print("\nTop 20 permutation features:")

    for row in importance_rows[:20]:
        print(
            f"{row['feature']:<35} "
            f"RF={row['random_forest_importance']:.5f} "
            f"Permutation={row['permutation_mean']:.5f} "
            f"+/- {row['permutation_std']:.5f}"
        )

    metrics = {
        "files_scanned": scanned,
        "usable_matches": len(rows),
        "feature_count": int(X.shape[1]),
        "accuracy": float(accuracy_score(y_test, predictions)),
        "weighted_f1": float(
            f1_score(y_test, predictions, average="weighted")
        ),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "confusion_matrix": confusion_matrix(
            y_test, predictions
        ).tolist(),
        "skipped": dict(skipped),
    }

    joblib.dump(
        {
            "vectorizer": vectorizer,
            "model": model,
        },
        output / "tcg_winner_model.joblib",
        compress=3,
    )

    (output / "metrics.json").write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )

    print("\n=== Test results ===")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Weighted F1: {metrics['weighted_f1']:.4f}")
    print(f"ROC-AUC: {metrics['roc_auc']:.4f}")
    print("Confusion matrix:")
    print(metrics["confusion_matrix"])

    print(
        classification_report(
            y_test,
            predictions,
            labels=[0, 1],
            target_names=["player_1_win", "player_0_win"],
            zero_division=0,
        )
    )

    print(f"Model saved to: {output / 'tcg_winner_model.joblib'}")
    print(f"Metrics saved to: {output / 'metrics.json'}")


if __name__ == "__main__":
    main()
