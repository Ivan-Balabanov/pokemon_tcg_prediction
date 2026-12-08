
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import ijson


DATA = Path("data/raw/battles")
OUTPUT = Path("tcg_audit")
PLAYERS_PATH = "steps.item.item.visualize.item.current.players"

OUTPUT.mkdir(parents=True, exist_ok=True)

card_names = defaultdict(set)
deck_sizes = Counter()
player_index_mismatches = 0
missing_card_names = 0
files_scanned = 0
usable_files = 0
examples = []


def first_players(path):
    with path.open("rb") as f:
        return next(ijson.items(f, PLAYERS_PATH), None)


def read_rewards(path):
    with path.open("rb") as f:
        return next(ijson.items(f, "rewards"), None)


for path in DATA.rglob("*.json"):
    if not path.is_file():
        continue

    files_scanned += 1

    try:
        players = first_players(path)
        rewards = read_rewards(path)

        if not isinstance(players, list) or len(players) < 2:
            continue

        usable_files += 1

        for player_number, player in enumerate(players[:2]):
            deck = player.get("deck", [])

            if isinstance(deck, dict):
                deck = deck.get("cards", deck.get("card_list", []))

            if not isinstance(deck, list):
                continue

            deck_sizes[len(deck)] += 1

            for card in deck:
                if not isinstance(card, dict):
                    continue

                cid = card.get("id")
                name = card.get("name")

                if cid is None:
                    continue

                cid = str(cid)

                if name:
                    card_names[cid].add(str(name))
                else:
                    missing_card_names += 1

                if card.get("playerIndex") is not None:
                    if card["playerIndex"] != player_number:
                        player_index_mismatches += 1

        if len(examples) < 10:
            examples.append({
                "file": path.name,
                "rewards": rewards,
                "players": [
                    {
                        "playerIndex": p.get("deck", [{}])[0].get("playerIndex")
                        if isinstance(p.get("deck"), list) and p.get("deck")
                        else None,
                        "win": p.get("win"),
                    }
                    for p in players[:2]
                ],
            })

    except (OSError, ValueError, TypeError, ijson.common.JSONError):
        continue

with (OUTPUT / "card_id_map.csv").open(
    "w", newline="", encoding="utf-8"
) as f:
    writer = csv.writer(f)
    writer.writerow(["card_id", "card_names", "ambiguous"])

    for cid, names in sorted(card_names.items(), key=lambda x: int(x[0])):
        writer.writerow([
            cid,
            " | ".join(sorted(names)),
            len(names) > 1,
        ])

report = {
    "files_scanned": files_scanned,
    "usable_files": usable_files,
    "unique_card_ids": len(card_names),
    "ambiguous_card_ids": {
        cid: sorted(names)
        for cid, names in card_names.items()
        if len(names) > 1
    },
    "deck_size_distribution": dict(deck_sizes),
    "missing_card_names": missing_card_names,
    "player_index_mismatches": player_index_mismatches,
    "examples": examples,
}

(OUTPUT / "audit_report.json").write_text(
    json.dumps(report, indent=2, ensure_ascii=False),
    encoding="utf-8",
)

print(json.dumps(report, indent=2, ensure_ascii=False))
print(f"\nSaved reports to: {OUTPUT.resolve()}")
