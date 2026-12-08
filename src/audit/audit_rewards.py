
from collections import Counter, deque
from pathlib import Path

import ijson


DATA = Path("data/raw/battles")

results = Counter()
examples = []

for path in DATA.rglob("*.json"):
    try:
        with path.open("rb") as f:
            top_rewards = next(ijson.items(f, "rewards"), None)

        with path.open("rb") as f:
            last_rewards = deque(
                ijson.items(f, "steps.item.item.reward"),
                maxlen=2,
            )

        if (
            not isinstance(top_rewards, list)
            or len(top_rewards) != 2
            or len(last_rewards) != 2
        ):
            results["missing_rewards"] += 1
            continue

        last_rewards = list(last_rewards)

        if top_rewards == last_rewards:
            results["same_order"] += 1
        elif top_rewards == last_rewards[::-1]:
            results["reversed_order"] += 1
        else:
            results["different"] += 1

        if len(examples) < 10:
            examples.append({
                "file": path.name,
                "top_rewards": top_rewards,
                "final_step_rewards": last_rewards,
            })

    except (OSError, ValueError, TypeError, ijson.common.JSONError):
        results["errors"] += 1

print("Results:")
for key, value in results.items():
    print(f"{key}: {value}")

print("\nExamples:")
for example in examples:
    print(example)
