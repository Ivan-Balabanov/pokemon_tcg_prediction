#!/usr/bin/env python3
"""
train_improved.py - honest evaluation + better models on games.jsonl (from extract_games.py)

What it does
  1. Builds antisymmetric "player0 minus player1" features:
       cards    card-count differences                      (your original signal)
       agents   one-hot agent difference -> learns a Bradley-Terry style skill rating
       first    who goes first (+1 / -1)
       opening  opening-hand energy / Pokemon count difference
       state    board-state differences at turn T (--turn T)  [in-game value model]
  2. Seat-symmetric models: trained on both seat orders (X, y) and (-X, 1-y);
     predictions are averaged over both orders, so swapping seats flips the output exactly.
  3. Grouped, repeated cross-validation so the same deck/agent never sits in both
     train and test (the usual source of inflated scores). --group deck|matchup|agent|none
  4. Compares your original ExtraTrees baseline against logistic regression and
     gradient boosting on several feature sets, then writes card coefficients and
     agent ratings from a final full-data fit.

Usage
  python train_improved.py --games games.jsonl --output out
  python train_improved.py --games games.jsonl --output out --group matchup
  python train_improved.py --games games.jsonl --output out --turn 6      # adds in-game state features
"""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from scipy import sparse
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MaxAbsScaler

STAT_KEYS = ["prize", "mons", "bench", "active_hp", "hp_total",
             "energy", "hand", "deck", "discard", "status"]


# --------------------------------------------------------------------------- data
def load_games(path, turn=0, history_turn=0):
    games = []

    with open(path, encoding="utf-8") as f:
        for line in f:
            g = json.loads(line)
            snaps = g.get("snaps", {})

            if turn and str(turn) not in snaps:
                continue

            if turn > history_turn and str(history_turn) not in snaps:
                continue

            games.append(g)

    return games

def deck_hash(counts):
    return hashlib.md5(json.dumps(sorted(counts.items())).encode()).hexdigest()


def make_groups(keys_per_game):
    """Union-find: games that share ANY key end up in the same group."""
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for keys in keys_per_game:
        r0 = find(keys[0])
        for k in keys[1:]:
            parent[find(k)] = r0
    roots = [find(k[0]) for k in keys_per_game]
    ids = {r: i for i, r in enumerate(dict.fromkeys(roots))}
    return np.array([ids[r] for r in roots])


def build_groups(games, mode):
    if mode == "none":
        return np.arange(len(games))
    if mode == "deck":      # same deck (either seat) -> same fold: strictest on decks
        keys = [[deck_hash(g["decks"][0]), deck_hash(g["decks"][1])] for g in games]
    elif mode == "matchup": # same pair of decks -> same fold: milder
        keys = [["|".join(sorted([deck_hash(g["decks"][0]), deck_hash(g["decks"][1])]))] for g in games]
    elif mode == "agent":   # same agent (either seat) -> same fold: tests generalisation to unseen agents
        keys = [[g["agents"][0], g["agents"][1]] for g in games]
    else:
        raise SystemExit(f"unknown --group {mode}")
    return make_groups(keys)


# --------------------------------------------------------------------------- features
def build_blocks(games, args):
    n = len(games)
    y = np.array([g["label"] for g in games], dtype=np.int8)

    # cards
    vocab = sorted({int(c) for g in games for d in g["decks"] for c in d})
    cidx = {c: i for i, c in enumerate(vocab)}
    names = {}
    for g in games:
        names.update({int(k): v for k, v in g["names"].items()})
    C = [sparse.lil_matrix((n, len(vocab)), dtype=np.float32) for _ in range(2)]
    for r, g in enumerate(games):
        for s in range(2):
            for c, k in g["decks"][s].items():
                C[s][r, cidx[int(c)]] = k
    C = [m.tocsr() for m in C]

    blocks = {"cards": (C[0] - C[1]).tocsr()}
    feature_names = {"cards": [f"card_{c}_{names.get(c, '')}" for c in vocab]}

    # opening hand: energy counts
    energy = {
        c for c, nm in names.items()
        if "Energy" in nm
    }

    O = np.zeros((n, 1), dtype=np.float32)

    for r, g in enumerate(games):
        e = [
            sum(c in energy for c in h if c is not None)
            for h in g["opening"]
        ]
        O[r, 0] = e[0] - e[1]

    blocks["opening"] = sparse.csr_matrix(O)
    feature_names["opening"] = ["opening_energy_diff"]

    # agents
    cnt = Counter(
        a
        for g in games
        for a in g["agents"]
        if a
    )

    agents = sorted(
        a for a, k in cnt.items()
        if k >= args.min_agent_games
    )

    aidx = {a: i for i, a in enumerate(agents)}
    A = sparse.lil_matrix((n, len(agents)), dtype=np.float32)
    for r, g in enumerate(games):
        a0, a1 = g["agents"]
        if a0 in aidx:
            A[r, aidx[a0]] += 1
        if a1 in aidx:
            A[r, aidx[a1]] -= 1
    blocks["agents"] = A.tocsr()
    feature_names["agents"] = [f"agent_{a}" for a in agents]

    # first player
    fp = np.array([{0: 1.0, 1: -1.0}.get(g["first_player"], 0.0) for g in games], dtype=np.float32)
    blocks["first"] = sparse.csr_matrix(fp.reshape(-1, 1))
    feature_names["first"] = ["first_player_is_p0"]

    # opening hand: energy / Pokemon counts
    pokemon = {int(i) for g in games for i in g["pokemon_ids"]}
    energy = {c for c, nm in names.items() if "Energy" in nm}
    O = np.zeros((n, 2), dtype=np.float32)
    for r, g in enumerate(games):
        e = [sum(c in energy for c in h) for h in g["opening"]]
        p = [sum(c in pokemon for c in h) for h in g["opening"]]
        O[r] = [e[0] - e[1], p[0] - p[1]]

    # board state at turn T
    if args.turn:
        T = str(args.turn)

        S = np.zeros((n, len(STAT_KEYS) + 1), dtype=np.float32)

        for r, g in enumerate(games):
            s = g["snaps"][T]

            S[r, :-1] = [
                s["p"][0][k] - s["p"][1][k]
                for k in STAT_KEYS
            ]

            S[r, -1] = {
                0: 1.0,
                1: -1.0
            }.get(s["to_move"], 0.0)

        blocks["state"] = sparse.csr_matrix(S)

        feature_names["state"] = [
            f"state_{k}_diff" for k in STAT_KEYS
        ] + ["state_p0_to_move"]

        # temporal features: change since the reference turn
        if args.turn > args.history_turn:
            H = str(args.history_turn)

            D = np.zeros(
                (n, len(STAT_KEYS)),
                dtype=np.float32
            )

            for r, g in enumerate(games):
                current = g["snaps"][T]["p"]
                previous = g["snaps"][H]["p"]

                current_diff = np.array([
                    current[0][k] - current[1][k]
                    for k in STAT_KEYS
                ])

                previous_diff = np.array([
                    previous[0][k] - previous[1][k]
                    for k in STAT_KEYS
                ])

                D[r] = current_diff - previous_diff

            blocks["temporal"] = sparse.csr_matrix(D)

            feature_names["temporal"] = [
                f"change_{k}_diff_{args.history_turn}_to_{args.turn}"
                for k in STAT_KEYS
            ]

    # totals for the original (non-antisymmetric) ExtraTrees baseline
    blocks["_cards_total"] = (C[0] + C[1]).tocsr()
    return blocks, feature_names, y, vocab, names, agents


def stack(blocks, keys):
    return sparse.hstack([blocks[k] for k in keys], format="csr")


# --------------------------------------------------------------------------- models
class Antisymmetric:
    """Seat-symmetric wrapper: train on (X, y) + (-X, 1-y), predict by averaging both seat orders."""

    def __init__(self, base, dense=False):
        self.base, self.dense = base, dense

    def _prep(self, X):
        return X.toarray() if (self.dense and sparse.issparse(X)) else X

    def fit(self, X, y):
        Xa = sparse.vstack([X, -X], format="csr") if sparse.issparse(X) else np.vstack([X, -X])
        self.base.fit(self._prep(Xa), np.r_[y, 1 - y])
        return self

    def predict_proba(self, X):
        p = self.base.predict_proba(self._prep(X))[:, 1]
        q = self.base.predict_proba(self._prep(-X))[:, 1]
        p1 = 0.5 * (p + 1.0 - q)
        return np.c_[1 - p1, p1]


def make_lr(C):
    return lambda: Antisymmetric(make_pipeline(MaxAbsScaler(), LogisticRegression(C=C, max_iter=3000)))


def make_hgb(seed):
    return lambda: Antisymmetric(HistGradientBoostingClassifier(
        max_depth=3, learning_rate=0.05, max_iter=300, min_samples_leaf=20,
        l2_regularization=1.0, random_state=seed), dense=True)


def make_et(seed):  # your original model
    return lambda: ExtraTreesClassifier(n_estimators=300, max_features="sqrt", min_samples_leaf=2,
                                        class_weight="balanced", n_jobs=-1, random_state=seed)


def cross_validate(X, y, groups, factory, n_splits, repeats, seed):
    acc, auc, ll = [], [], []
    for r in range(repeats):
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed + r)
        for tr, te in cv.split(X, y, groups):
            m = factory().fit(X[tr], y[tr])
            p = np.clip(m.predict_proba(X[te])[:, 1], 1e-6, 1 - 1e-6)
            acc.append(accuracy_score(y[te], p >= 0.5))
            auc.append(roc_auc_score(y[te], p))
            ll.append(log_loss(y[te], p, labels=[0, 1]))
    f = lambda v: f"{np.mean(v):.4f}+/-{np.std(v):.4f}"
    return f(acc), f(auc), f(ll), float(np.mean(auc))


def agent_disjoint_evaluate(X, y, games, factory, repeats, test_fraction, seed):
    all_agents = sorted({
        a
        for g in games
        for a in g["agents"]
        if a
    })

    n_test_agents = max(2, round(len(all_agents) * test_fraction))
    results = []

    print(f"\nAgent-disjoint evaluation: {repeats} repetitions")
    print(f"Total agents: {len(all_agents)}")
    print(f"Selected test agents per repetition: {n_test_agents}")

    for r in range(repeats):
        rng = np.random.default_rng(seed + r)
        heldout = set(
            rng.choice(all_agents, size=n_test_agents, replace=False)
        )

        train_mask = np.array([
            len(g["agents"]) == 2
            and all(a and a not in heldout for a in g["agents"])
            for g in games
        ])

        test_mask = np.array([
            len(g["agents"]) == 2
            and all(a and a in heldout for a in g["agents"])
            for g in games
        ])

        excluded = len(games) - train_mask.sum() - test_mask.sum()

        X_train, y_train = X[train_mask], y[train_mask]
        X_test, y_test = X[test_mask], y[test_mask]

        train_agents = {
            a for g, keep in zip(games, train_mask) if keep
            for a in g["agents"] if a
        }
        test_agents = {
            a for g, keep in zip(games, test_mask) if keep
            for a in g["agents"] if a
        }

        assert train_agents.isdisjoint(test_agents)

        if (
            len(y_train) < 100
            or len(y_test) < 30
            or len(np.unique(y_train)) < 2
            or len(np.unique(y_test)) < 2
        ):
            print(
                f"  Repetition {r + 1}: skipped "
                f"(train={len(y_train)}, test={len(y_test)}, "
                f"test classes={len(np.unique(y_test))})"
            )
            continue

        model = factory().fit(X_train, y_train)
        p = np.clip(
            model.predict_proba(X_test)[:, 1],
            1e-6,
            1 - 1e-6
        )

        result = {
            "repetition": r + 1,
            "train_games": int(train_mask.sum()),
            "test_games": int(test_mask.sum()),
            "excluded_games": int(excluded),
            "train_agents": len(train_agents),
            "test_agents": len(test_agents),
            "accuracy": float(accuracy_score(y_test, p >= 0.5)),
            "roc_auc": float(roc_auc_score(y_test, p)),
            "log_loss": float(log_loss(y_test, p, labels=[0, 1])),
            "test_positive_rate": float(y_test.mean()),
        }
        results.append(result)

        print(
            f"  Run {r + 1}: "
            f"train={result['train_games']}, "
            f"test={result['test_games']}, "
            f"excluded={result['excluded_games']}, "
            f"agents={result['train_agents']}/{result['test_agents']}, "
            f"accuracy={result['accuracy']:.4f}, "
            f"AUC={result['roc_auc']:.4f}, "
            f"log-loss={result['log_loss']:.4f}"
        )

    if results:
        print("\nAgent-disjoint mean +/- std:")
        for metric in ("accuracy", "roc_auc", "log_loss"):
            values = [r[metric] for r in results]
            print(
                f"  {metric:<12} "
                f"{np.mean(values):.4f} +/- {np.std(values):.4f}"
            )

    return results

# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", required=True)
    ap.add_argument("--output", default="out")
    ap.add_argument("--group", default="deck", choices=["deck", "matchup", "agent", "none"])
    ap.add_argument("--turn", type=int, default=0, help="prediction turn")

    ap.add_argument("--history-turn", type=int, default=4, help="reference turn for temporal features")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--agent-holdout", action="store_true", help="run additional agent-disjoint evaluation")
    ap.add_argument("--agent-holdout-repeats", type=int, default=5)
    ap.add_argument("--agent-test-fraction", type=float, default=0.2)
    ap.add_argument("--min-agent-games", type=int, default=5)
    ap.add_argument("--C", type=float, default=0.1, help="LR inverse regularisation for the final model")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip-et", action="store_true", help="skip the slow ExtraTrees baseline")
    args = ap.parse_args()

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    games = load_games(args.games, args.turn, args.history_turn)
    if len(games) < 100:
        raise SystemExit(f"only {len(games)} usable games - need a real dataset")
    blocks, fnames, y, vocab, names, agents = build_blocks(games, args)
    # Grouping: fall back to a milder mode if the strict one collapses into a few giant groups
    order = [args.group] + [m for m in ("matchup", "none") if m != args.group]
    for mode in order:
        groups = build_groups(games, mode)
        sizes = np.bincount(groups)
        ok = len(sizes) >= 2 * args.folds and sizes.max() / len(games) <= 0.5
        print(f"group mode '{mode}': {len(sizes)} groups, largest holds {sizes.max() / len(games):.1%} of games"
              + ("" if ok else "  -> too coarse, falling back" if mode != "none" else ""))
        if ok or mode == "none":
            args.group = mode
            break
    if args.group == "none":
        print("  NOTE: no grouping -> scores may be optimistic if decks/agents repeat across games.")
    print(f"games={len(games)}  P(player0 wins)={y.mean():.3f}  cards={len(vocab)}  "
          f"agents(>= {args.min_agent_games} games)={len(agents)}")

    # (name, feature blocks, model factory)
    pre = ["cards", "first", "opening"]
    exps = []
    if not args.skip_et:
        exps.append(("ExtraTrees  decks (original)", ["cards", "_cards_total"], make_et(args.seed)))
    exps += [
        ("LogReg  cards",                 ["cards"],                    make_lr(args.C)),
        ("LogReg  cards+first",           ["cards", "first"],           make_lr(args.C)),
        ("LogReg  cards+first+opening",   pre,                          make_lr(args.C)),
        ("LogReg  +agents",               pre + ["agents"],             make_lr(args.C)),
        ("HistGB  +agents",               pre + ["agents"],             make_hgb(args.seed)),
    ]
    if args.turn:
        st = pre + ["agents", "state"]

        if args.turn > args.history_turn:
            st += ["temporal"]

        suffix = (
            f"state@turn{args.turn}"
            f"_change_since_{args.history_turn}"
            if args.turn > args.history_turn
            else f"state@turn{args.turn}"
        )

        exps += [
            (f"LogReg  +{suffix}", st, make_lr(args.C)),
            (f"HistGB  +{suffix}", st, make_hgb(args.seed))
        ]

        # ---- optional agent-disjoint evaluation
    if args.agent_holdout:
        if not args.turn:
            raise SystemExit(
                "--agent-holdout requires --turn"
            )

        if not 0 < args.agent_test_fraction < 1:
            raise SystemExit(
                "--agent-test-fraction must be between 0 and 1"
            )

        holdout_keys = pre + ["agents", "state"]

        if args.turn > args.history_turn:
            holdout_keys += ["temporal"]

        X_holdout = stack(blocks, holdout_keys)

        holdout_results = agent_disjoint_evaluate(
            X_holdout,
            y,
            games,
            make_hgb(args.seed),
            args.agent_holdout_repeats,
            args.agent_test_fraction,
            args.seed
        )

        (out / "agent_holdout_results.json").write_text(
            json.dumps(holdout_results, indent=2),
            encoding="utf-8"
        )

        print(
            f"\nSaved agent-disjoint results to "
            f"{out}/agent_holdout_results.json"
        )

    print(f"\n{args.folds}-fold x {args.repeats} repeats, grouped by '{args.group}'")
    print(f"{'model / features':<34}{'accuracy':<17}{'ROC-AUC':<17}{'log-loss':<17}")
    results = []
    for name, keys, factory in exps:
        X = stack(blocks, keys)
        acc, auc, ll, auc_mean = cross_validate(X, y, groups, factory, args.folds, args.repeats, args.seed)
        print(f"{name:<34}{acc:<17}{auc:<17}{ll:<17}", flush=True)
        results.append({"model": name, "accuracy": acc, "roc_auc": auc, "log_loss": ll})
    (out / "cv_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("(majority-class accuracy would be "
          f"{max(y.mean(), 1 - y.mean()):.4f}; log-loss of a coin flip is 0.6931)")

    # ---- final fit on all data: interpretable seat-symmetric logistic regression
    keys = pre + ["agents"]

    if args.turn:
        keys += ["state"]

        if args.turn > args.history_turn:
            keys += ["temporal"]

    X = stack(blocks, keys)
    names_all = sum((fnames[k] for k in keys), [])
    model = make_lr(args.C)().fit(X, y)
    lr = model.base.steps[-1][1]
    scale = model.base.steps[0][1].scale_
    coef = lr.coef_[0] / scale  # coefficient per raw unit (e.g. per extra copy of a card)

    rows = sorted(zip(names_all, coef), key=lambda t: -abs(t[1]))
    with (out / "coefficients.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["feature", "coefficient_log_odds_per_unit"])
        w.writerows(rows)

    agent_rows = sorted(((n.replace("agent_", "", 1), c) for n, c in zip(names_all, coef) if n.startswith("agent_")),
                        key=lambda t: -t[1])
    with (out / "agent_ratings.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["agent", "rating_log_odds"])
        w.writerows(agent_rows)

    print("\nTop 15 card effects (log-odds per extra copy, player-independent):")
    for n_, c in [r for r in rows if r[0].startswith("card_")][:15]:
        print(f"  {n_:<50}{c:+.3f}")
    other = [r for r in rows if not r[0].startswith(("card_", "agent_"))]
    print("\nNon-card effects:")
    for n_, c in other:
        print(f"  {n_:<50}{c:+.3f}")
    if agent_rows:
        print("\nStrongest / weakest agents:")
        for n_, c in agent_rows[:3] + agent_rows[-3:]:
            print(f"  {n_:<50}{c:+.3f}")

    joblib.dump({"model": model, "features": names_all, "args": vars(args)}, out / "model_lr.joblib", compress=3)
    print(f"\nSaved to {out}/: cv_results.json, coefficients.csv, agent_ratings.csv, model_lr.joblib")


if __name__ == "__main__":
    main()
