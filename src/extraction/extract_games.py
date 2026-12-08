#!/usr/bin/env python3
"""
extract_games.py - ONE streaming pass over the replay JSONs -> compact games.jsonl

Why: the 40 GB are mostly the per-step `visualize` snapshots. Parsing them on every
experiment is the slow part. Run this once (multi-process), then train_improved.py
works on a ~tens-of-MB file and every experiment takes seconds.

Per game it keeps:
  - label (1 = player 0 won, 0 = player 1 won; same convention as train_tcg.py)
  - agent / team names (for a skill rating)
  - firstPlayer
  - both decklists as {card_id: count}, plus id -> name
  - opening hand (first 7 Draw logs per player)
  - small board-state summaries at fixed turns (SNAP_TURNS)

Usage:
  python extract_games.py --data /path/to/replays --output games.jsonl --workers 6
  python extract_games.py --data /path/to/replays --output games.jsonl --limit 50   # quick test
  python extract_games.py ... --resume      # skip files already in the output
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import ijson  # pip install ijson ; install yajl2_c backend for ~10x speed if possible

SNAP_TURNS = (2, 4, 6, 8, 10, 12, 16, 20)   # board snapshots are taken at the first state with turn >= T
OPENING_HAND = 7
STATUS_KEYS = ("asleep", "burned", "confused", "paralyzed", "poisoned")


def player_stats(p):
    """Small numeric summary of one player's side of the board."""
    active = p.get("active") or []
    bench = p.get("bench") or []
    mons = list(active) + list(bench)
    hand = p.get("hand")
    deck = p.get("deck")
    return {
        "prize": len(p.get("prize") or []),          # prizes REMAINING (fewer = better)
        "mons": len(mons),
        "bench": len(bench),
        "active_hp": sum(m.get("hp", 0) for m in active),
        "hp_total": sum(m.get("hp", 0) for m in mons),
        "energy": sum(len(m.get("energies") or []) for m in mons),
        "hand": p.get("handCount", len(hand) if isinstance(hand, list) else 0),
        "deck": p.get("deckCount", len(deck) if isinstance(deck, list) else 0),
        "discard": len(p.get("discard") or []),
        "status": sum(bool(p.get(k)) for k in STATUS_KEYS),
    }


def mon_ids(p):
    """Ids of every Pokemon on the board (incl. pre-evolutions) -> lets us tell Pokemon from trainers/energy."""
    ids = set()
    for m in list(p.get("active") or []) + list(p.get("bench") or []):
        if "id" in m:
            ids.add(m["id"])
        for pre in m.get("preEvolution") or []:
            if "id" in pre:
                ids.add(pre["id"])
    return ids


def process_file(path):
    """Returns ('ok', record) or ('skip', reason, path)."""
    path = str(path)
    try:
        with open(path, "rb") as f:
            rewards = next(ijson.items(f, "rewards"), None)
        with open(path, "rb") as f:
            info = next(ijson.items(f, "info"), None) or {}

        if not isinstance(rewards, list) or len(rewards) < 2:
            return ("skip", "missing_rewards", path)
        a, b = float(rewards[0]), float(rewards[1])
        if a == b:
            return ("skip", "tied", path)

        decks, names = None, {}
        opening = [[], []]
        first_player = -1
        pokemon_ids = set()
        snaps = {}
        pending = list(SNAP_TURNS)

        with open(path, "rb") as f:
            # visualize holds the full-information state after every step (first agent only)
            for i, snap in enumerate(ijson.items(f, "steps.item.item.visualize.item")):
                cur = snap.get("current") or {}
                players = cur.get("players") or []
                if len(players) < 2:
                    continue

                if decks is None:
                    decks = []
                    for p in players[:2]:
                        counts = {}
                        for c in p.get("deck") or []:
                            cid = c.get("id")
                            if cid is None:
                                continue
                            counts[str(cid)] = counts.get(str(cid), 0) + 1
                            names[str(cid)] = c.get("name", "")
                        decks.append(counts)

                if i <= 4:  # opening draws are in the first few snapshots' logs
                    for lg in snap.get("logs") or []:
                        if lg.get("type") == "Draw" and lg.get("playerIndex") in (0, 1):
                            h = opening[lg["playerIndex"]]
                            if len(h) < OPENING_HAND:
                                h.append(lg.get("cardId"))

                if cur.get("firstPlayer", -1) in (0, 1):
                    first_player = cur["firstPlayer"]

                for p in players[:2]:
                    pokemon_ids |= mon_ids(p)                

                turn = cur.get("turn", 0)
                while pending and turn >= pending[0] and cur.get("round", 1) == 1:
                    T = pending.pop(0)
                    snaps[str(T)] = {
                        "turn": turn,
                        "to_move": cur.get("yourIndex", -1),
                        "p": [player_stats(players[0]), player_stats(players[1])],
                    }
                if not pending:
                    break  # got everything we need; do not parse the rest of the file

        if not decks or not decks[0] or not decks[1]:
            return ("skip", "no_decks", path)

        teams = info.get("TeamNames") or [None, None]

        agents = [
            str(team) if team is not None else ""
            for team in teams[:2]
        ]

        while len(agents) < 2:
            agents.append("")

        rec = {
            "file": os.path.basename(path),
            "episode_id": info.get("EpisodeId"),
            "agents": agents,
            "label": int(a > b),
            "first_player": first_player,
            "decks": decks,
            "names": names,
            "opening": opening,
            "pokemon_ids": sorted(pokemon_ids),
            "snaps": snaps,
        }
        return ("ok", rec)
    except Exception as e:  # corrupt / truncated file etc.
        return ("skip", f"error:{type(e).__name__}", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="folder with replay .json files")
    ap.add_argument("--output", default="games.jsonl")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    print(f"ijson backend: {ijson.backend}  (want 'yajl2_c'; 'python' is much slower)")
    files = sorted(p for p in Path(args.data).rglob("*.json") if p.is_file())
    out = Path(args.output)

    done = set()
    if args.resume and out.exists():
        with out.open(encoding="utf-8") as f:
            for line in f:
                try:
                    done.add(json.loads(line)["file"])
                except Exception:
                    pass
        files = [p for p in files if p.name not in done]
        print(f"resume: {len(done)} already done")
    if args.limit:
        files = files[: args.limit]

    print(f"{len(files)} files, {args.workers} workers")
    skipped, ok, t0 = {}, 0, time.time()
    mode = "a" if args.resume else "w"
    with out.open(mode, encoding="utf-8") as fo, Pool(args.workers) as pool:
        for n, res in enumerate(pool.imap_unordered(process_file, files, chunksize=4), 1):
            if res[0] == "ok":
                fo.write(json.dumps(res[1], separators=(",", ":")) + "\n")
                ok += 1
            else:
                skipped[res[1]] = skipped.get(res[1], 0) + 1
            if n % 25 == 0 or n == len(files):
                rate = n / (time.time() - t0)
                print(f"{n}/{len(files)}  ok={ok}  skipped={skipped}  {rate:.2f} files/s", flush=True)
    print(f"done: {ok} games -> {out}")


if __name__ == "__main__":
    sys.exit(main())
