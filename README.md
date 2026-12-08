# Pokémon TCG Match Outcome Prediction

A Python machine-learning project for extracting structured information
from Pokémon Trading Card Game battle replays and predicting the match
winner from deck composition, player identity, and in-game state.

The main experiment compares several classifiers and evaluates them with
grouped cross-validation. The current strongest configuration uses
board-state information at turn 12, together with the change in state
since turn 8.

## Project scope

This README documents the Pokémon TCG replay-prediction pipeline and its
supporting baseline.

It covers:

-   Streaming extraction of compact game records from replay JSON files.
-   Feature engineering for deck composition, opening hands, agents,
    turn order, and board state.
-   Comparison of Extra Trees, Logistic Regression, and
    HistGradientBoosting.
-   Seat-symmetric training and prediction.
-   Grouped cross-validation and optional agent-disjoint evaluation.

The separate weakest project is intentionally excluded.

## Project structure

``` text
pokemon_ml_project/
├── data/
│   ├── raw/
│   │   └── battles/                 # Original replay JSON files
│   └── processed/
│       ├── games.jsonl              # Extracted game records
│       └── games_test.jsonl         # Optional smaller/test dataset
│
├── src/
│   ├── extract_games.py             # Streaming replay extraction
│   ├── train_improved.py            # Main model comparison and evaluation
│   └── train_tcg.py                 # Original Extra Trees baseline
│
├── analysis/
│   └── analyze_importance.py        # Additional feature analysis
│
├── audits/
│   └── tcg_audit/
│       ├── audit_report.json
│       └── card_id_map.csv
│
├── outputs/
│   └── experiments/
│       ├── base/                    # Main temporal experiments
│       └── improved/                # Earlier experiments
│
├── requirements.txt
├── README.md
└── .gitignore
```

The exact directory names may differ slightly between working copies.
The commands below assume the paths shown above. If `extract_games.py`
or `train_improved.py` are in subdirectories such as `src/extraction/`
or `src/models/`, adjust the script paths accordingly.

## Requirements

-   Python 3.10 or newer recommended.
-   The packages listed in `requirements.txt`.
-   The original replay JSON files for extraction.
-   Sufficient disk space for the raw replay collection and processed
    dataset.

Install dependencies from the project root:

``` powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

For faster replay parsing, `ijson` can use its `yajl2_c` backend when
the required native dependency is available. The extractor prints the
active backend at startup.

## Data pipeline

### 1. Raw replay data

Place the original replay `.json` files under:

``` text
data/raw/battles/
```

The extraction script reads the replay files as a stream rather than
loading each complete replay into memory. This is useful because most of
the raw data consists of large per-step visualized game states.

### 2. Extract compact game records

Run from the project root:

``` powershell
python src/extract_games.py --data "data/raw/battles" --output "data/processed/games.jsonl" --workers 4
```

For a small test run:

``` powershell
python src/extract_games.py --data "data/raw/battles" --output "data/processed/games_test.jsonl" --workers 4 --limit 50
```

To resume an interrupted extraction:

``` powershell
python src/extract_games.py --data "data/raw/battles" --output "data/processed/games.jsonl" --workers 4 --resume
```

The extractor writes one JSON object per usable game. Each record
contains:

-   Match label: `1` means player 0 won; `0` means player 1 won.
-   Agent/team names and episode identifier, when available.
-   First player.
-   Both decklists as card-ID/count mappings.
-   Card-ID-to-name mappings.
-   Opening draws recorded from replay logs.
-   Compact player-state snapshots at selected turns.
-   Pokémon IDs observed on the board during the extracted portion of
    the replay.

The configured snapshot targets are turns 2, 4, 6, 8, 10, 12, 16, and
20. A snapshot is recorded at the first available state whose turn is at
least the target, while still in the first round. Consequently, the
stored snapshot's actual turn can be later than its target.

The extractor stops reading a replay once all configured snapshot
targets have been collected. Games that do not contain the required
replay information may be skipped.

**Resume limitation:** the current `--resume` implementation identifies
completed files by basename. If different subdirectories contain files
with identical names, they may be treated as the same file during
resume.

### 3. Processed dataset

The output is a newline-delimited JSON file (`.jsonl`). It is
substantially smaller and faster to load repeatedly than the original
replay collection.

The main training script filters out games that do not contain the
requested target-turn snapshot. If temporal features are requested, it
also requires the reference-turn snapshot.

## Model and feature engineering

The main training script is `train_improved.py`.

### Feature groups

  -----------------------------------------------------------------------
  Feature group                       Description
  ----------------------------------- -----------------------------------
  Cards                               Difference in the number of copies
                                      of each card in player 0's and
                                      player 1's decks

  Agents                              Signed one-hot representation of
                                      the two agents; used to learn
                                      relative agent effects

  First player                        Indicates which player goes first

  Opening hand                        Difference in the number of Energy
                                      cards in the recorded opening hands

  State                               Player 0 minus player 1 differences
                                      in board-state statistics at the
                                      selected turn

  Temporal                            Change in the player-state
                                      differences between the reference
                                      turn and prediction turn
  -----------------------------------------------------------------------

The state statistics include remaining Prize cards, Pokémon in play,
Bench size, Active Pokémon HP, total Pokémon HP, attached Energy, hand
size, deck size, discard size, and status conditions. The state block
also includes which player is to move.

The temporal block measures how the player-to-player difference in each
statistic changed between the reference and prediction snapshots.

The current implementation computes an additional Pokémon-count
opening-hand matrix, but does not add it to the feature blocks.
Therefore, the trained model currently uses the opening Energy
difference, not an opening Pokémon-count difference.

### Seat symmetry

The main model uses antisymmetric features: player 0's value minus
player 1's value.

For the seat-symmetric models, training data is augmented with the
swapped representation:

-   Original sample: `(X, y)`
-   Seat-swapped sample: `(-X, 1-y)`

Predictions are averaged across both seat orders. This enforces the
expected symmetry: swapping the players should swap the predicted
winner.

The original Extra Trees baseline is retained for comparison and does
not use the same antisymmetric wrapper.

### Models compared

The script evaluates:

-   Extra Trees on deck features (the original baseline).
-   Logistic Regression with progressively larger feature sets.
-   HistGradientBoosting with agent features.
-   Logistic Regression and HistGradientBoosting with turn-state and
    temporal features, when `--turn` is specified.

The final saved model is a seat-symmetric Logistic Regression model
fitted on all eligible games. It is saved for interpretability and later
inference; it is not necessarily the best-performing classifier in the
comparison. In the current turn-12 experiment, HistGradientBoosting has
the stronger cross-validation metrics.

## Evaluation methodology

### Grouped cross-validation

The default grouping mode is `deck`. Games sharing either player's deck
are assigned to the same group. If this produces too few large groups
for cross-validation, the script falls back to `matchup`, which groups
games by the unordered pair of decks.

The available modes are:

-   `deck`: games sharing either deck are kept together.
-   `matchup`: games with the same pair of decks are kept together.
-   `agent`: games sharing an agent are kept together.
-   `none`: ordinary ungrouped folds; potentially optimistic when decks
    or agents repeat.

The script checks whether the selected grouping is too coarse and may
fall back to a less restrictive mode. The actual grouping mode is
printed in the run output and should be reported with the metrics.

The default evaluation is 5-fold stratified group cross-validation
repeated 3 times. Reported values are the mean and standard deviation
across the resulting folds.

### Agent-disjoint evaluation

The optional `--agent-holdout` evaluation repeatedly selects a subset of
agents for testing. Training games contain only agents outside the
held-out set; test games contain only held-out agents. Games containing
one training agent and one held-out agent are excluded.

This provides a separate test of generalization to agents not
represented in training. Results can have high variance because the
number of eligible test games may be small.

## Current experiment

The following results are from the turn-12 experiment using the
processed dataset and the command shown below.

**Configuration**

-   Prediction turn: 12
-   Reference turn: 8
-   Eligible games: 2,751
-   Card vocabulary: 163 cards
-   Agents meeting the minimum-game threshold: 55
-   Cross-validation: 5 folds × 3 repeats
-   Actual grouping: `matchup` (the default `deck` grouping collapsed to
    one group and was too coarse)

**Model comparison**

  ---------------------------------------------------------------------------------
  Model / feature set                Accuracy            ROC-AUC           Log-loss
  ------------------------ ------------------ ------------------ ------------------
  ExtraTrees --- original     0.5627 ± 0.0306    0.6053 ± 0.0524    0.7057 ± 0.0561
  deck baseline                                                  

  Logistic Regression ---     0.5393 ± 0.0330    0.5651 ± 0.0480    0.6976 ± 0.0213
  cards                                                          

  Logistic Regression ---     0.5499 ± 0.0390    0.5684 ± 0.0456    0.6973 ± 0.0210
  cards + first player                                           

  Logistic Regression ---     0.5499 ± 0.0322    0.5712 ± 0.0454    0.6966 ± 0.0208
  cards + first + opening                                        

  Logistic Regression ---     0.5633 ± 0.0294    0.5935 ± 0.0407    0.6890 ± 0.0225
  plus agents                                                    

  HistGradientBoosting ---    0.5895 ± 0.0299    0.6371 ± 0.0330    0.6633 ± 0.0160
  plus agents                                                    

  Logistic Regression ---     0.6934 ± 0.0181    0.7564 ± 0.0166    0.5882 ± 0.0156
  state at turn 12 +                                             
  change since turn 8                                            

  **HistGradientBoosting           **0.7114 ±         **0.7791 ±         **0.5653 ±
  --- state at turn 12 +             0.0146**           0.0132**           0.0137**
  change since turn 8**                                          
  ---------------------------------------------------------------------------------

The majority-class accuracy for this dataset is 0.5358. A coin-flip
predictor has a log-loss of approximately 0.6931.

The best result in this experiment is HistGradientBoosting with the
turn-12 state and temporal features. These metrics are cross-validation
estimates, not a guarantee of performance on every future match. They
should be compared only with experiments using clearly documented and
comparable data and validation splits.

## Training commands

Run commands from the project root.

### Main turn-12 experiment

``` powershell
python src/train_improved.py --games "data/processed/games.jsonl" --output "outputs/experiments/base/temporal_turn12_from8" --turn 12 --history-turn 8
```

### Turn-10 experiment

``` powershell
python src/train_improved.py --games "data/processed/games.jsonl" --output "outputs/experiments/base/temporal_turn10_from8" --turn 10 --history-turn 8
```

### Agent-disjoint evaluation

``` powershell
python src/train_improved.py --games "data/processed/games.jsonl" --output "outputs/experiments/agent_holdout/turn12" --turn 12 --history-turn 8 --agent-holdout --agent-holdout-repeats 20 --agent-test-fraction 0.2
```

### Useful options

  ------------------------------------------------------------------------------
  Argument                    Purpose                                    Default
  --------------------------- --------------------- ----------------------------
  `--games`                   Input JSONL dataset                       Required

  `--output`                  Experiment output                            `out`
                              directory             

  `--group`                   Grouping mode:                              `deck`
                              `deck`, `matchup`,    
                              `agent`, or `none`    

  `--turn`                    Prediction turn;                               `0`
                              enables state         
                              features              

  `--history-turn`            Reference turn for                             `4`
                              temporal features     

  `--folds`                   Number of                                      `5`
                              cross-validation      
                              folds                 

  `--repeats`                 Number of CV                                   `3`
                              repetitions           

  `--min-agent-games`         Minimum games                                  `5`
                              required for an agent 
                              feature               

  `--C`                       Logistic Regression                          `0.1`
                              inverse               
                              regularization        
                              strength              

  `--seed`                    Random seed                                   `42`

  `--skip-et`                 Skip the Extra Trees                           Off
                              baseline              

  `--agent-holdout`           Run additional                                 Off
                              agent-disjoint        
                              evaluation            

  `--agent-holdout-repeats`   Number of                                      `5`
                              agent-holdout         
                              repetitions           

  `--agent-test-fraction`     Fraction of agents                           `0.2`
                              selected for holdout  
  ------------------------------------------------------------------------------

## Output files

Each training run creates its output directory and writes:

  -----------------------------------------------------------------------
  File                                Contents
  ----------------------------------- -----------------------------------
  `cv_results.json`                   Cross-validation metrics for each
                                      evaluated model

  `coefficients.csv`                  Logistic Regression coefficients
                                      for all final-model features

  `agent_ratings.csv`                 Relative agent coefficients from
                                      the final Logistic Regression fit

  `model_lr.joblib`                   Fitted Logistic Regression
                                      pipeline, feature names, and run
                                      arguments

  `agent_holdout_results.json`        Agent-disjoint results, when that
                                      option is enabled
  -----------------------------------------------------------------------

The coefficient values are model associations conditional on the other
included features. They should not be interpreted as causal card effects
or definitive rankings of card strength. Agent coefficients are relative
estimates and can be influenced by deck choice, opponents, and sample
size.

## Original Extra Trees baseline

`train_tcg.py` is the earlier replay model. It reads replay JSON files,
extracts the initial player decks, builds card-count and aggregate deck
features, and trains an Extra Trees classifier using a stratified random
train/test split.

Example:

``` powershell
python src/train_tcg.py --data "data/raw/battles" --output "outputs/experiments/original_baseline" --trees 200
```

This baseline is useful as a historical point of comparison, but its
random split does not provide the same protection against repeated decks
or matchups as the grouped evaluation in `train_improved.py`. Its score
should therefore not be compared directly with grouped cross-validation
results as if the validation protocols were equivalent.

If the baseline script is moved, verify its `card_id_map.csv` path. The
supplied version looks for `tcg_audit/card_id_map.csv` relative to the
script's directory; with the current project structure, the map is under
`audits/tcg_audit/card_id_map.csv`.

## Limitations and future work

-   **Dataset coverage:** later-turn snapshots are available for fewer
    games. A later prediction turn may improve metrics while reducing
    the number of eligible matches.
-   **Agent generalization:** grouped matchup validation and
    agent-disjoint evaluation test different forms of generalization.
    Both should be reported where possible.
-   **Agent ratings:** agent identity may encode deck choice, play
    style, and opponent distribution in addition to skill.
-   **Card effects:** coefficients are conditional associations, not
    causal estimates.
-   **Opening-hand features:** the current model uses the recorded
    Energy-card count difference. The Pokémon-count calculation in the
    current script is not connected to the feature matrix.
-   **Replay extraction:** snapshots represent the first state at or
    after each target turn in round 1, not necessarily the exact target
    turn.
-   **Baseline evaluation:** the original Extra Trees model uses a
    random split and may be optimistic when similar decks occur in both
    partitions.

Potential improvements include stronger replay-data audits, more
reliable card-type metadata for opening-hand features, calibration
analysis, additional agent-holdout repetitions, and evaluation on a
separately collected set of matches.

## Reproducibility

For reproducible experiments:

1.  Keep the processed dataset unchanged between comparisons.
2.  Record the exact command, prediction turn, reference turn, grouping
    mode, and random seed.
3.  Keep each experiment's output files together.
4.  Report the actual grouping mode printed by the script, including any
    automatic fallback.
5.  Avoid comparing scores produced by different validation protocols
    without explaining the difference.

--------------------------------------

*Use of AI: ChatGPT (Free version) was used to assist with code fixes and suggest potential improvements. It was also used to prepare documentation files, which were subsequently reviewed by a human.*