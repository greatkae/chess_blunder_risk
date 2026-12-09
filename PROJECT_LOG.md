# Project log: Predicting Human Blunders in Chess

Running record of decisions, results and caveats. Update it as the project moves. The final write-up and poster draw from this file.

## Question

Can a model predict the probability that a player blunders on a given move, from information known before the move (rating, clock, position difficulty)? Final deliverable: an interactive Streamlit app where a user uploads a board picture and gets a risk estimate with an explanation.

## Data

- Source: Lichess open database (CC0), monthly `.pgn.zst` files of rated standard games. Lichess only; chess.com was dropped on purpose.
- Data type: semi-structured, sequential event-log data. Each game is a block of text with headers; each move carries `[%clk]` (clock after the move) and, for about 8% of games, `[%eval]` (Stockfish evaluation, White's point of view). The parser turns it into a move-level table grouped by game.
- Main month: May 2017. 11,693,919 games scanned; 957,369 (8.2%) had engine evaluations.
- Evaluated games are self-selected (likely requested analysis), so results describe analyzed games.

## Pipeline (`src/blunderrisk/`)

| Step | File | What it does |
|---|---|---|
| 1 | `ingest.py` | Streams the file, keeps a uniform random sample of evaluated games (reservoir sampling, seed 42), one row per move |
| 2 | `label.py` | Converts evaluations to win probability, flags a blunder when the mover's win probability drops more than 20 points |
| 3 | `explore.py`, `by_timecontrol.py` | Blunder rate by clock bucket, overall and by time control |
| 4 | `features.py` | Stockfish (depth 10, top 5 moves) difficulty features for the position before each move |
| 5 | `train.py` | Four feature sets x logistic regression and LightGBM; calibration and SHAP charts |
| 6 | `validate.py` | Blitz-to-rapid/bullet transfer; balanced-positions check |
| 7 | `validate_month.py` | Train on one month, test on a later month |
| 8 | `board_finder.py` | Finds the board in a screenshot from the repeating grid of 9 lines per direction |
| 9 | `board_reader.py` | Classifies the 64 squares into 13 classes; builds the FEN |
| 10 | `scripts/train_board_classifier.py` | Trains the square classifier on rendered Lichess piece styles |
| 11 | `app/` | Streamlit site: Home, Try it, How it works, Results, About |

Reproduce (from the project folder, environment active):

```
python src/blunderrisk/ingest.py data/raw/<file>.pgn.zst 20000
python src/blunderrisk/label.py data/interim/<file>_sample.parquet
python src/blunderrisk/explore.py data/processed/<file>_labeled.parquet
python src/blunderrisk/by_timecontrol.py data/processed/<file>_labeled.parquet
python src/blunderrisk/features.py data/processed/<file>_labeled.parquet 3000
python src/blunderrisk/train.py data/processed/<file>_labeled.parquet data/processed/<file>_features.parquet
python src/blunderrisk/validate.py data/processed/<file>_labeled.parquet data/processed/<file>_features.parquet
```

Requires Stockfish (`brew install stockfish`) and, on a Mac, `brew install libomp` for LightGBM.

## Decisions and why

- **Blunder label:** centipawns -> win probability with `1/(1+exp(-0.00368208*cp))` (Lichess curve); blunder = drop of more than 0.20. Threshold sensitivity is reported (10 / 15 / 20 / 30 points).
- **Random sample across the whole file:** the first version took the first 1,000 evaluated games (biased toward the start of the month). Replaced with reservoir sampling. The blunder rate barely moved (4.52% -> 4.56%).
- **Clock feature uses the time BEFORE the move.** The clock in the data is the time after the move, which reflects how long the player thought. The model uses the player's previous reading (starting time on a first move).
- **Clock as a share of game length** (`clock_before / (base + 40 x increment)`) plus time-control dummies, because absolute seconds mean different things in bullet and rapid.
- **Game-level train/test splits.** Moves within a game are correlated, so a game is never split across train and test.
- **Metrics:** PR-AUC (the blunder rate is about 5%), reported as a multiple of random guessing ("lift"); log loss; calibration. ROC-AUC as a secondary number.
- **Features never use the move actually played.** Difficulty features come from the position alone.
- **Time control categories:** Lichess rule, estimated length = base + 40 x increment: under 180 s bullet, under 480 s blitz, under 1500 s rapid, else classical.

## Results so far (May 2017)

Sample: 20,000 random evaluated games, 1,280,566 moves, 1,254,154 labeled. Blunder rate 4.56% at the 20-point threshold (10.28% / 6.53% / 4.56% / 2.44% at 10 / 15 / 20 / 30).

**Blunder rate by clock remaining (after the move):** 0-10 s 8.4%, 10-20 s 7.0%, 20-30 s 6.1%, 30-60 s 4.6%, 1-2 min 5.0%, 2-5 min 3.9%, 5+ min 3.8%. The small bump at 1-2 minutes comes from mixing time controls; within each time control the rate falls with time (one small, within-noise exception in blitz). Seconds are not comparable across time controls (2-5 min left: blitz 3.6%, rapid 5.1%).

**Features:** 3,000 games, 188,226 positions, depth 10, 62 minutes on a MacBook Air with 6 workers. After joining: 187,191 moves, 2,982 games, blunder rate 4.67%. Held-out test blunder rate 4.83%.

**Models (PR-AUC on held-out games; random guessing = 0.048):**

| Features | Logistic | LightGBM |
|---|---|---|
| Rating only | 0.068 | 0.064 |
| + clock | 0.075 | 0.080 |
| + difficulty | 0.176 | 0.225 |
| + difficulty + clock | 0.185 | 0.244 |

Full LightGBM: ROC-AUC 0.853, log loss 0.151. Predicted probabilities match actual rates from 0% to 23% (slight underprediction near 9%). SHAP ranks `wp_range_top5`, `best_wp`, `mover_elo` and `ply` highest.

**Validation:**
- Trained on blitz, tested on unseen rapid and bullet: difficulty features reach 4.4x-4.6x random guessing (blitz held-out 5.5x); rating only 1.1x-1.4x. The clock adds little and does not transfer reliably (rapid 4.6x -> 4.5x, bullet 4.4x -> 4.5x), and blitz-trained clock features under-predict rapid and bullet blunder rates.
- Later month (train on 80% of May 2017 games, test on all of May 2018; 2018 sample: 6,000 games, 380,844 labeled moves, 5.02% blunder rate, features for 1,500 games / 93,447 moves): full LightGBM PR-AUC 0.228 (4.6x random guessing) vs 0.244 (5.1x) on held-out 2017 games; ROC-AUC 0.847 vs 0.853. Mean predicted blunder rate 4.87% vs actual 4.92%, so the probabilities stay calibrated. Rating only 1.3x; rating + difficulty 4.3x; the clock adds about +0.015 PR-AUC, as in 2017.
- Balanced positions only (best win probability 20%-80%, 113,433 moves): full LightGBM 0.234 PR-AUC (4.85x) vs 0.068 for rating only, so the result does not depend on already-lost positions.

## Board reader and app

**Input design.** The user uploads a screenshot; typing a FEN stays as a backup. A text position loses the picture of the whole board, and a screenshot is the input people actually have.

**Finding the board (`board_finder.py`).** An 8x8 grid produces nine evenly spaced lines per direction. The finder measures edge strength, searches for the window with the strongest nine-line comb, fits the lines to sub-pixel positions, and uses a checkerboard test to break ties. Minimum board size is 40% of the shorter image side. The crop box is draggable (streamlit-cropper, square aspect ratio), with a live orange 8x8 grid preview.

**Reading the pieces (`board_reader.py`).** A small MLP (384, 128) classifies each square into 13 classes (six pieces per side plus empty). Training images are pieces rendered from 41 Lichess piece styles on random board colors, with highlights, move dots and rings, blur, noise, and neighbor-intrusion crop offsets. Features are background-subtracted RGB (the square minus its own border median), absolute gray, and the border median. Orientation is guessed from where the white pieces are. Squares below 0.85 confidence are highlighted, and the user can fix any square. The app refuses to score an illegal position.

**What a screenshot cannot show.** The user enters side to move and move number. Castling rights and en passant are assumed absent.

**Accuracy.** Measured on rendered boards: 99.8% of squares and about 90% of whole boards exactly right on Lichess default pieces. On piece styles held out of training, 79% to 87% of squares. The author tested real Lichess and chess.com screenshots in the live app and the reader worked; no systematic real-screenshot error rate was recorded.

**Reader development (decisions).** The "disguised" piece style hurt accuracy and was excluded. First end-to-end accuracy was 68% because of crop misalignment; neighbor-intrusion augmentation, small box refinement (limited to +/-1.5%) and the geometric board finder fixed it. A larger network and richer features were tried and dropped: training exceeded an hour with no gain worth the cost.

**Determinism bug (fixed).** The same position gave different risk estimates on repeat runs because Stockfish kept its hash tables between searches, so its evaluation drifted (win probability 0.512, 0.5156, 0.5258 for one position). The app now starts each analysis fresh (`game=object()`, which sends `ucinewgame`) and caches results by FEN, so White to move, then Black, then White returns the identical number. The training run did not need this change.

**App features.** Time left is typed as m:ss (for example 9:30; a plain number is seconds). Output: blunder risk, multiple of the 4.7% average, near-best moves, a SHAP chart of the top seven drivers, and a clock-risk curve.

## Deployment

- App: https://kwakuschessapp.streamlit.app (Streamlit Community Cloud, branch `main`, file `app/app.py`, Python 3.12).
- Dependencies pinned in `requirements.txt` to the versions used on the author's Mac (streamlit 1.50.0, streamlit-cropper 0.2.2, chess 1.11.2, polars 1.36.1, lightgbm 4.6.0, scikit-learn 1.6.1, shap 0.49.1, joblib 1.5.3, matplotlib 3.9.4, numpy 2.0.2, pandas 2.3.3, pillow 11.3.0) so the saved model loads the same way. `packages.txt` installs Stockfish. The cloud runs Debian's Stockfish package, which can differ from the Mac version by a few tenths of a percentage point.
- Model files `models/blunder_lgbm.joblib` and `models/board_classifier.joblib` are tracked in git; `data/` is not.
- Blog: Quarto site in `blog/`, four posts, published to GitHub Pages at https://greatkae.github.io/chess_blunder_risk with `quarto publish gh-pages blog`.
- Code: https://github.com/greatkae/chess_blunder_risk

## Wording of the headline result

The full model scores 5.1x random guessing (0.244 against a 4.8% blunder rate). Rating alone scores 1.3x random guessing. Against rating alone the full model is 3.8x (0.244 / 0.064). Do not describe 5x as "better than rating alone."

## Caveats for the write-up

- Later-month validation uses one month (May 2018, about 1,500 games), 12 months after the training month and in the same season. Some of the same players appear in both months.
- Evaluated games are a self-selected subset of all games.
- The label uses Lichess's evaluations; features use Stockfish at depth 10 (different engine settings add noise, not leakage).
- A blunder needs the mover's win probability above 20% before the move, so already-lost positions cannot contain one. Checked with the balanced-positions test.
- Observational data: the findings describe associations, not causes (for example, time pressure and blunders).
- Logistic odds ratios for the difficulty features are unstable because those features overlap; use SHAP for importance.
- Classical games are too few (about 8,000 moves in the feature sample) for time-control conclusions.
- **Difficulty measures the cost of an error, not how easy the right move is to see.** In the built-in rook-endgame example, White can capture a free rook, and the model still reports a 21% blunder risk because the best move is far better than every alternative. Obviousness is not in the features. A candidate improvement is attacked and hanging pieces, king exposure, and whether the best move is a capture.
- The screenshot reader was measured on rendered boards; real-screenshot accuracy was checked by hand, not measured.
- The estimate describes typical players at a rating level. It does not judge any single move.

## Open items

- Poster charts (author is making the poster): rating band, game phase, rating-by-clock heatmap, single-game story.
- Final deck: update the "Next steps" slide and add the app, later-month validation and model results (deferred by the author).
- Optional model improvement: obviousness features (hanging pieces, captures, king exposure), then retrain and re-validate.
- Done: text/FEN and screenshot app, SHAP explanation, hosting, README, blog, Word write-up.

## Prior work (mention casually)

Anderson, Kleinberg and Mullainathan (2016): position difficulty dominated blunder prediction. McIlroy-Young et al. (2020, Maia) included blunder prediction.
