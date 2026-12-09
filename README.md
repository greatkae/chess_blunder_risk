# Blunder Risk: predicting when chess players blunder

**Live app:** https://kwakuschessapp.streamlit.app  
**Project blog:** https://greatkae.github.io/chess_blunder_risk

A senior Data Science project at BYU-Idaho by Kwaku Agyeman-Manu Junior. The model estimates the probability that a player blunders on the next move, from information known before the move: both ratings, the clock, and how hard the position is. The app reads a position from a board screenshot, runs the model, and explains the estimate.

## What it does

1. **Upload a screenshot** of any chess board. The app finds the board, reads the 64 squares, and shows what it read. Doubtful squares are highlighted and any square can be corrected.
2. **Set the game:** your rating, the opponent's rating, the time control, and the time left (for example `9:30`).
3. **Read the estimate:** blunder risk, how it compares with the average move (4.7%), a SHAP chart of what drives it, and a curve of how the clock changes it.

## Definition and data

- **Data:** [Lichess open database](https://database.lichess.org) (CC0), May 2017. 11,693,919 games scanned; the 957,369 with engine evaluations (8.2%) were sampled at random down to 20,000 games and 1,254,154 labeled moves.
- **Blunder:** a move that lowers the mover's win probability by more than 20 percentage points (win probability = 1 / (1 + exp(-0.00368 x centipawns))). 4.56% of moves qualify. Thresholds of 10, 15 and 30 points are reported as sensitivity checks.
- **Features:** ratings; the clock before the move as a share of game length, plus time control; and Stockfish difficulty features (depth 10, top 5 moves): number of legal moves, gap between the best and second-best move, number of near-best moves, spread across the top 5, evaluation, pieces, material and check.
- **Models:** logistic regression and LightGBM, with whole games kept on one side of the train/test split.

## Results

PR-AUC on held-out games (random guessing = 0.048):

| Features | Logistic regression | LightGBM |
|---|---|---|
| Rating only | 0.068 | 0.064 |
| + clock | 0.075 | 0.080 |
| + difficulty | 0.176 | 0.225 |
| + difficulty + clock | 0.185 | **0.244** |

The full LightGBM model is **5.1x better than random guessing** at ranking blunder-prone moves (ROC-AUC 0.853, log loss 0.151). Rating alone reaches 1.3x, so the full model is 3.8x the rating-only score. Position difficulty carries most of the signal.

Three checks on whether it holds up:

- **Other time controls:** trained on blitz, tested on unseen rapid and bullet games, difficulty features keep a 4.4x to 5.5x lift.
- **A later month:** tested on May 2018, the full model scores 0.228 (4.6x) against 0.244 (5.1x) on held-out 2017 games, and the average predicted rate (4.87%) matches the actual one (4.92%).
- **Balanced positions only:** 0.234 PR-AUC (4.85x), so the result does not depend on lopsided positions.

## Limits

- One month of 2017 for training and one later month for checking, on Lichess games that have engine analysis.
- "Difficulty" measures how costly a mistake would be. It does not measure how easy the right move is to see, so obvious forced moves can still score a high risk.
- Stockfish runs at depth 10, the same setting for training and for the app.
- A screenshot cannot show castling rights or en passant, so the app assumes neither. You enter the side to move and the move number.
- The board reader was trained on rendered Lichess piece styles. Screenshots from unfamiliar piece sets can have misread squares, which is why doubtful squares are highlighted.
- The estimate describes typical players at a rating level. It is not a verdict on any single move.

## Run it locally

```bash
git clone https://github.com/greatkae/chess_blunder_risk.git
cd chess_blunder_risk
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
brew install stockfish libomp        # macOS; on Linux: apt install stockfish
streamlit run app/app.py
```

The trained models (`models/`) are included in the repository.

## Reproduce the analysis

Download a monthly `.pgn.zst` file from Lichess into `data/raw/`, then, from the project folder with the environment active:

```bash
python src/blunderrisk/ingest.py data/raw/<file>.pgn.zst 20000
python src/blunderrisk/label.py data/interim/<file>_sample.parquet
python src/blunderrisk/features.py data/processed/<file>_labeled.parquet 3000
python src/blunderrisk/train.py data/processed/<file>_labeled.parquet data/processed/<file>_features.parquet
python src/blunderrisk/validate.py data/processed/<file>_labeled.parquet data/processed/<file>_features.parquet
```

`PROJECT_LOG.md` records every decision, result and caveat in detail. Tests: `pytest`.

## Repository layout

| Path | Contents |
|---|---|
| `app/` | Streamlit site: `app.py` (navigation), `ui.py` (shared look), `views/` (Home, Try it, How it works, Results, About) |
| `src/blunderrisk/` | Pipeline: ingest, label, features, train, validate, board finder and board reader |
| `scripts/` | Training script for the board classifier |
| `models/` | Saved blunder model and board classifier |
| `reports/` | Charts and result tables |
| `blog/` | Quarto blog (four posts) |
| `tests/` | Tests for labeling and the board reader |
| `PROJECT_LOG.md` | Running record of decisions and results |

## Credits

Game data from the Lichess open database (CC0). Position analysis with [Stockfish](https://stockfishchess.org). Piece artwork used to train the board reader comes from the open-source Lichess piece sets. Related work: Anderson, Kleinberg and Mullainathan (2016) on human error against a benchmark of perfection; McIlroy-Young et al. (2020) on aligning chess AI with human behavior.
