# Methodology

## Problem
For a position about to be played, estimate P(the side to move blunders).

## Labels
A move is a blunder when the mover's engine evaluation drops by at least 200 centipawns
(`blunder_threshold_cp`). Guards: positions already lost (<= -800 cp) are ignored, mate
scores are converted to large centipawn values, and a win-probability version
(`is_blunder_prob`, logistic of the centipawn score, drop >= 0.15, ignoring drops between
two clearly winning positions) is stored alongside. Training uses the centipawn label.

## Leakage prevention
1. Features use only `fen_before`, ratings, ply, the clock at the start of the turn, the
   increment, and (optionally) `eval_before`. The move, `eval_after`, drops and labels are
   never inputs. Test: `tests/test_features.py::test_strict_no_post_move_leakage`.
2. **Clock:** Lichess `[%clk]` is the clock after the move, so the pre-move clock is derived
   from the mover's previous move. Test: `tests/test_clock_leakage.py`.
3. **Splits:** by game and by time. Games are sorted by start timestamp; the earliest 70% of
   positions train, the next 15% validate, the last 15% test. A game never spans two splits
   (`assert_no_game_leakage`). Tuning and early stopping use validation only; the test split
   is evaluated once per model.
4. **eval_before ablation:** every model is trained with and without it. The live model
   excludes it because a live system has no precomputed engine evaluation.

## Models and tuning
Baselines: majority class, logistic regression. Main models: XGBoost and LightGBM, tuned
with Optuna (TPE, 8 trials, validation log loss, 60,000-row training subsample), then refit
on the full training split with early stopping. The deployed model is the non-baseline with
the lowest **validation** log loss. Separate models per rating band were also trained and
compared with the single global model.

## Calibration
Probabilities are post-processed with isotonic regression fitted on the validation split
(Platt scaling is available via config). Raw LightGBM was already close to calibrated here,
so the calibrator changes little; both are reported.

## Metrics
PR-AUC (headline, because blunders are about 9% of moves), ROC-AUC, log loss, Brier score
and expected calibration error (10 quantile bins).

## Explanations
Exact TreeSHAP contributions (log-odds) from the tree model natively, no extra dependency
at serving time. A test checks they sum to the model margin. Contributions are mapped to
plain-English phrases, and a heatmap marks attacked, undefended and pinned pieces and king
danger squares.

## Risk bands
Relative to the training base rate: low < 0.5x, moderate < 2x, high < 4x, very high above.
