"""
Two-stage multi-year model — train on 2022-2025, test on 2026.

Stage 1 (team-season, ~256 rows): team quality + seed → games played
Stage 2 (player-season, ~3300 rows): player stats   → tournament ppg

Final prediction: stage1_games × stage2_ppg

Evaluation:
  - Primary: train 2022-2025, predict 2026 (true holdout)
  - Secondary: leave-one-year-out CV on 2022-2025 to select hyperparams

Outputs:
  models/ms_s1.pkl, models/ms_s2.pkl, models/ms_s2_feats.pkl
  data/processed/multi_year_test_predictions_2026.csv
"""

import os
import numpy as np
import pandas as pd
import joblib

from sklearn.linear_model import Ridge
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from scipy.stats import spearmanr

PROC   = os.path.join(os.path.dirname(__file__), "..", "data", "processed")
MODELS = os.path.join(os.path.dirname(__file__), "..", "models")
os.makedirs(MODELS, exist_ok=True)

YR_ORDER = {"Fr": 1, "So": 2, "Jr": 3, "Sr": 4}

# Seed + two orthogonal strength signals. Keeping the set small eliminates the
# multicollinearity that flips Ridge coefficients (WL_pct, WAB, Barthag all went
# negative with 13 correlated features, causing Seed weight to collapse to ~0).
S1_FEATS = [
    "Seed",
    "tm_Barthag",  # best single distilled team-quality metric
    "tm_WAB",      # wins above bubble — captures SOS-adjusted performance
]


def load():
    path = os.path.join(PROC, "model_dataset_multi_year.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(
            "model_dataset_multi_year.csv not found — run build_multi_year_dataset.py first"
        )
    df = pd.read_csv(path)
    df["Yr_enc"] = df["Yr"].map(YR_ORDER).fillna(2.5)
    return df


def make_team_df(df):
    """One row per tournament team-season."""
    tourn = df[df["tourn_games"] > 0].copy()
    avail = [c for c in S1_FEATS if c in tourn.columns]
    team_df = (tourn.groupby(["year", "Team"])
               .first()[["tourn_games"] + avail]
               .reset_index())
    for c in avail:
        team_df[c] = pd.to_numeric(team_df[c], errors="coerce")
    return team_df, avail


def s2_feat_cols(df):
    ID_COLS   = {"Player", "Team", "Conf", "Yr", "Pos_category", "Player_ID", "year"}
    DROP_COLS = {"tourn_games", "tourn_pts", "tourn_ppg", "Hgt_in", "Seed"}
    exclude   = ID_COLS | DROP_COLS
    feats = [
        c for c in df.columns
        if c not in exclude and df[c].dtype in ("float64", "int64", "float32", "int32")
    ]
    if "Yr_enc" not in feats:
        feats.append("Yr_enc")
    return list(dict.fromkeys(feats))


def build_s1():
    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("model",  Ridge(alpha=1.0)),
    ])


def build_s2():
    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("model",  GradientBoostingRegressor(
            n_estimators=400, learning_rate=0.05,
            max_depth=3, min_samples_leaf=5,
            subsample=0.8, random_state=42,
        )),
    ])


def metrics(y_true, y_pred, label=""):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae  = mean_absolute_error(y_true, y_pred)
    r2   = r2_score(y_true, y_pred)
    sp   = spearmanr(y_true, y_pred).statistic
    tag  = f"[{label}]" if label else ""
    print(f"  {tag:30s} RMSE {rmse:6.3f}  MAE {mae:6.3f}  R² {r2:6.3f}  Spearman {sp:.3f}")
    return {"RMSE": rmse, "MAE": mae, "R2": r2, "Spearman": sp}


def predict_year(s1, s2, s2_feats, team_df, df_tourn, year):
    """Run both stages for a given held-out year, return predictions df."""
    td = team_df[team_df["year"] == year]
    s1_avail = [c for c in S1_FEATS if c in td.columns]
    pred_g = np.clip(s1.predict(td[s1_avail]), 1, 6)
    game_map = dict(zip(td["Team"], pred_g))

    players = df_tourn[df_tourn["year"] == year].copy()
    pred_ppg = np.clip(s2.predict(players[s2_feats]), 0, None)
    players["pred_games"] = players["Team"].map(game_map).fillna(1.0)
    players["pred_ppg"]   = pred_ppg
    players["pred_total"] = (players["pred_games"] * players["pred_ppg"]).round(2)
    return players


def run():
    print("=== Two-Stage Multi-Year Model ===\n")

    df = load()
    years_avail = sorted(df["year"].unique())
    train_years = [y for y in years_avail if y < 2026]
    test_year   = 2026

    print(f"Years available:  {years_avail}")
    print(f"Training on:      {train_years}")
    print(f"Testing on:       {test_year}\n")

    df_tourn = df[df["tourn_games"] > 0].copy().reset_index(drop=True)
    df_tourn["tourn_ppg"] = (df_tourn["tourn_pts"] / df_tourn["tourn_games"]).round(4)

    # Contributors only for Stage 2 training (exclude DNPs)
    df_s2 = df_tourn[df_tourn["tourn_pts"] > 0].copy().reset_index(drop=True)

    team_df, s1_avail = make_team_df(df)
    s2_feats          = s2_feat_cols(df_tourn)

    print(f"Stage 1 training rows (team-seasons): {len(team_df[team_df['year'].isin(train_years)])}")
    print(f"Stage 2 training rows (contributors):  {len(df_s2[df_s2['year'].isin(train_years)])}")
    print(f"Stage 2 test rows (all tourn players): {len(df_tourn[df_tourn['year'] == test_year])}")
    print(f"Stage 2 features: {len(s2_feats)}\n")

    # -----------------------------------------------------------------------
    # Leave-one-year-out CV on training years (model selection / sanity check)
    # -----------------------------------------------------------------------
    print("=== Leave-One-Year-Out CV (2022-2025) ===")
    loyo_rows = []
    for val_year in train_years:
        tr_years = [y for y in train_years if y != val_year]

        s1_tr = team_df[team_df["year"].isin(tr_years)]
        s1_va = team_df[team_df["year"] == val_year]
        s1 = build_s1()
        s1.fit(s1_tr[s1_avail], s1_tr["tourn_games"])
        pred_g  = np.clip(s1.predict(s1_va[s1_avail]), 1, 6)
        game_map = dict(zip(s1_va["Team"], pred_g))

        s2_tr = df_s2[df_s2["year"].isin(tr_years)]
        s2_va = df_tourn[df_tourn["year"] == val_year]
        s2 = build_s2()
        s2.fit(s2_tr[s2_feats], s2_tr["tourn_ppg"])
        pred_ppg = np.clip(s2.predict(s2_va[s2_feats]), 0, None)

        for i, (_, row) in enumerate(s2_va.iterrows()):
            pg = game_map.get(row["Team"], 1.0)
            loyo_rows.append({
                "year":        val_year,
                "Player":      row["Player"],
                "Team":        row["Team"],
                "tourn_games": row["tourn_games"],
                "pts_per_game":row.get("pts_per_game", np.nan),
                "tourn_pts":   row["tourn_pts"],
                "pred_games":  round(pg, 2),
                "pred_ppg":    round(float(pred_ppg[i]), 3),
                "pred_total":  round(pg * float(pred_ppg[i]), 2),
            })

    loyo = pd.DataFrame(loyo_rows)
    for yr in train_years:
        sub = loyo[loyo["year"] == yr]
        metrics(sub["tourn_pts"], sub["pred_total"], f"{yr}")
    print()
    metrics(loyo["tourn_pts"], loyo["pred_total"], "all train years combined")
    print()

    # -----------------------------------------------------------------------
    # Train on 2022-2025, evaluate on 2026
    # -----------------------------------------------------------------------
    print("=== Final Evaluation: Train 2022-2025 → Test 2026 ===\n")

    s1_train = team_df[team_df["year"].isin(train_years)]
    s2_train = df_s2[df_s2["year"].isin(train_years)]

    s1_full = build_s1()
    s1_full.fit(s1_train[s1_avail], s1_train["tourn_games"])

    print("Stage 1 coefficients (full model):")
    coefs = s1_full.named_steps["model"].coef_
    for feat, coef in sorted(zip(s1_avail, coefs), key=lambda x: -abs(x[1])):
        arrow = "←" if (feat == "Seed" and coef > 0) or (feat != "Seed" and coef < 0) else ""
        print(f"  {feat:<25s} {coef:+.4f}  {arrow}")
    print()

    s2_full = build_s2()
    s2_full.fit(s2_train[s2_feats], s2_train["tourn_ppg"])

    test_players = predict_year(s1_full, s2_full, s2_feats,
                                team_df, df_tourn, test_year)

    print("Stage 1 — games played (2026 teams):")
    stage1_test = team_df[team_df["year"] == test_year].copy()
    stage1_test["pred_games"] = np.clip(s1_full.predict(stage1_test[s1_avail]), 1, 6)
    stage1_test["error_games"] = (stage1_test["pred_games"] - stage1_test["tourn_games"]).round(2)
    metrics(stage1_test["tourn_games"], stage1_test["pred_games"], "stage 1 (games)")
    print()
    show_cols = ["Team", "Seed", "tm_Barthag", "tm_WAB", "tourn_games", "pred_games", "error_games"]
    avail_show = [c for c in show_cols if c in stage1_test.columns]
    print(stage1_test.sort_values("pred_games", ascending=False)[avail_show].head(20).to_string(index=False))
    print()

    print("Combined — total tournament points (all 2026 tourn players):")
    metrics(test_players["tourn_pts"], test_players["pred_total"], "combined total (2026)")
    print()

    print("Combined — contributors only (tourn_pts > 0):")
    contrib = test_players[test_players["tourn_pts"] > 0]
    metrics(contrib["tourn_pts"], contrib["pred_total"], "contributors (2026)")
    print()

    # -----------------------------------------------------------------------
    # Top 20 predicted scorers for 2026
    # -----------------------------------------------------------------------
    print("--- Top 20 predicted for 2026 ---")
    top20 = (test_players.sort_values("pred_total", ascending=False)
             [["Player","Team","pts_per_game","tourn_games","tourn_pts",
               "pred_games","pred_ppg","pred_total"]]
             .head(20))
    top20["pred_games"] = top20["pred_games"].round(2)
    top20["pred_ppg"]   = top20["pred_ppg"].round(2)
    print(top20.to_string(index=False))

    print("\n--- Top 10 actual 2026 scorers with predictions ---")
    top10_actual = (test_players.sort_values("tourn_pts", ascending=False)
                    [["Player","Team","tourn_games","tourn_pts",
                      "pred_games","pred_ppg","pred_total"]]
                    .head(10))
    top10_actual["pred_games"] = top10_actual["pred_games"].round(2)
    top10_actual["pred_ppg"]   = top10_actual["pred_ppg"].round(2)
    print(top10_actual.to_string(index=False))

    # -----------------------------------------------------------------------
    # Save
    # -----------------------------------------------------------------------
    joblib.dump(s1_full,  os.path.join(MODELS, "ms_s1.pkl"))
    joblib.dump(s2_full,  os.path.join(MODELS, "ms_s2.pkl"))
    joblib.dump(s2_feats, os.path.join(MODELS, "ms_s2_feats.pkl"))

    out = os.path.join(PROC, "multi_year_test_predictions_2026.csv")
    test_players[["Player","Team","year","pts_per_game","tourn_games","tourn_pts",
                  "pred_games","pred_ppg","pred_total"]].to_csv(out, index=False)
    print(f"\nSaved predictions -> {out}")
    print("Saved models -> models/ms_s1.pkl, ms_s2.pkl, ms_s2_feats.pkl")


if __name__ == "__main__":
    run()
