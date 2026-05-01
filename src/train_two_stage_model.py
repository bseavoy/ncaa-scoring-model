"""
Two-stage tournament points predictor — 2026

Stage 1 (team, 64 rows):   team quality + seed → expected games played
Stage 2 (player, 824 rows): player season stats → tournament pts per game

Prediction: pred_total = clip(stage1_games, 1, 6) × clip(stage2_ppg, 0, None)

Evaluation: team-stratified 5-fold CV — both stages are trained on the same
training-fold teams so held-out players are completely unseen by either stage.

Outputs:
  models/two_stage_s1.pkl         — fitted Stage 1 pipeline
  models/two_stage_s2.pkl         — fitted Stage 2 pipeline
  models/two_stage_s2_feats.pkl   — Stage 2 feature list
  data/processed/two_stage_oof_predictions_2026.csv
"""

import os
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.linear_model import Ridge
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from scipy.stats import spearmanr

PROC   = os.path.join(os.path.dirname(__file__), "..", "data", "processed")
RAW    = os.path.join(os.path.dirname(__file__), "..", "data", "raw")
MODELS = os.path.join(os.path.dirname(__file__), "..", "models")
os.makedirs(MODELS, exist_ok=True)

TOURN_NAME_MAP = {
    "California Baptist": "Cal Baptist",
    "Iowa State":         "Iowa St.",
    "Kennesaw State":     "Kennesaw St.",
    "McNeese":            "McNeese St.",
    "Miami (FL)":         "Miami FL",
    "Miami (OH)":         "Miami OH",
    "Michigan State":     "Michigan St.",
    "North Dakota State": "North Dakota St.",
    "Ohio State":         "Ohio St.",
    "Queens (NC)":        "Queens",
    "St. John's (NY)":    "St. John's",
    "Tennessee State":    "Tennessee St.",
    "UConn":              "Connecticut",
    "UNC":                "North Carolina",
    "Utah State":         "Utah St.",
    "Wright State":       "Wright St.",
}

YR_ORDER = {"Fr": 1, "So": 2, "Jr": 3, "Sr": 4}

S1_FEATS = [
    "Seed",
    "tm_Barthag", "tm_AdjOE", "tm_AdjDE",
    "tm_T_Rank",  "tm_SOS",   "tm_WAB",
    "sr_W", "sr_WL_pct", "sr_SRS",
    "sr_Tm_Pts_pg", "sr_Opp_Pts_pg", "sr_ORtg_sr",
]


def load_data():
    df = pd.read_csv(os.path.join(PROC, "model_dataset_2026.csv"))

    tourn = pd.read_csv(os.path.join(RAW, "tournament_results_2026.csv"))
    tourn["Team"] = tourn["Team"].map(
        lambda x: TOURN_NAME_MAP.get(str(x).strip(), str(x).strip())
    )
    tourn["Seed"] = pd.to_numeric(tourn["Seed"], errors="coerce")
    seeds = tourn.groupby("Team")["Seed"].first().reset_index()
    df = df.merge(seeds, on="Team", how="left")
    return df


def make_team_df(df):
    """One row per tournament team with team-level features + seed + games."""
    tourn = df[df["tourn_games"] > 0].copy()
    avail_s1 = [c for c in S1_FEATS if c in tourn.columns]
    team_df = (tourn.groupby("Team")
               .first()[["tourn_games"] + avail_s1]
               .reset_index())
    for c in avail_s1:
        team_df[c] = pd.to_numeric(team_df[c], errors="coerce")
    return team_df, avail_s1


def s2_feat_cols(df):
    """Same feature exclusions as the single-stage model, plus Seed excluded."""
    ID_COLS   = {"Player", "Team", "Conf", "Yr", "Pos_category", "Player_ID"}
    DROP_COLS = {"tourn_games", "tourn_pts", "tourn_ppg", "Hgt_in", "Seed"}
    exclude   = ID_COLS | DROP_COLS
    feats = [
        c for c in df.columns
        if c not in exclude and df[c].dtype in ("float64","int64","float32","int32")
    ]
    if "Yr_enc" not in feats:
        feats.append("Yr_enc")
    # deduplicate while preserving order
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
            n_estimators=300, learning_rate=0.05,
            max_depth=3, min_samples_leaf=5,
            subsample=0.8, random_state=42,
        )),
    ])


def metrics(y_true, y_pred, label=""):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae  = mean_absolute_error(y_true, y_pred)
    r2   = r2_score(y_true, y_pred)
    sp   = spearmanr(y_true, y_pred).statistic
    prefix = f"[{label}] " if label else ""
    print(f"  {prefix}RMSE {rmse:.3f}  MAE {mae:.3f}  R² {r2:.3f}  Spearman {sp:.3f}")
    return {"RMSE": rmse, "MAE": mae, "R2": r2, "Spearman": sp}


def run():
    print("=== Two-Stage Tournament Points Predictor — 2026 ===\n")

    df = load_data()
    df["Yr_enc"] = df["Yr"].map(YR_ORDER).fillna(2.5)

    df_tourn = df[df["tourn_games"] > 0].copy().reset_index(drop=True)
    df_tourn["tourn_ppg"] = (df_tourn["tourn_pts"] / df_tourn["tourn_games"]).round(4)

    # Stage 2 trains only on players who actually contributed (tourn_pts > 0).
    # DNPs and non-contributors score 0 regardless of team quality — including them
    # collapses predicted ppg toward zero for everyone, even star players.
    df_s2 = df_tourn[df_tourn["tourn_pts"] > 0].copy().reset_index(drop=True)

    team_df, s1_avail = make_team_df(df)
    s2_feats          = s2_feat_cols(df_s2)
    teams             = team_df["Team"].values

    print(f"Stage 1: {len(team_df)} teams, {len(s1_avail)} features")
    print(f"Stage 2: {len(df_s2)} contributors (of {len(df_tourn)} tourn players), {len(s2_feats)} features")
    print(f"Stage 2 target (tourn_ppg, contributors only) — mean: {df_s2['tourn_ppg'].mean():.2f}, "
          f"std: {df_s2['tourn_ppg'].std():.2f}, max: {df_s2['tourn_ppg'].max():.2f}\n")

    # -----------------------------------------------------------------------
    # Team-stratified 5-fold CV
    # -----------------------------------------------------------------------
    np.random.seed(42)
    fold_assign = np.array_split(np.random.permutation(teams), 5)

    oof_rows = []

    for fold_i, val_teams in enumerate(fold_assign):
        val_set   = set(val_teams)
        train_set = set(teams) - val_set

        # Stage 1
        s1_tr = team_df[team_df["Team"].isin(train_set)]
        s1_va = team_df[team_df["Team"].isin(val_set)]
        s1 = build_s1()
        s1.fit(s1_tr[s1_avail], s1_tr["tourn_games"])
        pred_g = np.clip(s1.predict(s1_va[s1_avail]), 1, 6)
        game_map = dict(zip(s1_va["Team"], pred_g))

        # Stage 2 — train on contributors from training teams, predict all tourn players in val
        s2_tr = df_s2[df_s2["Team"].isin(train_set)]
        s2_va = df_tourn[df_tourn["Team"].isin(val_set)]
        s2 = build_s2()
        s2.fit(s2_tr[s2_feats], s2_tr["tourn_ppg"])
        pred_ppg = np.clip(s2.predict(s2_va[s2_feats]), 0, None)

        for i, (_, row) in enumerate(s2_va.iterrows()):
            pg = game_map[row["Team"]]
            oof_rows.append({
                "Player":       row["Player"],
                "Team":         row["Team"],
                "tourn_games":  row["tourn_games"],
                "pts_per_game": row["pts_per_game"],
                "tourn_pts":    row["tourn_pts"],
                "tourn_ppg":    row["tourn_ppg"],
                "pred_games":   round(pg, 2),
                "pred_ppg":     round(float(pred_ppg[i]), 3),
                "pred_total":   round(pg * float(pred_ppg[i]), 2),
            })

    oof = pd.DataFrame(oof_rows)

    print("=== Team-Stratified 5-Fold CV ===")
    metrics(oof["tourn_pts"].values,  oof["pred_total"].values, "combined total")
    metrics(oof["tourn_ppg"].values,  oof["pred_ppg"].values,   "stage 2 ppg")
    print()

    # -----------------------------------------------------------------------
    # Full fit
    # -----------------------------------------------------------------------
    s1_full = build_s1()
    s1_full.fit(team_df[s1_avail], team_df["tourn_games"])

    s2_full = build_s2()
    s2_full.fit(df_s2[s2_feats], df_s2["tourn_ppg"])

    joblib.dump(s1_full, os.path.join(MODELS, "two_stage_s1.pkl"))
    joblib.dump(s2_full, os.path.join(MODELS, "two_stage_s2.pkl"))
    joblib.dump(s2_feats, os.path.join(MODELS, "two_stage_s2_feats.pkl"))
    print("Saved Stage 1 and Stage 2 models.\n")

    # Stage 1: how well does it predict games played?
    s1_pred_full = np.clip(s1_full.predict(team_df[s1_avail]), 1, 6)
    print("=== Stage 1 full-fit (64 teams, games played) ===")
    metrics(team_df["tourn_games"].values, s1_pred_full, "games")
    print(f"  Seed coefficient: {s1_full.named_steps['model'].coef_[s1_avail.index('Seed')]:.3f}"
          if "Seed" in s1_avail else "")
    print()

    # Stage 1 LOO for honest estimate with 64 teams
    from sklearn.model_selection import LeaveOneOut
    loo_games_true, loo_games_pred = [], []
    for tr, va in LeaveOneOut().split(team_df):
        m = build_s1()
        m.fit(team_df.iloc[tr][s1_avail], team_df.iloc[tr]["tourn_games"])
        loo_games_pred.append(float(np.clip(m.predict(team_df.iloc[va][s1_avail]), 1, 6)))
        loo_games_true.append(float(team_df.iloc[va]["tourn_games"]))
    print("=== Stage 1 LOO-CV (games played) ===")
    metrics(loo_games_true, loo_games_pred, "games LOO")
    print()

    # Full-fit predictions on all tournament players
    team_df["pred_games"] = s1_pred_full
    game_map_full = dict(zip(team_df["Team"], team_df["pred_games"]))

    df_tourn["pred_ppg"]   = np.clip(s2_full.predict(df_tourn[s2_feats]), 0, None)
    df_tourn["pred_games"] = df_tourn["Team"].map(game_map_full)
    df_tourn["pred_total"] = (df_tourn["pred_games"] * df_tourn["pred_ppg"]).round(2)

    print("--- Top 20 predicted scorers (full fit, two-stage) ---")
    top20 = (df_tourn.sort_values("pred_total", ascending=False)
             [["Player","Team","pts_per_game","tourn_games",
               "tourn_pts","pred_games","pred_ppg","pred_total"]]
             .head(20))
    top20["pred_games"] = top20["pred_games"].round(2)
    top20["pred_ppg"]   = top20["pred_ppg"].round(2)
    print(top20.to_string(index=False))

    print("\n--- Top 10 actual scorers (OOF / honest predictions) ---")
    oof_top = (oof.sort_values("tourn_pts", ascending=False)
               [["Player","Team","tourn_games","tourn_pts",
                 "pred_games","pred_ppg","pred_total"]]
               .head(10))
    print(oof_top.to_string(index=False))

    # Save OOF
    oof.to_csv(os.path.join(PROC, "two_stage_oof_2026.csv"), index=False)
    print("\nSaved OOF predictions -> data/processed/two_stage_oof_2026.csv")


if __name__ == "__main__":
    run()
