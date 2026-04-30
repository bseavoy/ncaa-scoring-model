"""
Model training — NCAA tournament points scorer, 2026
Input:  data/processed/model_dataset_2026.csv
Output: models/rf_model.pkl
        models/gbm_model.pkl
        models/feature_names.pkl  (ordered list used at fit time)
        models/cv_results.csv

Only players on tournament teams are used (tourn_games > 0, 824 rows).
Target: tourn_pts = season pts/game * tournament games played by team.

Two models are trained and 5-fold CV compared:
  1. RandomForestRegressor
  2. GradientBoostingRegressor

The better CV RMSE model is saved as models/best_model.pkl.
"""

import os
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import KFold, cross_validate
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from scipy.stats import spearmanr

PROC   = os.path.join(os.path.dirname(__file__), "..", "data", "processed")
MODELS = os.path.join(os.path.dirname(__file__), "..", "models")
os.makedirs(MODELS, exist_ok=True)

# ---------------------------------------------------------------------------
# Feature preparation
# ---------------------------------------------------------------------------
# Columns to exclude from features
ID_COLS     = ["Player", "Team", "Conf", "Yr", "Pos_category", "Player_ID"]
DROP_FEATS  = [
    "tourn_games", "tourn_pts",
    # 58.6% null in tournament subset — too sparse to impute usefully
    "Hgt_in",
]
# Yr ordinal encoding
YR_ORDER = {"Fr": 1, "So": 2, "Jr": 3, "Sr": 4}


def prepare(df: pd.DataFrame):
    df = df.copy()

    # Ordinal-encode Yr; unknown values → median (2.5)
    df["Yr_enc"] = df["Yr"].map(YR_ORDER).fillna(2.5)

    exclude = set(ID_COLS + DROP_FEATS)
    feat_cols = [c for c in df.columns
                 if c not in exclude
                 and df[c].dtype in ["float64", "int64", "float32", "int32"]]
    feat_cols.append("Yr_enc")

    X = df[feat_cols].copy()
    y = df["tourn_pts"].values
    return X, y, feat_cols


# ---------------------------------------------------------------------------
# Cross-validation helper
# ---------------------------------------------------------------------------
def cv_metrics(pipeline, X, y, n_splits=5, seed=42):
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    rmse_scores, mae_scores, r2_scores, spear_scores = [], [], [], []
    for train_idx, val_idx in kf.split(X):
        X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_tr, y_val = y[train_idx], y[val_idx]
        pipeline.fit(X_tr, y_tr)
        preds = pipeline.predict(X_val)
        preds = np.clip(preds, 0, None)
        rmse_scores.append(np.sqrt(mean_squared_error(y_val, preds)))
        mae_scores.append(mean_absolute_error(y_val, preds))
        r2_scores.append(r2_score(y_val, preds))
        spear_scores.append(spearmanr(y_val, preds).statistic)
    return {
        "rmse_mean": np.mean(rmse_scores), "rmse_std": np.std(rmse_scores),
        "mae_mean":  np.mean(mae_scores),  "mae_std":  np.std(mae_scores),
        "r2_mean":   np.mean(r2_scores),   "r2_std":   np.std(r2_scores),
        "spearman_mean": np.mean(spear_scores), "spearman_std": np.std(spear_scores),
    }


# ---------------------------------------------------------------------------
# Feature importance plot
# ---------------------------------------------------------------------------
def plot_importance(model, feat_cols, name, top_n=25):
    importances = model.named_steps["model"].feature_importances_
    idx = np.argsort(importances)[::-1][:top_n]
    top_names  = [feat_cols[i] for i in idx]
    top_values = importances[idx]

    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(range(top_n), top_values[::-1], color="steelblue")
    ax.set_yticks(range(top_n))
    ax.set_yticklabels(top_names[::-1], fontsize=9)
    ax.set_xlabel("Feature Importance (mean decrease in impurity)")
    ax.set_title(f"{name} — Top {top_n} Features")
    plt.tight_layout()
    out = os.path.join(MODELS, f"feature_importance_{name.lower().replace(' ','_')}.png")
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"  Saved importance plot -> {out}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def train():
    print("Loading dataset...")
    df_all  = pd.read_csv(os.path.join(PROC, "model_dataset_2026.csv"))
    df      = df_all[df_all["tourn_games"] > 0].reset_index(drop=True)
    print(f"  Tournament subset: {len(df)} players from {df['Team'].nunique()} teams")

    X, y, feat_cols = prepare(df)
    print(f"  Features: {len(feat_cols)}")
    print(f"  Target (tourn_pts) — mean: {y.mean():.2f}, std: {y.std():.2f}, max: {y.max():.2f}")

    imputer = SimpleImputer(strategy="median")

    rf_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("model",  RandomForestRegressor(
            n_estimators=500, max_features="sqrt",
            min_samples_leaf=3, random_state=42, n_jobs=-1
        )),
    ])

    gbm_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("model",  GradientBoostingRegressor(
            n_estimators=500, learning_rate=0.05,
            max_depth=4, min_samples_leaf=5,
            subsample=0.8, random_state=42
        )),
    ])

    models = {"Random Forest": rf_pipe, "Gradient Boosting": gbm_pipe}
    results = {}

    for name, pipe in models.items():
        print(f"\n[{name}] 5-fold CV...")
        m = cv_metrics(pipe, X, y)
        results[name] = m
        print(f"  RMSE:     {m['rmse_mean']:.3f} ± {m['rmse_std']:.3f}")
        print(f"  MAE:      {m['mae_mean']:.3f} ± {m['mae_std']:.3f}")
        print(f"  R²:       {m['r2_mean']:.3f} ± {m['r2_std']:.3f}")
        print(f"  Spearman: {m['spearman_mean']:.3f} ± {m['spearman_std']:.3f}")

    # Save CV results
    cv_df = pd.DataFrame(results).T.reset_index().rename(columns={"index": "model"})
    cv_df.to_csv(os.path.join(MODELS, "cv_results.csv"), index=False)
    print(f"\nSaved CV results -> models/cv_results.csv")

    # Fit both models on full tournament data; save each
    print("\nFitting on full tournament dataset...")
    for name, pipe in models.items():
        pipe.fit(X, y)
        fname = name.lower().replace(" ", "_")
        joblib.dump(pipe, os.path.join(MODELS, f"{fname}_model.pkl"))
        print(f"  Saved models/{fname}_model.pkl")
        plot_importance(pipe, feat_cols, name)

    # Save feature names (needed for inference)
    joblib.dump(feat_cols, os.path.join(MODELS, "feature_names.pkl"))

    # Pick best model by CV RMSE
    best_name = min(results, key=lambda k: results[k]["rmse_mean"])
    best_pipe  = models[best_name]
    joblib.dump(best_pipe, os.path.join(MODELS, "best_model.pkl"))
    print(f"\nBest model: {best_name} (RMSE {results[best_name]['rmse_mean']:.3f})")
    print(f"  Saved models/best_model.pkl")

    # Top 20 predicted scorers across all 4549 players
    print("\n--- Top 20 predicted tournament scorers (all players) ---")
    X_all, _, _ = prepare(df_all)
    df_all["pred_tourn_pts"] = np.clip(best_pipe.predict(X_all), 0, None).round(2)
    top20 = (df_all.sort_values("pred_tourn_pts", ascending=False)
             [["Player", "Team", "pts_per_game", "pred_tourn_pts", "tourn_pts"]]
             .head(20))
    top20["tourn_pts"] = top20["tourn_pts"].round(2)
    print(top20.to_string(index=False))

    # Actual vs predicted for tournament players
    df["pred_tourn_pts"] = np.clip(best_pipe.predict(X), 0, None).round(2)
    corr = spearmanr(df["tourn_pts"], df["pred_tourn_pts"]).statistic
    print(f"\nFull-fit Spearman (tournament players): {corr:.3f}")

    # Save predictions
    out_pred = os.path.join(PROC, "predictions_2026.csv")
    df_all[["Player", "Team", "pts_per_game", "tourn_games", "tourn_pts", "pred_tourn_pts"]].to_csv(
        out_pred, index=False
    )
    print(f"Saved predictions -> {out_pred}")


if __name__ == "__main__":
    train()
