"""
Feature engineering — NCAA March Madness 2026
Builds data/processed/model_dataset_2026.csv

Each row is a player. Columns are:
  - Player individual stats (from Barttorvik player_advanced)
  - Team efficiency stats (from Barttorvik team_ratings)
  - Team season stats (from Sports-Reference team_stats + team_advanced)
  - Target: tourn_pts — actual points scored across all tournament games
              (from data/raw/player_tournament_pts_2026.csv if available,
               else proxy: pts_per_game * tourn_games)
              = 0 for players whose team did not qualify
"""

import os
import numpy as np
import pandas as pd

RAW  = os.path.join(os.path.dirname(__file__), "..", "data", "raw")
PROC = os.path.join(os.path.dirname(__file__), "..", "data", "processed")
os.makedirs(PROC, exist_ok=True)

# ---------------------------------------------------------------------------
# Tournament team name map: tournament spelling -> Barttorvik spelling
# ---------------------------------------------------------------------------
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

# Sports-Reference raw name -> Barttorvik name.
# SR appends \xa0NCAA to tourney-relevant programs; many use full state names.
# Teams with no obvious cross-source match are omitted — players from those
# teams will have NaN SR features and will be dropped during the merge step.
SREF_NAME_MAP = {
    "Akron\xa0NCAA":                    "Akron",
    "Alabama\xa0NCAA":                  "Alabama",
    "Alabama State":                    "Alabama St.",
    "Albany (NY)":                      "Albany",
    "Alcorn State":                     "Alcorn St.",
    "Appalachian State":                "Appalachian St.",
    "Arizona\xa0NCAA":                  "Arizona",
    "Arizona State":                    "Arizona St.",
    "Arkansas\xa0NCAA":                 "Arkansas",
    "Arkansas-Pine Bluff":              "Arkansas Pine Bluff",
    "Arkansas State":                   "Arkansas St.",
    "Ball State":                       "Ball St.",
    "Bethune-Cookman":                  "Bethune Cookman",
    "Boise State":                      "Boise St.",
    "Brigham Young\xa0NCAA":            "BYU",
    "Cal State Bakersfield":            "Cal St. Bakersfield",
    "Cal State Fullerton":              "Cal St. Fullerton",
    "Cal State Northridge":             "Cal St. Northridge",
    "California Baptist\xa0NCAA":       "Cal Baptist",
    "Central Connecticut State":        "Central Connecticut",
    "Chicago State":                    "Chicago St.",
    "Cleveland State":                  "Cleveland St.",
    "Clemson\xa0NCAA":                  "Clemson",
    "College of Charleston":            "Charleston",
    "Colorado State":                   "Colorado St.",
    "Connecticut\xa0NCAA":              "Connecticut",
    "Coppin State":                     "Coppin St.",
    "Delaware State":                   "Delaware St.",
    "Duke\xa0NCAA":                     "Duke",
    "East Tennessee State":             "East Tennessee St.",
    "FDU":                              "Fairleigh Dickinson",
    "Florida\xa0NCAA":                  "Florida",
    "Florida International":            "FIU",
    "Florida State":                    "Florida St.",
    "Fresno State":                     "Fresno St.",
    "Furman\xa0NCAA":                   "Furman",
    "Gardner-Webb":                     "Gardner Webb",
    "Georgia\xa0NCAA":                  "Georgia",
    "Georgia State":                    "Georgia St.",
    "Gonzaga\xa0NCAA":                  "Gonzaga",
    "Grambling":                        "Grambling St.",
    "Hawaii\xa0NCAA":                   "Hawaii",
    "High Point\xa0NCAA":               "High Point",
    "Hofstra\xa0NCAA":                  "Hofstra",
    "Houston\xa0NCAA":                  "Houston",
    "Howard\xa0NCAA":                   "Howard",
    "Idaho\xa0NCAA":                    "Idaho",
    "Idaho State":                      "Idaho St.",
    "Illinois\xa0NCAA":                 "Illinois",
    "Illinois State":                   "Illinois St.",
    "Illinois-Chicago":                 "Illinois Chicago",
    "Indiana State":                    "Indiana St.",
    "Iowa\xa0NCAA":                     "Iowa",
    "Iowa State\xa0NCAA":               "Iowa St.",
    "Jackson State":                    "Jackson St.",
    "Jacksonville State":               "Jacksonville St.",
    "Kansas\xa0NCAA":                   "Kansas",
    "Kansas State":                     "Kansas St.",
    "Kennesaw State\xa0NCAA":           "Kennesaw St.",
    "Kent State":                       "Kent St.",
    "Kentucky\xa0NCAA":                 "Kentucky",
    "Long Beach State":                 "Long Beach St.",
    "Long Island University\xa0NCAA":   "LIU",
    "Louisiana State":                  "LSU",
    "Louisiana-Monroe":                 "Louisiana Monroe",
    "Louisville\xa0NCAA":               "Louisville",
    "Loyola (IL)":                      "Loyola Chicago",
    "Loyola (MD)":                      "Loyola MD",
    "Lehigh\xa0NCAA":                   "Lehigh",
    "Maryland-Baltimore County\xa0NCAA":"UMBC",
    "Maryland-Eastern Shore":           "Maryland Eastern Shore",
    "Massachusetts-Lowell":             "UMass Lowell",
    "McNeese\xa0NCAA":                  "McNeese St.",
    "Miami (FL)\xa0NCAA":               "Miami FL",
    "Miami (OH)\xa0NCAA":               "Miami OH",
    "Michigan\xa0NCAA":                 "Michigan",
    "Michigan State\xa0NCAA":           "Michigan St.",
    "Mississippi State":                "Mississippi St.",
    "Mississippi Valley State":         "Mississippi Valley St.",
    "Missouri\xa0NCAA":                 "Missouri",
    "Missouri State":                   "Missouri St.",
    "Montana State":                    "Montana St.",
    "Morehead State":                   "Morehead St.",
    "Morgan State":                     "Morgan St.",
    "Murray State":                     "Murray St.",
    "NC State\xa0NCAA":                 "N.C. State",
    "Nebraska\xa0NCAA":                 "Nebraska",
    "Nevada-Las Vegas":                 "UNLV",
    "New Mexico State":                 "New Mexico St.",
    "Nicholls State":                   "Nicholls St.",
    "Norfolk State":                    "Norfolk St.",
    "North Carolina\xa0NCAA":           "North Carolina",
    "North Dakota State\xa0NCAA":       "North Dakota St.",
    "Northern Iowa\xa0NCAA":            "Northern Iowa",
    "Northwestern State":               "Northwestern St.",
    "Ohio State\xa0NCAA":               "Ohio St.",
    "Oklahoma State":                   "Oklahoma St.",
    "Omaha":                            "Nebraska Omaha",
    "Oregon State":                     "Oregon St.",
    "Pennsylvania\xa0NCAA":             "Penn",
    "Penn State":                       "Penn St.",
    "Portland State":                   "Portland St.",
    "Prairie View A&M\xa0NCAA":         "Prairie View A&M",
    "Purdue\xa0NCAA":                   "Purdue",
    "Queens (NC)\xa0NCAA":              "Queens",
    "Sacramento State":                 "Sacramento St.",
    "Saint Francis (PA)":               "Saint Francis",
    "Saint Louis\xa0NCAA":              "Saint Louis",
    "Saint Mary's\xa0NCAA":             "Saint Mary's",
    "Sam Houston":                      "Sam Houston St.",
    "San Diego State":                  "San Diego St.",
    "San Jose State":                   "San Jose St.",
    "Santa Clara\xa0NCAA":              "Santa Clara",
    "Siena\xa0NCAA":                    "Siena",
    "South Carolina State":             "South Carolina St.",
    "South Carolina Upstate":           "USC Upstate",
    "South Dakota State":               "South Dakota St.",
    "South Florida\xa0NCAA":            "South Florida",
    "Southeast Missouri State":         "Southeast Missouri St.",
    "Southern California":              "USC",
    "Southern Methodist\xa0NCAA":       "SMU",
    "Southern Mississippi":             "Southern Miss",
    "St. John's (NY)\xa0NCAA":          "St. John's",
    "Kansas City":                      "UMKC",
    "Tarleton State":                   "Tarleton St.",
    "Tennessee\xa0NCAA":                "Tennessee",
    "Tennessee State\xa0NCAA":          "Tennessee St.",
    "Tennessee-Martin":                 "Tennessee Martin",
    "Texas\xa0NCAA":                    "Texas",
    "Texas A&M\xa0NCAA":                "Texas A&M",
    "Texas A&M-Corpus Christi":         "Texas A&M Corpus Chris",
    "Texas Christian\xa0NCAA":          "TCU",
    "Texas State":                      "Texas St.",
    "Texas Tech\xa0NCAA":               "Texas Tech",
    "Texas-Rio Grande Valley":          "UT Rio Grande Valley",
    "Troy\xa0NCAA":                     "Troy",
    "UCF\xa0NCAA":                      "UCF",
    "UCLA\xa0NCAA":                     "UCLA",
    "Utah State\xa0NCAA":               "Utah St.",
    "Vanderbilt\xa0NCAA":               "Vanderbilt",
    "Villanova\xa0NCAA":                "Villanova",
    "Virginia\xa0NCAA":                 "Virginia",
    "Virginia Commonwealth\xa0NCAA":    "VCU",
    "Washington State":                 "Washington St.",
    "Weber State":                      "Weber St.",
    "Wichita State":                    "Wichita St.",
    "Wisconsin\xa0NCAA":                "Wisconsin",
    "Wright State\xa0NCAA":             "Wright St.",
    "Youngstown State":                 "Youngstown St.",
}


# ---------------------------------------------------------------------------
# Load raw data
# ---------------------------------------------------------------------------
def load_players():
    df = pd.read_csv(os.path.join(RAW, "player_advanced_2026.csv"))
    # Drop rows with no player name or team
    df = df.dropna(subset=["Player", "Team"]).reset_index(drop=True)
    # Require meaningful playing time: at least 5 games
    df["G"] = pd.to_numeric(df["G"], errors="coerce")
    df = df[df["G"] >= 5].reset_index(drop=True)
    return df


def load_team_ratings():
    df = pd.read_csv(os.path.join(RAW, "team_ratings_2026.csv"))
    keep = ["Team", "T_Rank", "AdjOE", "AdjDE", "Barthag", "AdjTempo", "SOS", "WAB"]
    df = df[[c for c in keep if c in df.columns]]
    for c in df.columns:
        if c != "Team":
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df.rename(columns=lambda c: f"tm_{c}" if c != "Team" else c, inplace=True)
    return df


def load_team_stats():
    df = pd.read_csv(os.path.join(RAW, "team_stats_2026.csv"))
    df.rename(columns={
        "Unnamed: 0": "Rk", "Unnamed: 1": "School",
        "Overall": "G", "Overall.1": "W", "Overall.2": "L", "Overall.3": "WL_pct",
        "Overall.4": "SRS", "Overall.5": "SOS_sr",
        "Unnamed: 8": "_drop1", "Conf.": "Conf_W", "Conf..1": "Conf_L",
        "Unnamed: 11": "_drop2", "Home": "Home_W", "Home.1": "Home_L",
        "Unnamed: 14": "_drop3", "Away": "Away_W", "Away.1": "Away_L",
        "Unnamed: 17": "_drop4", "Points": "Tm_Pts", "Points.1": "Opp_Pts",
        "Unnamed: 20": "_drop5",
        "Totals": "FG", "Totals.1": "FGA", "Totals.2": "FG_pct",
        "Totals.3": "X3P", "Totals.4": "X3PA", "Totals.5": "X3P_pct",
        "Totals.6": "FT", "Totals.7": "FTA", "Totals.8": "FT_pct",
        "Totals.9": "ORB", "Totals.10": "TRB", "Totals.11": "AST",
        "Totals.12": "STL", "Totals.13": "BLK", "Totals.14": "TOV",
        "Totals.15": "PF", "Totals.16": "PTS",
    }, inplace=True)
    df.drop(columns=[c for c in df.columns if c.startswith("_drop")], inplace=True)
    df["School"] = df["School"].map(lambda x: SREF_NAME_MAP.get(str(x).strip(), str(x).strip()))
    # Per-game normalise totals by games played
    df["G"] = pd.to_numeric(df["G"], errors="coerce")
    for col in ["Tm_Pts", "Opp_Pts", "FG", "FGA", "X3P", "X3PA",
                "FT", "FTA", "ORB", "TRB", "AST", "STL", "BLK", "TOV", "PF"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df[f"{col}_pg"] = df[col] / df["G"]
    for col in ["WL_pct", "SRS", "SOS_sr", "FG_pct", "X3P_pct", "FT_pct"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    keep = ["School", "G", "W", "L", "WL_pct", "SRS", "SOS_sr",
            "Tm_Pts_pg", "Opp_Pts_pg", "FG_pct", "X3P_pct", "FT_pct",
            "ORB_pg", "TRB_pg", "AST_pg", "STL_pg", "BLK_pg", "TOV_pg"]
    df = df[[c for c in keep if c in df.columns]].dropna(subset=["School"])
    df.rename(columns=lambda c: f"sr_{c}" if c != "School" else c, inplace=True)
    return df


def load_team_advanced():
    df = pd.read_csv(os.path.join(RAW, "team_advanced_2026.csv"))
    df.rename(columns={
        "Unnamed: 0": "Rk", "Unnamed: 1": "School",
        "Overall": "G",
        "School Advanced":    "Pace",   "School Advanced.1": "ORtg_sr",
        "School Advanced.2":  "FTr",    "School Advanced.3":  "X3PAr",
        "School Advanced.4":  "TS_pct", "School Advanced.5":  "TRB_pct",
        "School Advanced.6":  "AST_pct","School Advanced.7":  "STL_pct",
        "School Advanced.8":  "BLK_pct","School Advanced.9":  "eFG_pct",
        "School Advanced.10": "TOV_pct","School Advanced.11": "ORB_pct",
        "School Advanced.12": "FT_per_FGA",
    }, inplace=True)
    df["School"] = df["School"].map(lambda x: SREF_NAME_MAP.get(str(x).strip(), str(x).strip()))
    adv_cols = ["Pace", "ORtg_sr", "FTr", "X3PAr", "TS_pct", "TRB_pct",
                "AST_pct", "STL_pct", "BLK_pct", "eFG_pct", "TOV_pct",
                "ORB_pct", "FT_per_FGA"]
    for c in adv_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    keep = ["School"] + [c for c in adv_cols if c in df.columns]
    df = df[keep].dropna(subset=["School"])
    df.rename(columns=lambda c: f"sr_{c}" if c != "School" else c, inplace=True)
    return df


def load_tournament_games():
    df = pd.read_csv(os.path.join(RAW, "tournament_results_2026.csv"))
    df["Team"] = df["Team"].map(lambda x: TOURN_NAME_MAP.get(str(x).strip(), str(x).strip()))
    games = df.groupby("Team").size().rename("tourn_games").reset_index()
    return games


def load_actual_tourn_pts():
    """Load real box-score tournament points. Returns None if not yet scraped."""
    path = os.path.join(RAW, "player_tournament_pts_2026.csv")
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)   # columns: Player, Team, tourn_pts_actual
    return df


# ---------------------------------------------------------------------------
# Player feature selection
# ---------------------------------------------------------------------------
# Columns verified against known player values:
#   CORRECT: G, Min_pct, ORtg, Usage_pct, eFG_pct, FG2_pct, FG3_pct,
#            OR_pct, DR_pct, Ast_pct, Stl_pct, BPM, OBPM, DBPM, Net_BPM,
#            Off_Impact, Def_Impact, Plus_minus, Recruiting_Rtg, Team_ORtg,
#            Opp_ORtg, Opp_DRtg, pts_per_game (renamed from Pos_category)
#   DROPPED: Pts_pergame (season total misnamed as per-game), Pts40/Reb40/Ast40
#            (not per-40 values), TS_pct/TO_pct/Blk_pct/PF_pct (wrong scale),
#            FGA_pg/FG2A_pg/FG3A_pg/FTA_pg (column misalignment), Hgt_in (>58% null)
PLAYER_FEATURES = [
    # volume / role
    "G", "Min_pct", "Usage_pct",
    # scoring (per game — from corrected Pos_category column)
    "pts_per_game",
    # efficiency
    "ORtg", "eFG_pct", "FG2_pct", "FG3_pct",
    # rebounding / playmaking / defense rates
    "OR_pct", "DR_pct", "Ast_pct", "Stl_pct",
    # impact metrics
    "BPM", "OBPM", "DBPM", "Net_BPM",
    "Off_Impact", "Def_Impact", "Plus_minus",
    # recruiting quality
    "Recruiting_Rtg",
    # on-court context (opponent quality faced)
    "Opp_ORtg", "Opp_DRtg",
]


# ---------------------------------------------------------------------------
# Main build
# ---------------------------------------------------------------------------
def build():
    print("Loading raw data...")
    players      = load_players()
    ratings      = load_team_ratings()
    team_stats   = load_team_stats()
    team_adv     = load_team_advanced()
    tourn_games  = load_tournament_games()
    actual_pts   = load_actual_tourn_pts()

    # Fix Barttorvik column misalignment at the end of the CSV:
    # "Pos_category" contains actual pts/game; "Star_rating" contains position label.
    players = players.rename(columns={
        "Pos_category": "pts_per_game",
        "Star_rating":  "Pos_category",
        "DOB":          "Star_rating",
        "col_66":       "DOB",
    })

    # --- player feature columns ---
    available_player_feats = [c for c in PLAYER_FEATURES if c in players.columns]
    missing = set(PLAYER_FEATURES) - set(available_player_feats)
    if missing:
        print(f"  Note: player feature(s) not found, skipping: {sorted(missing)}")

    id_cols = ["Player", "Team", "Conf", "Yr", "Pos_category", "Player_ID"]
    id_cols = [c for c in id_cols if c in players.columns]

    df = players[id_cols + available_player_feats].copy()
    for c in available_player_feats:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    # --- merge team ratings ---
    df = df.merge(ratings, on="Team", how="left")

    # --- merge SR team stats and advanced ---
    team_stats.rename(columns={"School": "Team"}, inplace=True)
    team_adv.rename(columns={"School": "Team"}, inplace=True)
    df = df.merge(team_stats, on="Team", how="left")
    df = df.merge(team_adv,   on="Team", how="left")

    # Drop players whose team has no SR stats (no obvious cross-source match)
    before = len(df)
    df = df.dropna(subset=["sr_WL_pct"]).reset_index(drop=True)
    dropped = before - len(df)
    if dropped:
        print(f"  Dropped {dropped} players with no SR team match")

    # --- target variable ---
    df = df.merge(tourn_games, on="Team", how="left")
    df["tourn_games"] = df["tourn_games"].fillna(0).astype(int)

    if actual_pts is not None:
        # Use real box-score points; join on Player + Team (Team already in BT format)
        df = df.merge(actual_pts[["Player", "Team", "tourn_pts_actual"]],
                      on=["Player", "Team"], how="left")
        # Players on tournament teams with no box score entry scored 0 (DNP/no minutes)
        df["tourn_pts"] = df.apply(
            lambda r: (r["tourn_pts_actual"] if pd.notna(r["tourn_pts_actual"]) else 0.0)
                      if r["tourn_games"] > 0 else 0.0,
            axis=1,
        ).round(2)
        matched   = df[(df["tourn_games"] > 0) & df["tourn_pts_actual"].notna()].shape[0]
        unmatched = df[(df["tourn_games"] > 0) & df["tourn_pts_actual"].isna()].shape[0]
        print(f"  Actual tourn_pts: {matched} players matched, {unmatched} unmatched (set to 0)")
        df.drop(columns=["tourn_pts_actual"], inplace=True)
    else:
        print("  player_tournament_pts_2026.csv not found — using proxy target (pts_per_game × tourn_games)")
        df["tourn_pts"] = (df["pts_per_game"].fillna(0) * df["tourn_games"]).round(2)

    # --- diagnostics ---
    n_total    = len(df)
    n_in_tourn = (df["tourn_games"] > 0).sum()
    n_scorers  = (df["tourn_pts"] > 0).sum()
    n_teams    = df["Team"].nunique()
    print(f"\nDataset built:")
    print(f"  {n_total:,} players from {n_teams} teams")
    print(f"  {n_in_tourn:,} players on tournament teams")
    print(f"  {n_scorers:,} players with tourn_pts > 0")
    print(f"  {len(df.columns)} total columns")

    # Report merge coverage
    no_ratings = df["tm_Barthag"].isna().sum()
    no_sr      = df["sr_WL_pct"].isna().sum()
    if no_ratings > 0:
        print(f"  Warning: {no_ratings} players missing Barttorvik team ratings")
    if no_sr > 0:
        print(f"  Warning: {no_sr} players missing SR team stats")

    out = os.path.join(PROC, "model_dataset_2026.csv")
    df.to_csv(out, index=False)
    print(f"\nSaved -> {out}")

    # Show top scorers in the dataset
    print("\nTop 10 by tourn_pts:")
    top = (df[df["tourn_pts"] > 0]
           .sort_values("tourn_pts", ascending=False)
           [["Player", "Team", "Pos_category", "pts_per_game", "tourn_games", "tourn_pts"]]
           .head(10))
    print(top.to_string(index=False))

    return df


if __name__ == "__main__":
    build()
