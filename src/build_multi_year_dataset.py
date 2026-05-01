"""
Multi-year feature engineering — NCAA March Madness 2022-2026
Stacks per-year datasets (same pipeline as build_model_dataset.py) and
saves data/processed/model_dataset_multi_year.csv.

Each row is a player-season. Columns are the same as the single-year
dataset plus a 'year' column.  Target: tourn_pts (actual box score points
if player_tournament_pts_{year}.csv exists, else proxy pts_per_game × games).
"""

import os
import numpy as np
import pandas as pd

RAW  = os.path.join(os.path.dirname(__file__), "..", "data", "raw")
PROC = os.path.join(os.path.dirname(__file__), "..", "data", "processed")
os.makedirs(PROC, exist_ok=True)

YEARS = [2022, 2023, 2024, 2025, 2026]

# ---------------------------------------------------------------------------
# Team name maps (shared across all years)
# ---------------------------------------------------------------------------
TOURN_NAME_MAP = {
    "Alabama State":            "Alabama St.",
    "Arizona State":            "Arizona St.",
    "Boise State":              "Boise St.",
    "California Baptist":       "Cal Baptist",
    "Cal State Fullerton":      "Cal St. Fullerton",
    "College of Charleston":    "Charleston",
    "Colorado State":           "Colorado St.",
    "FDU":                      "Fairleigh Dickinson",
    "Florida Atlantic":         "Florida Atlantic",
    "Georgia State":            "Georgia St.",
    "Grambling":                "Grambling St.",
    "Iowa State":               "Iowa St.",
    "Jacksonville State":       "Jacksonville St.",
    "Kansas State":             "Kansas St.",
    "Kennesaw State":           "Kennesaw St.",
    "Kent State":               "Kent St.",
    "Long Beach State":         "Long Beach St.",
    "Loyola (IL)":              "Loyola Chicago",
    "McNeese":                  "McNeese St.",
    "Miami (FL)":               "Miami FL",
    "Miami (OH)":               "Miami OH",
    "Michigan State":           "Michigan St.",
    "Mississippi State":        "Mississippi St.",
    "Montana State":            "Montana St.",
    "Morehead State":           "Morehead St.",
    "Murray State":             "Murray St.",
    "NC State":                 "N.C. State",
    "New Mexico State":         "New Mexico St.",
    "Norfolk State":            "Norfolk St.",
    "North Dakota State":       "North Dakota St.",
    "Ohio State":               "Ohio St.",
    "Ole Miss":                 "Mississippi",
    "Omaha":                    "Nebraska Omaha",
    "Penn State":               "Penn St.",
    "Pitt":                     "Pittsburgh",
    "Queens (NC)":              "Queens",
    "Saint Peter's":            "Saint Peter's",
    "San Diego State":          "San Diego St.",
    "SIU-Edwardsville":         "SIU Edwardsville",
    "South Dakota State":       "South Dakota St.",
    "St. John's (NY)":          "St. John's",
    "Tennessee State":          "Tennessee St.",
    "Texas A&M-Corpus Christi": "Texas A&M Corpus Chris",
    "UConn":                    "Connecticut",
    "UNC":                      "North Carolina",
    "Utah State":               "Utah St.",
    "Washington State":         "Washington St.",
    "Wright State":             "Wright St.",
}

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
    "Baylor\xa0NCAA":                   "Baylor",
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
    "Florida Atlantic\xa0NCAA":         "Florida Atlantic",
    "Florida International":            "FIU",
    "Florida State":                    "Florida St.",
    "Fresno State":                     "Fresno St.",
    "Furman\xa0NCAA":                   "Furman",
    "Gardner-Webb":                     "Gardner Webb",
    "Georgia\xa0NCAA":                  "Georgia",
    "Georgia State":                    "Georgia St.",
    "Gonzaga\xa0NCAA":                  "Gonzaga",
    "Grambling":                        "Grambling St.",
    "Grand Canyon\xa0NCAA":             "Grand Canyon",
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
    "Indiana\xa0NCAA":                  "Indiana",
    "Iona\xa0NCAA":                     "Iona",
    "Iowa\xa0NCAA":                     "Iowa",
    "Iowa State\xa0NCAA":               "Iowa St.",
    "Jackson State":                    "Jackson St.",
    "Jacksonville State":               "Jacksonville St.",
    "James Madison\xa0NCAA":            "James Madison",
    "Kansas\xa0NCAA":                   "Kansas",
    "Kansas State":                     "Kansas St.",
    "Kennesaw State\xa0NCAA":           "Kennesaw St.",
    "Kent State":                       "Kent St.",
    "Kentucky\xa0NCAA":                 "Kentucky",
    "Long Beach State":                 "Long Beach St.",
    "Long Island University\xa0NCAA":   "LIU",
    "Longwood\xa0NCAA":                 "Longwood",
    "Louisiana State":                  "LSU",
    "Louisiana-Monroe":                 "Louisiana Monroe",
    "Louisiana\xa0NCAA":                "Louisiana",
    "Louisville\xa0NCAA":               "Louisville",
    "Loyola (IL)":                      "Loyola Chicago",
    "Loyola (MD)":                      "Loyola MD",
    "Loyola Chicago\xa0NCAA":           "Loyola Chicago",
    "Lehigh\xa0NCAA":                   "Lehigh",
    "Maryland\xa0NCAA":                 "Maryland",
    "Maryland-Baltimore County\xa0NCAA":"UMBC",
    "Maryland-Eastern Shore":           "Maryland Eastern Shore",
    "Massachusetts-Lowell":             "UMass Lowell",
    "McNeese\xa0NCAA":                  "McNeese St.",
    "Memphis\xa0NCAA":                  "Memphis",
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
    "Murray State\xa0NCAA":             "Murray St.",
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
    "Notre Dame\xa0NCAA":               "Notre Dame",
    "Ohio State\xa0NCAA":               "Ohio St.",
    "Oklahoma\xa0NCAA":                 "Oklahoma",
    "Oklahoma State":                   "Oklahoma St.",
    "Omaha":                            "Nebraska Omaha",
    "Oral Roberts\xa0NCAA":             "Oral Roberts",
    "Oregon State":                     "Oregon St.",
    "Pennsylvania\xa0NCAA":             "Penn",
    "Penn State":                       "Penn St.",
    "Pittsburgh\xa0NCAA":               "Pittsburgh",
    "Portland State":                   "Portland St.",
    "Prairie View A&M\xa0NCAA":         "Prairie View A&M",
    "Purdue\xa0NCAA":                   "Purdue",
    "Queens (NC)\xa0NCAA":              "Queens",
    "Richmond\xa0NCAA":                 "Richmond",
    "Rutgers\xa0NCAA":                  "Rutgers",
    "Sacramento State":                 "Sacramento St.",
    "Saint Francis (PA)":               "Saint Francis",
    "Saint Louis\xa0NCAA":              "Saint Louis",
    "Saint Mary's\xa0NCAA":             "Saint Mary's",
    "Saint Peter's\xa0NCAA":            "Saint Peter's",
    "Sam Houston":                      "Sam Houston St.",
    "Samford\xa0NCAA":                  "Samford",
    "San Diego State\xa0NCAA":          "San Diego St.",
    "San Jose State":                   "San Jose St.",
    "Santa Clara\xa0NCAA":              "Santa Clara",
    "Seton Hall\xa0NCAA":               "Seton Hall",
    "Siena\xa0NCAA":                    "Siena",
    "South Carolina State":             "South Carolina St.",
    "South Carolina Upstate":           "USC Upstate",
    "South Dakota State\xa0NCAA":       "South Dakota St.",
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
    "Vermont\xa0NCAA":                  "Vermont",
    "Villanova\xa0NCAA":                "Villanova",
    "Virginia\xa0NCAA":                 "Virginia",
    "Virginia Commonwealth\xa0NCAA":    "VCU",
    "Virginia Tech\xa0NCAA":            "Virginia Tech",
    "Washington State":                 "Washington St.",
    "Weber State":                      "Weber St.",
    "West Virginia\xa0NCAA":            "West Virginia",
    "Wichita State":                    "Wichita St.",
    "Wisconsin\xa0NCAA":                "Wisconsin",
    "Wright State\xa0NCAA":             "Wright St.",
    "Wyoming\xa0NCAA":                  "Wyoming",
    "Xavier\xa0NCAA":                   "Xavier",
    "Yale\xa0NCAA":                     "Yale",
    "Youngstown State":                 "Youngstown St.",
}

PLAYER_FEATURES = [
    "G", "Min_pct", "Usage_pct",
    "pts_per_game",
    "ORtg", "eFG_pct", "FG2_pct", "FG3_pct",
    "OR_pct", "DR_pct", "Ast_pct", "Stl_pct",
    "BPM", "OBPM", "DBPM", "Net_BPM",
    "Off_Impact", "Def_Impact", "Plus_minus",
    "Recruiting_Rtg",
    "Opp_ORtg", "Opp_DRtg",
]


# ---------------------------------------------------------------------------
# Per-year loaders (same logic as build_model_dataset.py)
# ---------------------------------------------------------------------------

def load_players(year):
    path = os.path.join(RAW, f"player_advanced_{year}.csv")
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    df = df.dropna(subset=["Player", "Team"]).reset_index(drop=True)
    df["G"] = pd.to_numeric(df["G"], errors="coerce")
    df = df[df["G"] >= 5].reset_index(drop=True)
    # Fix Barttorvik column misalignment at end of CSV
    df = df.rename(columns={
        "Pos_category": "pts_per_game",
        "Star_rating":  "Pos_category",
        "DOB":          "Star_rating",
        "col_66":       "DOB",
    })
    return df


def load_team_ratings(year):
    path = os.path.join(RAW, f"team_ratings_{year}.csv")
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    keep = ["Team", "T_Rank", "AdjOE", "AdjDE", "Barthag", "AdjTempo", "SOS", "WAB"]
    df = df[[c for c in keep if c in df.columns]]
    for c in df.columns:
        if c != "Team":
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df.rename(columns=lambda c: f"tm_{c}" if c != "Team" else c, inplace=True)
    return df


def load_team_stats(year):
    path = os.path.join(RAW, f"team_stats_{year}.csv")
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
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


def load_team_advanced(year):
    path = os.path.join(RAW, f"team_advanced_{year}.csv")
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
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


def load_tournament_games(year):
    path = os.path.join(RAW, f"tournament_results_{year}.csv")
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    df["Team"] = df["Team"].map(lambda x: TOURN_NAME_MAP.get(str(x).strip(), str(x).strip()))
    games = df.groupby("Team").size().rename("tourn_games").reset_index()
    return games


def load_actual_tourn_pts(year):
    path = os.path.join(RAW, f"player_tournament_pts_{year}.csv")
    if not os.path.exists(path):
        return None
    return pd.read_csv(path)   # columns: Player, Team, tourn_pts_actual


def load_seeds(year):
    path = os.path.join(RAW, f"tournament_results_{year}.csv")
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    df["Team"] = df["Team"].map(lambda x: TOURN_NAME_MAP.get(str(x).strip(), str(x).strip()))
    df["Seed"] = pd.to_numeric(df["Seed"], errors="coerce")
    return df.groupby("Team")["Seed"].first().reset_index()


# ---------------------------------------------------------------------------
# Build one year
# ---------------------------------------------------------------------------
def build_year(year):
    players = load_players(year)
    if players is None:
        print(f"  [{year}] SKIP — player_advanced_{year}.csv not found")
        return None

    ratings     = load_team_ratings(year)
    team_stats  = load_team_stats(year)
    team_adv    = load_team_advanced(year)
    tourn_games = load_tournament_games(year)
    actual_pts  = load_actual_tourn_pts(year)
    seeds       = load_seeds(year)

    available_player_feats = [c for c in PLAYER_FEATURES if c in players.columns]
    id_cols = [c for c in ["Player", "Team", "Conf", "Yr", "Pos_category", "Player_ID"]
               if c in players.columns]

    df = players[id_cols + available_player_feats].copy()
    for c in available_player_feats:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    if ratings is not None:
        df = df.merge(ratings, on="Team", how="left")
    if team_stats is not None:
        team_stats.rename(columns={"School": "Team"}, inplace=True)
        df = df.merge(team_stats, on="Team", how="left")
    if team_adv is not None:
        team_adv.rename(columns={"School": "Team"}, inplace=True)
        df = df.merge(team_adv, on="Team", how="left")

    # Drop players with no SR team match
    before = len(df)
    df = df.dropna(subset=["sr_WL_pct"]).reset_index(drop=True)
    dropped = before - len(df)
    if dropped:
        print(f"  [{year}] Dropped {dropped} players with no SR team match")

    # Tournament games and seeds
    if tourn_games is not None:
        df = df.merge(tourn_games, on="Team", how="left")
    else:
        df["tourn_games"] = 0
    df["tourn_games"] = df["tourn_games"].fillna(0).astype(int)

    if seeds is not None:
        df = df.merge(seeds, on="Team", how="left")

    # Target: actual box score points if available, else proxy
    if actual_pts is not None:
        df = df.merge(actual_pts[["Player", "Team", "tourn_pts_actual"]],
                      on=["Player", "Team"], how="left")
        df["tourn_pts"] = df.apply(
            lambda r: (r["tourn_pts_actual"] if pd.notna(r["tourn_pts_actual"]) else 0.0)
                      if r["tourn_games"] > 0 else 0.0,
            axis=1,
        ).round(2)
        df.drop(columns=["tourn_pts_actual"], inplace=True)
    else:
        df["tourn_pts"] = (df["pts_per_game"].fillna(0) * df["tourn_games"]).round(2)
        print(f"  [{year}] WARNING: using proxy tourn_pts (no box score data)")

    df["year"] = year
    n_tourn = (df["tourn_games"] > 0).sum()
    n_score = (df["tourn_pts"]   > 0).sum()
    print(f"  [{year}] {len(df):,} players, {n_tourn} on tourn teams, {n_score} with pts > 0")
    return df


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def build():
    print("=== Multi-Year Dataset Builder ===\n")
    frames = []
    for year in YEARS:
        df = build_year(year)
        if df is not None:
            frames.append(df)

    if not frames:
        print("ERROR: No data loaded for any year.")
        return

    combined = pd.concat(frames, ignore_index=True)
    print(f"\nCombined: {len(combined):,} player-seasons across {combined['year'].nunique()} years")
    print(f"Columns: {len(combined.columns)}")

    out = os.path.join(PROC, "model_dataset_multi_year.csv")
    combined.to_csv(out, index=False)
    print(f"Saved -> {out}")

    # Summary by year
    print("\nTournament players per year:")
    summary = (combined[combined["tourn_games"] > 0]
               .groupby("year")
               .agg(teams=("Team", "nunique"),
                    players=("Player", "count"),
                    scorers=("tourn_pts", lambda x: (x > 0).sum()))
               .reset_index())
    print(summary.to_string(index=False))


if __name__ == "__main__":
    build()
