"""
Barttorvik (T-Rank) scraper — Phase 2, NCAA March Madness 2026
Used in place of KenPom (which requires login as of 2026).

Collects:
  1. Team efficiency ratings (adjOE, adjDE, Barthag, tempo, SOS, W-L)
       -> data/raw/team_ratings_2026.csv
  2. Player advanced stats (ORtg, usage, shooting splits, 63 metrics)
       -> data/raw/player_advanced_2026.csv

All data is from the free public barttorvik.com API (no login required).
Rate limit: 3-second pause between requests.
"""

import time
import os
import json
import io
import requests
import pandas as pd

DELAY   = 3
YEAR    = 2026
BASE    = "https://barttorvik.com"
HEADERS = {"User-Agent": "poc_model/1.0 research project (non-commercial)"}

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "raw")
os.makedirs(OUT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Column definitions for the headerless getadvstats CSV
# Derived from barttorvik.com table headers (63 columns as of 2026 season).
# ---------------------------------------------------------------------------
PLAYER_COLS = [
    "Player", "Team", "Conf", "G", "Min_pct", "ORtg", "Usage_pct",
    "Shots_pct", "eFG_pct", "TS_pct", "OR_pct", "DR_pct", "Ast_pct",
    "TO_pct", "Blk_pct", "Stl_pct", "PF_pct", "Pts40", "Reb40", "Ast40",
    "Pts_pergame", "FT_rate", "X2P_pg", "X3P_pg", "FT_pg", "Yr",
    "Height", "Num", "Recruiting_Rtg", "Team_ORtg", "Team_Min",
    "Season", "Player_ID", "Hometown", "Hgt_in", "BPM",
    "FG2A_pg", "FGA_pg", "FTA_pg", "FG3A_pg",
    "FG2_pct", "FG3_pct", "X2Pm_pg", "X3Pm_pg",
    "col_44", "col_45",
    "Opp_ORtg", "Opp_DRtg", "On_ORtg", "On_DRtg",
    "OBPM", "DBPM", "Net_BPM",
    "Off_Impact", "Def_Impact",
    "Pts_per40_adj", "Reb_per40_adj", "Ast_per40_adj",
    "Blk_per40_adj", "Stl_per40_adj", "PF_per40_adj",
    "TO_per40_adj", "Plus_minus",
    "Pos_category", "Star_rating", "DOB",
]


def fetch(url: str) -> requests.Response:
    print(f"  Fetching: {url}")
    resp = requests.get(url, headers=HEADERS, timeout=60)
    resp.raise_for_status()
    time.sleep(DELAY)
    return resp


# ---------------------------------------------------------------------------
# 1. Team efficiency ratings
# ---------------------------------------------------------------------------
def scrape_team_ratings():
    resp = fetch(f"{BASE}/{YEAR}_team_results.csv")
    df = pd.read_csv(io.StringIO(resp.text), on_bad_lines="skip")
    df = df.dropna(how="all").reset_index(drop=True)

    # Rename key columns to standard names for Phase 3 model
    rename = {
        "rank":    "T_Rank",
        "team":    "Team",
        "conf":    "Conf",
        "record":  "Record",
        "adjoe":   "AdjOE",
        "adjde":   "AdjDE",
        "barthag": "Barthag",
        "adjt":    "AdjTempo",
        "sos":     "SOS",
        "WAB":     "WAB",
    }
    df.rename(columns={k: v for k, v in rename.items() if k in df.columns}, inplace=True)

    out = os.path.join(OUT_DIR, f"team_ratings_{YEAR}.csv")
    df.to_csv(out, index=False)
    print(f"  Saved {len(df)} rows -> {out}")
    print(f"  Columns: {list(df.columns)[:12]} ...")


# ---------------------------------------------------------------------------
# 2. Player advanced stats
# ---------------------------------------------------------------------------
def scrape_player_advanced():
    resp = fetch(f"{BASE}/getadvstats.php?year={YEAR}&csv=1")

    # CSV has no header row — read raw then assign column names
    raw = pd.read_csv(io.StringIO(resp.text), header=None, on_bad_lines="skip")

    n_cols = raw.shape[1]
    if n_cols <= len(PLAYER_COLS):
        cols = PLAYER_COLS[:n_cols]
    else:
        cols = PLAYER_COLS + [f"col_{i}" for i in range(len(PLAYER_COLS), n_cols)]
    raw.columns = cols

    # Drop rows that appear to be repeated headers or fully empty
    raw = raw[raw["Player"].astype(str).str.len() > 1]
    raw = raw.dropna(subset=["Player", "Team"]).reset_index(drop=True)

    out = os.path.join(OUT_DIR, f"player_advanced_{YEAR}.csv")
    raw.to_csv(out, index=False)
    print(f"  Saved {len(raw)} rows -> {out}")
    print(f"  Key columns: Player, Team, G, Min_pct, ORtg, Usage_pct, eFG_pct, BPM, Pos_category")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print(f"=== Barttorvik Scraper — {YEAR} ===\n")

    print("[1/2] Team efficiency ratings")
    try:
        scrape_team_ratings()
    except Exception as e:
        print(f"  ERROR: {e}")

    print("\n[2/2] Player advanced stats")
    try:
        scrape_player_advanced()
    except Exception as e:
        print(f"  ERROR: {e}")

    print("\n=== Done ===")
