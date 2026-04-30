"""
Sports-Reference CBB scraper — Phase 2, NCAA March Madness 2026
Collects:
  1. Team basic season stats        -> data/raw/team_stats_2026.csv
  2. Team advanced season stats     -> data/raw/team_advanced_2026.csv
  3. Tournament results (2026)      -> data/raw/tournament_results_2026.csv
  4. Player per-game stats (2026)   -> data/raw/player_pergame_2026.csv

Rate limit: 3-second pause between requests (respects SR's guidelines).
Robots.txt: CBB season/tournament pages are permitted for *. Splits pages
are excluded by robots.txt and are NOT scraped here.
"""

import time
import sys
import os
import re
import requests
import pandas as pd
from bs4 import BeautifulSoup, Comment

DELAY   = 3          # seconds between requests
YEAR    = 2026
BASE    = "https://www.sports-reference.com/cbb"
HEADERS = {"User-Agent": "poc_model/1.0 research project (non-commercial)"}

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "raw")
os.makedirs(OUT_DIR, exist_ok=True)


def fetch(url: str) -> BeautifulSoup:
    """GET a page and return parsed BeautifulSoup; raises on HTTP error."""
    print(f"  Fetching: {url}")
    resp = requests.get(url, headers=HEADERS, timeout=30)
    resp.raise_for_status()
    time.sleep(DELAY)
    return BeautifulSoup(resp.text, "lxml")


def extract_table(soup: BeautifulSoup, table_id: str) -> pd.DataFrame:
    """
    Extract a table by id.  Sports-Reference sometimes wraps tables in
    HTML comments to prevent easy scraping; this handles that case.
    """
    table = soup.find("table", {"id": table_id})
    if table is None:
        # Try inside comments
        for comment in soup.find_all(string=lambda t: isinstance(t, Comment)):
            inner = BeautifulSoup(comment, "lxml")
            table = inner.find("table", {"id": table_id})
            if table:
                break
    if table is None:
        print(f"    WARNING: table '{table_id}' not found on page.")
        return pd.DataFrame()

    # Use pandas to parse the HTML table
    df = pd.read_html(str(table), header=0)[0]

    # Drop multi-level header rows and 'Rk' separator rows
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = ["_".join(c).strip("_") for c in df.columns]
    df = df[df.apply(lambda r: r.astype(str).str.strip().ne("Rk").all(), axis=1)]
    df = df.dropna(how="all")
    df = df.reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
# 1. Team basic season stats
# ---------------------------------------------------------------------------
def scrape_team_stats():
    url = f"{BASE}/seasons/men/{YEAR}-school-stats.html"
    soup = fetch(url)
    df = extract_table(soup, "basic_school_stats")
    if df.empty:
        print("    Could not parse team basic stats.")
        return
    out = os.path.join(OUT_DIR, f"team_stats_{YEAR}.csv")
    df.to_csv(out, index=False)
    print(f"    Saved {len(df)} rows -> {out}")


# ---------------------------------------------------------------------------
# 2. Team advanced season stats
# ---------------------------------------------------------------------------
def scrape_team_advanced():
    url = f"{BASE}/seasons/men/{YEAR}-advanced-school-stats.html"
    soup = fetch(url)
    df = extract_table(soup, "adv_school_stats")
    if df.empty:
        print("    Could not parse team advanced stats.")
        return
    out = os.path.join(OUT_DIR, f"team_advanced_{YEAR}.csv")
    df.to_csv(out, index=False)
    print(f"    Saved {len(df)} rows -> {out}")


# ---------------------------------------------------------------------------
# 3. Tournament results
# Parses SR's bracket divs (region > round divs > text) into structured rows.
# Output columns: Region, Round, Seed, Team, Score, Opp_Seed,
#                 Opponent, Opp_Score, Won, Venue
# ---------------------------------------------------------------------------
ROUND_LABELS = {1: "R64", 2: "R32", 3: "S16", 4: "E8", 5: "F4", 6: "NCG"}
REGIONS      = [("east", "East"), ("midwest", "Midwest"),
                ("south", "South"), ("west", "West")]

def _parse_round_content(text: str):
    tokens = [t.strip() for t in text.split("|") if t.strip()]
    games  = []
    venue  = ""
    i      = 0
    while i < len(tokens):
        if tokens[i].startswith("at "):
            venue = tokens[i]
            i += 1
            continue
        if i + 5 < len(tokens):
            try:
                s1, t1, sc1 = tokens[i], tokens[i+1], tokens[i+2]
                s2, t2, sc2 = tokens[i+3], tokens[i+4], tokens[i+5]
                int(s1); int(s2)
                sc1_int = int(sc1) if sc1.isdigit() else None
                sc2_int = int(sc2) if sc2.isdigit() else None
                won1 = (sc1_int > sc2_int) if sc1_int and sc2_int else None
                games.append({"Seed": s1, "Team": t1, "Score": sc1,
                               "Opp_Seed": s2, "Opponent": t2, "Opp_Score": sc2,
                               "Won": won1, "Venue": venue})
                games.append({"Seed": s2, "Team": t2, "Score": sc2,
                               "Opp_Seed": s1, "Opponent": t1, "Opp_Score": sc1,
                               "Won": (not won1) if won1 is not None else None,
                               "Venue": venue})
                i += 6
                continue
            except (ValueError, IndexError):
                pass
        i += 1
    return games

def scrape_tournament():
    url = f"{BASE}/postseason/{YEAR}-ncaa.html"
    soup = fetch(url)

    all_rows = []
    for region_id, region_name in REGIONS:
        region_div = soup.find("div", {"id": region_id})
        if not region_div:
            continue
        bracket_div = region_div.find("div", class_="bracket") or region_div
        rounds = bracket_div.find_all("div", class_="round")
        for rd in rounds:
            content = " | ".join(
                t.strip() for t in rd.get_text("\n").split("\n") if t.strip()
            )
            games = _parse_round_content(content)
            if not games:
                continue
            # Determine round label by game count per region:
            # R64=8, R32=4, S16=2, E8=1 games/region; First4=1-2 + Dayton venue
            n = len(games) // 2  # number of games (not rows)
            if "Dayton" in content and n <= 2:
                round_label = "First4"
            elif n == 1:
                round_label = "E8"
            elif n == 2:
                round_label = "S16"
            elif n == 4:
                round_label = "R32"
            else:
                round_label = "R64"
            for g in games:
                g["Region"] = region_name
                g["Round"]  = round_label
                all_rows.append(g)

    # National section: Final Four and Championship
    national_div = soup.find("div", {"id": "national"})
    if national_div:
        rounds = national_div.find_all("div", class_="round")
        national_labels = {1: "F4", 2: "NCG"}
        for rnum, rd in enumerate(rounds, 1):
            content = " | ".join(
                t.strip() for t in rd.get_text("\n").split("\n") if t.strip()
            )
            for g in _parse_round_content(content):
                g["Region"] = "National"
                g["Round"]  = national_labels.get(rnum, f"N{rnum}")
                all_rows.append(g)

    if not all_rows:
        print("    WARNING: Could not parse tournament bracket.")
        return

    df = pd.DataFrame(all_rows)[["Region", "Round", "Seed", "Team", "Score",
                                  "Opp_Seed", "Opponent", "Opp_Score", "Won", "Venue"]]
    out = os.path.join(OUT_DIR, f"tournament_results_{YEAR}.csv")
    df.to_csv(out, index=False)
    print(f"    Saved {len(df)} rows -> {out}")
    champ = df[(df["Round"] == "NCG") & (df["Won"] == True)]
    if not champ.empty:
        print(f"    Champion: {champ.iloc[0]['Team']} (seed {champ.iloc[0]['Seed']})")


# ---------------------------------------------------------------------------
# 4. Player per-game stats (full season, all players)
# Note: SR's per-game player page URL is not yet available for 2026.
# Player stats are collected via barttorvik (see scrape_barttorvik.py).
# This stub is retained for future use once SR publishes 2026 player pages.
# ---------------------------------------------------------------------------
def scrape_player_pergame():
    url = f"{BASE}/seasons/men/{YEAR}-per-game.html"
    try:
        soup = fetch(url)
    except Exception as e:
        print(f"    SR player per-game page unavailable ({e}). Use barttorvik player data instead.")
        return
    df = extract_table(soup, "per_game_stats")
    if df.empty:
        print("    Could not parse player per-game stats.")
        return
    out = os.path.join(OUT_DIR, f"player_pergame_{YEAR}.csv")
    df.to_csv(out, index=False)
    print(f"    Saved {len(df)} rows -> {out}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print(f"=== Sports-Reference CBB Scraper — {YEAR} ===\n")

    print("[1/4] Team basic season stats")
    try:
        scrape_team_stats()
    except Exception as e:
        print(f"    ERROR: {e}")

    print("\n[2/4] Team advanced season stats")
    try:
        scrape_team_advanced()
    except Exception as e:
        print(f"    ERROR: {e}")

    print("\n[3/4] Tournament results")
    try:
        scrape_tournament()
    except Exception as e:
        print(f"    ERROR: {e}")

    print("\n[4/4] Player per-game stats")
    try:
        scrape_player_pergame()
    except Exception as e:
        print(f"    ERROR: {e}")

    print("\n=== Done ===")
