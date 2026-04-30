"""
NCAA tournament box score scraper — 2026
Scrapes individual player points from every 2026 NCAA tournament game.

Steps:
  1. Fetch the bracket page to discover all game box score URLs
  2. For each game, parse both teams' basic box score tables
  3. Aggregate total points per player across all games
  4. Save:
       data/raw/tournament_boxscores_2026.csv  — one row per player-game
       data/raw/player_tournament_pts_2026.csv — one row per player (summed)
"""

import os
import re
import time
import requests
import pandas as pd
from bs4 import BeautifulSoup, Comment

DELAY        = 8      # seconds between every request (success or failure)
RETRY_DELAY  = 300    # seconds to wait after a 429 before retrying
MAX_RETRIES  = 12     # 12 × 300 s = up to 1 hour waiting on 429s
YEAR    = 2026
BASE    = "https://www.sports-reference.com/cbb"
DOMAIN  = "https://www.sports-reference.com"
HEADERS = {"User-Agent": "poc_model/1.0 research project (non-commercial)"}
OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "raw")
os.makedirs(OUT_DIR, exist_ok=True)

# SR box score team slug -> Barttorvik team name
SLUG_TO_BT = {
    "air-force":          "Air Force",
    "alabama":            "Alabama",
    "alabama-state":      "Alabama St.",
    "arkansas":           "Arkansas",
    "arizona":            "Arizona",
    "arizona-state":      "Arizona St.",
    "auburn":             "Auburn",
    "baylor":             "Baylor",
    "brigham-young":      "BYU",
    "california-baptist": "Cal Baptist",
    "clemson":            "Clemson",
    "connecticut":        "Connecticut",
    "creighton":          "Creighton",
    "duke":               "Duke",
    "florida":            "Florida",
    "florida-state":      "Florida St.",
    "furman":             "Furman",
    "gonzaga":            "Gonzaga",
    "georgia":            "Georgia",
    "high-point":         "High Point",
    "hofstra":            "Hofstra",
    "houston":            "Houston",
    "howard":             "Howard",
    "idaho":              "Idaho",
    "illinois":           "Illinois",
    "iowa":               "Iowa",
    "iowa-state":         "Iowa St.",
    "kansas":             "Kansas",
    "kansas-state":       "Kansas St.",
    "kennesaw-state":     "Kennesaw St.",
    "kentucky":           "Kentucky",
    "lehigh":             "Lehigh",
    "long-island-university": "LIU",
    "louisville":         "Louisville",
    "marquette":          "Marquette",
    "mcneese-state":      "McNeese St.",
    "miami-fl":           "Miami FL",
    "michigan":           "Michigan",
    "michigan-state":     "Michigan St.",
    "mississippi":        "Ole Miss",
    "missouri":           "Missouri",
    "nebraska":           "Nebraska",
    "north-carolina":     "North Carolina",
    "north-carolina-state": "N.C. State",
    "north-dakota-state": "North Dakota St.",
    "northern-iowa":      "Northern Iowa",
    "ohio-state":         "Ohio St.",
    "oklahoma-state":     "Oklahoma St.",
    "purdue":             "Purdue",
    "queens-nc":          "Queens",
    "saint-marys-ca":     "Saint Mary's",
    "siena":              "Siena",
    "southern-methodist": "SMU",
    "st-johns-ny":        "St. John's",
    "tennessee":          "Tennessee",
    "tennessee-state":    "Tennessee St.",
    "texas":              "Texas",
    "texas-am":           "Texas A&M",
    "texas-christian":    "TCU",
    "texas-tech":         "Texas Tech",
    "ucla":               "UCLA",
    "utah-state":         "Utah St.",
    "vanderbilt":         "Vanderbilt",
    "villanova":          "Villanova",
    "virginia":           "Virginia",
    "wright-state":       "Wright St.",
    "wisconsin":          "Wisconsin",
}


def fetch(url: str) -> BeautifulSoup:
    full_url = DOMAIN + url if url.startswith("/") else url
    print(f"  Fetching: {full_url}")
    for attempt in range(1, MAX_RETRIES + 1):
        resp = requests.get(full_url, headers=HEADERS, timeout=30)
        if resp.status_code == 429:
            print(f"  Rate limited (429) — waiting {RETRY_DELAY}s before retry {attempt}/{MAX_RETRIES}...")
            time.sleep(RETRY_DELAY)
            continue
        time.sleep(DELAY)
        resp.raise_for_status()
        return BeautifulSoup(resp.text, "html.parser")
    raise RuntimeError(f"Failed after {MAX_RETRIES} retries: {full_url}")


def find_table(soup: BeautifulSoup, table_id: str):
    """Find table by id, checking both direct and comment-wrapped."""
    t = soup.find("table", {"id": table_id})
    if t:
        return t
    for comment in soup.find_all(string=lambda s: isinstance(s, Comment)):
        inner = BeautifulSoup(comment, "html.parser")
        t = inner.find("table", {"id": table_id})
        if t:
            return t
    return None


def parse_boxscore_table(soup: BeautifulSoup, table_id: str, team_bt: str, game_id: str):
    """Extract player rows from a basic box score table."""
    table = find_table(soup, table_id)
    if table is None:
        return []

    skip_first_cells = {"Starters", "Reserves", "School Totals", "Team Totals", ""}
    rows = []
    for tr in table.find_all("tr"):
        cells = tr.find_all(["td", "th"])
        if not cells:
            continue
        player = cells[0].get_text(strip=True)
        if player in skip_first_cells:
            continue
        # DNP or missing data — MP cell will be non-numeric
        if len(cells) < 23:
            continue
        mp_text = cells[1].get_text(strip=True)
        if not mp_text or not mp_text[0].isdigit():
            continue
        pts_text = cells[22].get_text(strip=True)
        try:
            pts = int(pts_text)
        except ValueError:
            pts = 0
        rows.append({
            "game_id":  game_id,
            "Player":   player,
            "Team":     team_bt,
            "PTS":      pts,
        })
    return rows


def get_2026_boxscore_urls(soup: BeautifulSoup):
    """Return all 2026 NCAA tournament box score URLs from the bracket page."""
    links = set()
    for a in soup.find_all("a", href=True):
        href = a["href"]
        if re.match(r"/cbb/boxscores/2026-\d{2}-\d{2}", href):
            links.add(href)
    return sorted(links)


def slug_from_table_id(table_id: str) -> str:
    """Extract team slug from 'box-score-basic-michigan' → 'michigan'."""
    return table_id.replace("box-score-basic-", "")


def scrape_all():
    print("=== Tournament Box Score Scraper — 2026 ===\n")

    raw_out  = os.path.join(OUT_DIR, f"tournament_boxscores_{YEAR}.csv")
    pts_out  = os.path.join(OUT_DIR, f"player_tournament_pts_{YEAR}.csv")
    ckpt_out = os.path.join(OUT_DIR, f"boxscore_checkpoint_{YEAR}.txt")

    # Load checkpoint: set of already-scraped game_ids
    done_ids = set()
    if os.path.exists(ckpt_out):
        with open(ckpt_out) as f:
            done_ids = {line.strip() for line in f if line.strip()}
        print(f"Resuming — {len(done_ids)} games already scraped\n")

    # Load any previously saved rows
    all_rows = []
    if os.path.exists(raw_out) and done_ids:
        all_rows = pd.read_csv(raw_out).to_dict("records")

    # Step 1: discover game URLs
    print("[1] Fetching bracket page...")
    bracket_soup = fetch(f"{BASE}/postseason/2026-ncaa.html")
    urls = get_2026_boxscore_urls(bracket_soup)
    print(f"  Found {len(urls)} 2026 tournament game URLs\n")

    # Step 2: scrape each game, skipping already-done ones
    for i, url in enumerate(urls, 1):
        game_id = url.split("/")[-1].replace(".html", "")
        if game_id in done_ids:
            print(f"[{i}/{len(urls)}] {game_id} — already scraped, skipping")
            continue

        print(f"[{i}/{len(urls)}] {game_id}")
        try:
            soup = fetch(url)
        except Exception as e:
            print(f"  ERROR fetching: {e}")
            continue

        # Find both teams' box score table IDs
        basic_table_ids = []
        for t in soup.find_all("table"):
            tid = t.get("id", "")
            if tid.startswith("box-score-basic-"):
                basic_table_ids.append(tid)
        for comment in soup.find_all(string=lambda s: isinstance(s, Comment)):
            inner = BeautifulSoup(comment, "html.parser")
            for t in inner.find_all("table"):
                tid = t.get("id", "")
                if tid.startswith("box-score-basic-") and tid not in basic_table_ids:
                    basic_table_ids.append(tid)

        if not basic_table_ids:
            print(f"  WARNING: no box score tables found")
        else:
            for table_id in basic_table_ids:
                slug    = slug_from_table_id(table_id)
                team_bt = SLUG_TO_BT.get(slug)
                if team_bt is None:
                    print(f"  WARNING: unknown slug '{slug}' — keeping raw slug")
                    team_bt = slug
                rows = parse_boxscore_table(soup, table_id, team_bt, game_id)
                print(f"  {team_bt}: {len(rows)} players")
                all_rows.extend(rows)

        # Mark game done and flush checkpoint + raw CSV
        done_ids.add(game_id)
        with open(ckpt_out, "a") as f:
            f.write(game_id + "\n")
        pd.DataFrame(all_rows).to_csv(raw_out, index=False)

    print(f"\nTotal player-game rows: {len(all_rows)}")

    if not all_rows:
        print("ERROR: No data scraped.")
        return

    # Aggregate: sum PTS per player+team
    df_games = pd.DataFrame(all_rows)
    df_pts = (df_games
              .groupby(["Player", "Team"])["PTS"]
              .sum()
              .reset_index()
              .rename(columns={"PTS": "tourn_pts_actual"})
              .sort_values("tourn_pts_actual", ascending=False)
              .reset_index(drop=True))

    df_pts.to_csv(pts_out, index=False)
    print(f"Saved player totals -> {pts_out}")

    print("\nTop 20 tournament scorers:")
    print(df_pts.head(20).to_string(index=False))


if __name__ == "__main__":
    scrape_all()
