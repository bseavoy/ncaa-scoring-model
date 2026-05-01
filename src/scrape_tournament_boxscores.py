"""
NCAA tournament box score scraper — multi-year capable

Usage:  python scrape_tournament_boxscores.py [YEAR]   (default: 2026)

Steps:
  1. Fetch the bracket page to discover all game box score URLs
  2. For each game, parse both teams' basic box score tables
  3. Aggregate total points per player across all games
  4. Save:
       data/raw/tournament_boxscores_{YEAR}.csv  — one row per player-game
       data/raw/player_tournament_pts_{YEAR}.csv — one row per player (summed)
"""

import sys
import os
import re
import time
import requests
import pandas as pd
from bs4 import BeautifulSoup, Comment

DELAY        = 8      # seconds between every request (success or failure)
RETRY_DELAY  = 300    # seconds to wait after a 429 before retrying
MAX_RETRIES  = 12     # 12 × 300 s = up to 1 hour waiting on 429s
YEAR    = int(sys.argv[1]) if len(sys.argv) > 1 else 2026
BASE    = "https://www.sports-reference.com/cbb"
DOMAIN  = "https://www.sports-reference.com"
HEADERS = {"User-Agent": "poc_model/1.0 research project (non-commercial)"}
OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "raw")
os.makedirs(OUT_DIR, exist_ok=True)

# SR box score team slug -> Barttorvik team name
# Covers all common NCAA tournament participants 2022-2026.
# Unknown slugs fall back to the raw slug with a WARNING printed.
SLUG_TO_BT = {
    # A
    "abilene-christian":       "Abilene Christian",
    "air-force":               "Air Force",
    "akron":                   "Akron",
    "alabama":                 "Alabama",
    "alabama-state":           "Alabama St.",
    "arizona":                 "Arizona",
    "arizona-state":           "Arizona St.",
    "arkansas":                "Arkansas",
    "arkansas-little-rock":    "Little Rock",
    "auburn":                  "Auburn",
    # B
    "baylor":                  "Baylor",
    "belmont":                 "Belmont",
    "boise-state":             "Boise St.",
    "brigham-young":           "BYU",
    # C
    "california-baptist":      "Cal Baptist",
    "charleston":              "Charleston",
    "chattanooga":             "Chattanooga",
    "clemson":                 "Clemson",
    "colgate":                 "Colgate",
    "colorado":                "Colorado",
    "colorado-state":          "Colorado St.",
    "connecticut":             "Connecticut",
    "creighton":               "Creighton",
    # D
    "delaware":                "Delaware",
    "drake":                   "Drake",
    "duke":                    "Duke",
    "duquesne":                "Duquesne",
    # F
    "florida":                 "Florida",
    "florida-atlantic":        "Florida Atlantic",
    "florida-state":           "Florida St.",
    "furman":                  "Furman",
    # G
    "georgetown":              "Georgetown",
    "georgia":                 "Georgia",
    "gonzaga":                 "Gonzaga",
    "grand-canyon":            "Grand Canyon",
    # H
    "high-point":              "High Point",
    "hofstra":                 "Hofstra",
    "houston":                 "Houston",
    "howard":                  "Howard",
    # I
    "idaho":                   "Idaho",
    "illinois":                "Illinois",
    "indiana":                 "Indiana",
    "indiana-state":           "Indiana St.",
    "iona":                    "Iona",
    "iowa":                    "Iowa",
    "iowa-state":              "Iowa St.",
    # J
    "jacksonville-state":      "Jacksonville St.",
    "james-madison":           "James Madison",
    # K
    "kansas":                  "Kansas",
    "kansas-state":            "Kansas St.",
    "kennesaw-state":          "Kennesaw St.",
    "kent-state":              "Kent St.",
    "kentucky":                "Kentucky",
    # L
    "lehigh":                  "Lehigh",
    "long-island-university":  "LIU",
    "longwood":                "Longwood",
    "louisiana-lafayette":     "Louisiana",
    "louisville":              "Louisville",
    "loyola-chicago":          "Loyola Chicago",
    # M
    "marquette":               "Marquette",
    "maryland":                "Maryland",
    "mcneese-state":           "McNeese St.",
    "memphis":                 "Memphis",
    "miami-fl":                "Miami FL",
    "michigan":                "Michigan",
    "michigan-state":          "Michigan St.",
    "mississippi":             "Ole Miss",
    "missouri":                "Missouri",
    "montana-state":           "Montana St.",
    "morehead-state":          "Morehead St.",
    "murray-state":            "Murray St.",
    # N
    "nebraska":                "Nebraska",
    "new-mexico-state":        "New Mexico St.",
    "norfolk-state":           "Norfolk St.",
    "north-carolina":          "North Carolina",
    "north-carolina-state":    "N.C. State",
    "north-dakota-state":      "North Dakota St.",
    "northern-iowa":           "Northern Iowa",
    "northern-kentucky":       "Northern Kentucky",
    "notre-dame":              "Notre Dame",
    # O
    "ohio-state":              "Ohio St.",
    "oklahoma":                "Oklahoma",
    "oklahoma-state":          "Oklahoma St.",
    "oral-roberts":            "Oral Roberts",
    # P
    "penn-state":              "Penn St.",
    "pennsylvania":            "Penn",
    "pittsburgh":              "Pittsburgh",
    "purdue":                  "Purdue",
    "purdue-fort-wayne":       "Purdue Fort Wayne",
    # Q
    "queens-nc":               "Queens",
    # R
    "richmond":                "Richmond",
    "rutgers":                 "Rutgers",
    # S
    "saint-josephs":           "Saint Joseph's",
    "saint-marys-ca":          "Saint Mary's",
    "saint-peters":            "Saint Peter's",
    "samford":                 "Samford",
    "san-diego-state":         "San Diego St.",
    "seton-hall":              "Seton Hall",
    "siena":                   "Siena",
    "south-dakota-state":      "South Dakota St.",
    "southern-methodist":      "SMU",
    "st-johns-ny":             "St. John's",
    "stetson":                 "Stetson",
    # T
    "tennessee":               "Tennessee",
    "tennessee-state":         "Tennessee St.",
    "texas":                   "Texas",
    "texas-am":                "Texas A&M",
    "texas-christian":         "TCU",
    "texas-tech":              "Texas Tech",
    "toledo":                  "Toledo",
    "tcu":                     "TCU",
    # U
    "uc-santa-barbara":        "UC Santa Barbara",
    "ucla":                    "UCLA",
    "usc":                     "USC",
    "utah-state":              "Utah St.",
    # V
    "vanderbilt":              "Vanderbilt",
    "vermont":                 "Vermont",
    "villanova":               "Villanova",
    "virginia":                "Virginia",
    "virginia-tech":           "Virginia Tech",
    # W
    "west-virginia":           "West Virginia",
    "wisconsin":               "Wisconsin",
    "wright-state":            "Wright St.",
    "wyoming":                 "Wyoming",
    # X / Y
    "xavier":                  "Xavier",
    "yale":                    "Yale",
    # Additional teams found in 2022-2025 scrapes
    "alabama-birmingham":       "UAB",
    "bryant":                   "Bryant",
    "cal-state-fullerton":      "Cal St. Fullerton",
    "california-santa-barbara": "UC Santa Barbara",
    "college-of-charleston":    "Charleston",
    "davidson":                 "Davidson",
    "fairleigh-dickinson":      "Fairleigh Dickinson",
    "georgia-state":            "Georgia St.",
    "louisiana-state":          "LSU",
    "loyola-il":                "Loyola Chicago",
    "mississippi-state":        "Mississippi St.",
    "nevada":                   "Nevada",
    "north-carolina-asheville": "UNC Asheville",
    "northwestern":             "Northwestern",
    "princeton":                "Princeton",
    "providence":               "Providence",
    "san-francisco":            "San Francisco",
    "southeast-missouri-state": "Southeast Missouri St.",
    "southern-california":      "USC",
    "texas-am-corpus-christi":  "Texas A&M Corpus Chris",
    "texas-southern":           "Texas Southern",
    "virginia-commonwealth":    "VCU",
    # 2024 additions
    "dayton":                   "Dayton",
    "grambling":                "Grambling St.",
    "long-beach-state":         "Long Beach St.",
    "new-mexico":               "New Mexico",
    "oakland":                  "Oakland",
    "oregon":                   "Oregon",
    "south-carolina":           "South Carolina",
    "wagner":                   "Wagner",
    "washington-state":         "Washington St.",
    "western-kentucky":             "Western Kentucky",
    # 2025 additions
    "american":                     "American",
    "california-san-diego":         "UC San Diego",
    "liberty":                      "Liberty",
    "lipscomb":                     "Lipscomb",
    "montana":                      "Montana",
    "mount-st-marys":               "Mount St. Mary's",
    "nebraska-omaha":               "Nebraska Omaha",
    "north-carolina-wilmington":    "UNC Wilmington",
    "robert-morris":                "Robert Morris",
    "saint-francis-pa":             "Saint Francis",
    "southern-illinois-edwardsville": "SIU Edwardsville",
    "troy":                         "Troy",
    "wofford":                      "Wofford",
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


def get_boxscore_urls(soup: BeautifulSoup, year: int):
    """Return all NCAA tournament box score URLs for the given year."""
    links = set()
    for a in soup.find_all("a", href=True):
        href = a["href"]
        if re.match(rf"/cbb/boxscores/{year}-\d{{2}}-\d{{2}}", href):
            links.add(href)
    return sorted(links)


def slug_from_table_id(table_id: str) -> str:
    """Extract team slug from 'box-score-basic-michigan' → 'michigan'."""
    return table_id.replace("box-score-basic-", "")


def scrape_all():
    print(f"=== Tournament Box Score Scraper — {YEAR} ===\n")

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
    bracket_soup = fetch(f"{BASE}/postseason/{YEAR}-ncaa.html")
    urls = get_boxscore_urls(bracket_soup, YEAR)
    print(f"  Found {len(urls)} {YEAR} tournament game URLs\n")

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
