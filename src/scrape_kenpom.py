"""
KenPom public ratings scraper — Phase 2, NCAA March Madness 2026
Scrapes ONLY the publicly accessible front-page ratings table at kenpom.com.
Subscription-gated pages are NOT accessed.

Output: data/raw/kenpom_ratings_2026.csv
Columns captured (all from the public summary table):
  Team, Conf, W-L, AdjEM, AdjO, AdjD, AdjT, Luck, SOS_AdjEM,
  OppO, OppD, NCSOS_AdjEM
"""

import time
import os
import requests
import pandas as pd
from bs4 import BeautifulSoup

DELAY   = 3
YEAR    = 2026
URL     = "https://kenpom.com/"
HEADERS = {
    "User-Agent": "poc_model/1.0 research project (non-commercial)",
    "Accept": "text/html,application/xhtml+xml",
    "Accept-Language": "en-US,en;q=0.9",
}

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "raw")
os.makedirs(OUT_DIR, exist_ok=True)


def scrape_kenpom():
    print(f"  Fetching: {URL}")
    resp = requests.get(URL, headers=HEADERS, timeout=30)
    resp.raise_for_status()
    time.sleep(DELAY)

    soup = BeautifulSoup(resp.text, "lxml")

    # KenPom renders its main ratings in a <table id="ratings-table">
    table = soup.find("table", {"id": "ratings-table"})
    if table is None:
        # Try any table with 'AdjEM' header
        for t in soup.find_all("table"):
            if "AdjEM" in t.get_text():
                table = t
                break

    if table is None:
        print("  WARNING: Could not locate ratings table. KenPom may require login.")
        # Save raw HTML for manual inspection
        raw_html_path = os.path.join(OUT_DIR, "kenpom_raw.html")
        with open(raw_html_path, "w", encoding="utf-8") as f:
            f.write(resp.text)
        print(f"  Saved raw HTML -> {raw_html_path} (inspect manually)")
        return

    rows = []
    headers = []

    # Parse header rows (KenPom uses two header rows; combine them)
    thead = table.find("thead")
    if thead:
        header_rows = thead.find_all("tr")
        if len(header_rows) >= 2:
            top    = [th.get_text(strip=True) for th in header_rows[0].find_all("th")]
            bottom = [th.get_text(strip=True) for th in header_rows[1].find_all("th")]
            # Map: if top header spans multiple columns, prefix those bottom headers
            headers = []
            ti = 0
            for th in header_rows[0].find_all("th"):
                span = int(th.get("colspan", 1))
                prefix = th.get_text(strip=True)
                for _ in range(span):
                    if ti < len(bottom):
                        label = f"{prefix}_{bottom[ti]}" if prefix and bottom[ti] and prefix != bottom[ti] else (bottom[ti] or prefix)
                        headers.append(label.strip("_"))
                    ti += 1
        else:
            headers = [th.get_text(strip=True) for th in header_rows[0].find_all("th")]
    if not headers:
        headers = [th.get_text(strip=True) for th in table.find_all("th")]

    # Parse body rows
    tbody = table.find("tbody") or table
    for tr in tbody.find_all("tr"):
        cells = [td.get_text(strip=True) for td in tr.find_all("td")]
        if cells and len(cells) > 3:
            rows.append(cells)

    if not rows:
        print("  WARNING: Table found but no data rows parsed.")
        return

    # Align headers to data width
    data_width = max(len(r) for r in rows)
    if len(headers) > data_width:
        headers = headers[:data_width]
    elif len(headers) < data_width:
        headers += [f"col_{i}" for i in range(len(headers), data_width)]

    df = pd.DataFrame(rows, columns=headers)
    df = df[df.apply(lambda r: r.astype(str).str.strip().ne("").any(), axis=1)]
    df = df.reset_index(drop=True)

    out = os.path.join(OUT_DIR, f"kenpom_ratings_{YEAR}.csv")
    df.to_csv(out, index=False)
    print(f"  Saved {len(df)} rows -> {out}")
    print(f"  Columns: {list(df.columns)}")


if __name__ == "__main__":
    print(f"=== KenPom Public Ratings Scraper — {YEAR} ===\n")
    try:
        scrape_kenpom()
    except requests.exceptions.HTTPError as e:
        if e.response.status_code in (401, 403):
            print(f"  BLOCKED ({e.response.status_code}): KenPom front page requires login.")
            print("  Options: (a) log in manually and export CSV, or")
            print("           (b) use barttorvik.com (T-Rank) as a free KenPom alternative.")
        else:
            print(f"  HTTP ERROR: {e}")
    except Exception as e:
        print(f"  ERROR: {e}")
    print("\n=== Done ===")
