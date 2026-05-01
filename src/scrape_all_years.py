"""
Multi-year scrape orchestrator — 2022-2025
Runs Barttorvik and Sports-Reference scrapers for each year.
Box score scraping (slowest, SR rate-limited) runs last, one year at a time.

Usage:  python scrape_all_years.py [--skip-boxscores]

2026 data is assumed already scraped.  Only 2022-2025 are run here.
"""

import subprocess
import sys
import os
import time

PYTHON  = os.path.join(os.path.dirname(__file__), "..", ".venv", "bin", "python")
SRC     = os.path.dirname(__file__)
YEARS   = [2022, 2023, 2024, 2025]
SKIP_BS = "--skip-boxscores" in sys.argv


def run(script, year, timeout=600):
    """Run a scraper script for a given year; print live output."""
    cmd = [PYTHON, os.path.join(SRC, script), str(year)]
    print(f"\n{'='*60}")
    print(f"  {script}  year={year}")
    print(f"{'='*60}")
    result = subprocess.run(cmd, timeout=timeout)
    if result.returncode != 0:
        print(f"  WARNING: {script} year={year} exited with code {result.returncode}")
    return result.returncode == 0


# ---------------------------------------------------------------------------
# Phase 1 — Barttorvik (fast, no aggressive rate limiting)
# ---------------------------------------------------------------------------
print("\n=== PHASE 1: Barttorvik ===")
for year in YEARS:
    run("scrape_barttorvik.py", year)

# ---------------------------------------------------------------------------
# Phase 2 — SR team stats + tournament brackets (moderate)
# ---------------------------------------------------------------------------
print("\n=== PHASE 2: Sports-Reference team stats & brackets ===")
for year in YEARS:
    run("scrape_sref.py", year)
    time.sleep(10)   # extra pause between years

# ---------------------------------------------------------------------------
# Phase 3 — SR box scores (slow, rate-limited, checkpointed)
# 67 games × 8s/game = ~9 min per year; 429 retries add up to ~1 hr each
# ---------------------------------------------------------------------------
if SKIP_BS:
    print("\n=== PHASE 3: Box scores skipped (--skip-boxscores) ===")
else:
    print("\n=== PHASE 3: SR tournament box scores (rate-limited) ===")
    for year in YEARS:
        print(f"\n--- Box scores: {year} ---")
        ok = run("scrape_tournament_boxscores.py", year, timeout=7200)
        if not ok:
            print(f"  Box scores for {year} may be incomplete — check checkpoint file")
        # Pause between years to let SR rate limit reset
        if year != YEARS[-1]:
            print(f"  Waiting 120s between years...")
            time.sleep(120)

print("\n=== All scraping complete ===")
print("Run build_multi_year_dataset.py next.")
