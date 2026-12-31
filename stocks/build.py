"""Writes data.json: S&P 500 stocks below, or within 10% above, the 200-week SMA."""
import json
from datetime import datetime, timezone
from io import StringIO
from pathlib import Path

import pandas as pd
import requests
import yfinance as yf

OUT = Path(__file__).with_name("data.json")
WIKI = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"

r = requests.get(WIKI, headers={"User-Agent": "sma-watch/1.0"}, timeout=30)
r.raise_for_status()
table = pd.read_html(StringIO(r.text), attrs={"id": "constituents"})[0]
names = {s.strip().replace(".", "-"): n for s, n in zip(table["Symbol"], table["Security"])}
if not 490 <= len(names) <= 520:
    raise SystemExit(f"Suspicious symbol count: {len(names)}")

old = json.loads(OUT.read_text()) if OUT.exists() else {}
before, now = set(old.get("symbols", [])), set(names)
changes = old.get("changes", [])
today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
if before:
    changes = ([{"date": today, "type": "Added", "symbol": s} for s in sorted(now - before)]
               + [{"date": today, "type": "Removed", "symbol": s} for s in sorted(before - now)]
               + changes)[:30]

data = yf.download(sorted(names), period="20y", interval="1d",
                   auto_adjust=False, progress=False)
close = data["Close"].resample("W-FRI").last()
low = data["Low"].resample("W-FRI").min()

stocks, got = [], 0
for s, name in names.items():
    c = close[s].dropna()
    if c.empty:
        continue
    got += 1
    if len(c) < 200:
        continue
    sma = c.rolling(200).mean()
    price, line = c.iloc[-1], sma.iloc[-1]
    dist = (price / line - 1) * 100
    if dist > 10:
        continue
    tail = sma.dropna().tail(156).index
    # $1,000 bought at the weekly close of each new touch (none in the 4 weeks before)
    hit = low[s].reindex(c.index) <= sma.shift(1)
    first = hit & (hit.astype(int).shift(1).rolling(4, min_periods=1).sum().fillna(0) == 0)
    buys = c[first]
    stocks.append({
        "symbol": s, "name": name,
        "buys": int(len(buys)), "value": round(float((1000 / buys).sum() * price)),
        "since": sma.dropna().index[0].strftime("%Y"),
        "price": round(float(price), 2), "sma": round(float(line), 2),
        "dist": round(float(dist), 2),
        "touched": bool(low[s].dropna().iloc[-1] <= line),
        "dates": [d.strftime("%Y-%m-%d") for d in tail],
        "closes": [round(float(v), 2) for v in c.loc[tail]],
        "smas": [round(float(v), 2) for v in sma.loc[tail]],
    })

if got < 0.9 * len(names):
    raise SystemExit(f"Only got {got} stocks; keeping the old data")

stocks.sort(key=lambda x: x["dist"])  # furthest below first, then nearest above
def upcoming_changes():
    """Announced changes that have not taken effect yet (from Wikipedia)."""
    url = "https://en.wikipedia.org/wiki/Historical_components_of_the_S%26P_500"
    page = requests.get(url, headers={"User-Agent": "sma-watch/1.0"}, timeout=30)
    page.raise_for_status()
    ny_today = pd.Timestamp.now(tz="America/New_York").tz_localize(None).normalize()
    rows = []
    for t in pd.read_html(StringIO(page.text)):
        cols = [" ".join(map(str, c)) if isinstance(c, tuple) else str(c) for c in t.columns]
        if not (cols and "Date" in cols[0] and any("Added" in c for c in cols)):
            continue
        t.columns = cols
        pick = lambda word: next(c for c in cols if word in c and ("Ticker" in c or "Symbol" in c))
        for _, r in t.iterrows():
            date = pd.to_datetime(str(r[cols[0]]).split("[")[0], errors="coerce")
            if pd.notna(date) and date > ny_today:
                rows.append({"date": date.strftime("%Y-%m-%d"),
                             "added": str(r[pick("Added")]).replace("nan", "-"),
                             "removed": str(r[pick("Removed")]).replace("nan", "-")})
    return rows


try:
    upcoming = upcoming_changes()
except Exception as e:  # the stock list must still update
    print("Upcoming changes failed:", e)
    upcoming = None

OUT.write_text(json.dumps({
    "upcoming": upcoming,
    "updated": datetime.now(timezone.utc).isoformat(timespec="minutes"),
    "symbols": sorted(names), "changes": changes, "stocks": stocks,
}, separators=(",", ":")))
print(f"{len(stocks)} stocks written")
