import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import pandas as pd
import yfinance as yf

WATCHED_GROUPS = ["Aerospace & Defense", "Information Technology Services"]

# --- 1. Load symbols from stocks.txt ---
with open("stocks.txt", "r") as f:
    raw = f.read()
symbols = sorted(set(s.strip().upper() for s in re.split(r"[,\s]+", raw) if s.strip()))

# --- 2. Download 1Y price data in batches ---
all_data = {}
for i in range(0, len(symbols), 150):
    batch = symbols[i:i + 150]
    tickers = [f"{s}.NS" for s in batch]
    try:
        df_batch = yf.download(tickers, period="1y", group_by="ticker", progress=False, threads=True)
        for s in batch:
            t = f"{s}.NS"
            if len(batch) == 1:
                sub = df_batch.dropna(how="all")
            elif t in df_batch.columns.get_level_values(0):
                sub = df_batch[t].dropna(how="all")
            else:
                continue
            if not sub.empty:
                all_data[s] = sub
    except Exception as e:
        print(f"Batch error: {e}")

# --- 3. Operator & Liquidity Filter ---
clean_data = {}
for sym, df in all_data.items():
    df = df.dropna(subset=["Close", "High", "Low", "Volume"])
    if len(df) < 70:
        continue
    if float(df["Close"].iloc[-1]) < 20:
        continue
    if float((df["Close"] * df["Volume"]).tail(20).mean()) < 10_000_000:  # ₹1 Cr min avg turnover
        continue
    if int((df["High"].tail(30) == df["Low"].tail(30)).sum()) >= 3:  # Circuit-locked filter
        continue
    clean_data[sym] = df

# --- 4. Auto-fetch & Cache Industries ---
ind_file = "industries.json"
industries = json.load(open(ind_file)) if os.path.exists(ind_file) else {}
missing = [s for s in clean_data.keys() if s not in industries]

def fetch_industry(sym):
    try:
        info = yf.Ticker(f"{sym}.NS").info
        return sym, info.get("industry") or info.get("sector") or "Other"
    except Exception:
        return sym, "Other"

if missing:
    with ThreadPoolExecutor(max_workers=10) as ex:
        for sym, ind in ex.map(fetch_industry, missing):
            industries[sym] = ind
    with open(ind_file, "w") as f:
        json.dump(industries, f, indent=2)

# --- 5. Calculate Breadth, Returns, ADR, Liquidity & 4-Quarter RS ---
def pct_ret(close, days):
    if len(close) > days:
        return round((float(close.iloc[-1]) / float(close.iloc[-1 - days]) - 1) * 100, 1)
    return round((float(close.iloc[-1]) / float(close.iloc[0]) - 1) * 100, 1)

def calc_snapshot(offset):
    rows = []
    for sym, df in clean_data.items():
        if len(df) < 70 + offset:
            continue
        sub = df.iloc[:-offset] if offset > 0 else df
        close, high, low, vol = sub["Close"], sub["High"], sub["Low"], sub["Volume"]
        curr_c, curr_h, curr_l = float(close.iloc[-1]), float(high.iloc[-1]), float(low.iloc[-1])

        ma50 = float(close.rolling(50).mean().iloc[-1])
        high_1m = float(high.tail(21).max())
        high_3m = float(high.tail(63).max())
        high_6m = float(high.tail(126).max())
        high_52w = float(high.max())

        r_3m = (curr_c / float(close.iloc[-63]) - 1) if len(close) >= 63 else 0
        r_6m = (curr_c / float(close.iloc[-126]) - 1) if len(close) >= 126 else r_3m
        r_9m = (curr_c / float(close.iloc[-189]) - 1) if len(close) >= 189 else r_6m
        r_1y = (curr_c / float(close.iloc[0]) - 1)
        rs_raw = (0.40 * r_3m) + (0.20 * r_6m) + (0.20 * r_9m) + (0.20 * r_1y)

        row = {
            "symbol": sym,
            "industry": industries.get(sym, "Other"),
            "price": round(curr_c, 2),
            "adr": round(float(((high / low) - 1).tail(20).mean() * 100), 2),
            "turnover_cr": round(float((close * vol).tail(20).mean() / 1e7), 1),
            "above_50d": curr_c > ma50,
            "near_26w": curr_c >= (0.90 * high_6m),
            "pct_from_52w": round((1 - curr_h / high_52w) * 100, 2),
            "h1m": curr_h >= high_1m,
            "l1m": curr_l <= float(low.tail(21).min()),
            "h3m": curr_h >= high_3m,
            "h6m": curr_h >= high_6m,
            "l6m": curr_l <= float(low.tail(126).min()),
            "h52w": curr_h >= high_52w,
            "l52w": curr_l <= float(low.min()),
            "rs_raw": rs_raw
        }
        if offset == 0:
            row["ret"] = {
                "5": pct_ret(close, 5), "10": pct_ret(close, 10), "20": pct_ret(close, 20),
                "63": pct_ret(close, 63), "90": pct_ret(close, 90), "126": pct_ret(close, 126),
                "252": pct_ret(close, 250)
            }
        rows.append(row)

    df_s = pd.DataFrame(rows)
    if not df_s.empty:
        df_s["rs"] = (df_s["rs_raw"].rank(pct=True) * 98 + 1).round().astype(int)
    return df_s

now_df = calc_snapshot(0)
prev_df = calc_snapshot(5)

# --- 6. Strong Themes & Fresh Highs Cluster ---
def rank_groups(df):
    if df.empty:
        return pd.DataFrame()
    g = df.groupby("industry").agg(
        count=("symbol", "count"),
        pct_50d=("above_50d", lambda x: round(x.mean() * 100)),
        pct_26w=("near_26w", lambda x: round(x.mean() * 100)),
        pct_3m_h=("h3m", lambda x: round(x.mean() * 100)),
        pct_1m_h=("h1m", lambda x: round(x.mean() * 100)),
        median_rs=("rs", "median")
    ).reset_index()
    g = g[g["count"] >= 3].copy()
    g["median_rs"] = g["median_rs"].round().astype(int)
    g["score"] = g["median_rs"] + (0.5 * g["pct_50d"]) + (0.5 * g["pct_26w"])
    g = g.sort_values("score", ascending=False).reset_index(drop=True)
    g["rank"] = g.index + 1
    return g

g_now = rank_groups(now_df)
g_prev = rank_groups(prev_df).set_index("industry") if not prev_df.empty else pd.DataFrame()

themes = []
total_groups = len(g_now)
for _, r in g_now.iterrows():
    ind = r["industry"]
    if not g_prev.empty and ind in g_prev.index:
        p = g_prev.loc[ind]
        prev_rank, d_50d, d_26w = int(p["rank"]), int(r["pct_50d"] - p["pct_50d"]), int(r["pct_26w"] - p["pct_26w"])
    else:
        prev_rank, d_50d, d_26w = int(r["rank"]), 0, 0

    rc = prev_rank - int(r["rank"])
    verdict = "Improving" if (rc > 0 and (d_50d >= 0 or d_26w >= 0)) else ("Weakening" if (rc < 0 and d_50d <= 0 and d_26w <= 0) else "Mixed")
    steam = "Building" if (d_50d >= 5 and d_26w >= 5) else ("Fading" if (d_50d <= -5 and d_26w <= -5) else "Holding")

    themes.append({
        "group": ind, "count": int(r["count"]), "watched": ind in WATCHED_GROUPS,
        "verdict": verdict, "rank_now": int(r["rank"]), "rank_prev": prev_rank,
        "total_groups": total_groups, "above_50d": int(r["pct_50d"]), "above_50d_diff": d_50d,
        "near_26w": int(r["pct_26w"]), "near_26w_diff": d_26w,
        "pct_3m_h": int(r["pct_3m_h"]), "pct_1m_h": int(r["pct_1m_h"]),
        "median_rs": int(r["median_rs"]), "steam": steam
    })

total = len(now_df)
cols = ["symbol", "industry", "price", "adr", "turnover_cr", "rs", "pct_from_52w", "h1m", "h3m", "h6m", "h52w", "ret"]
stocks_out = now_df.sort_values("rs", ascending=False)[cols].to_dict(orient="records") if total else []

output = {
    "updated": datetime.utcnow().strftime("%d %b %y · %H:%M UTC"),
    "total_stocks": total,
    "pct_above_50d": round(now_df["above_50d"].mean() * 100) if total else 0,
    "highs_lows": {
        "h1m": int(now_df["h1m"].sum()), "l1m": int(now_df["l1m"].sum()), "net1m": int(now_df["h1m"].sum() - now_df["l1m"].sum()),
        "h6m": int(now_df["h6m"].sum()), "l6m": int(now_df["l6m"].sum()), "net6m": int(now_df["h6m"].sum() - now_df["l6m"].sum()),
        "h52w": int(now_df["h52w"].sum()), "l52w": int(now_df["l52w"].sum()), "net52w": int(now_df["h52w"].sum() - now_df["l52w"].sum())
    } if total else {},
    "themes": themes,
    "stocks": stocks_out
}

with open("data.json", "w") as f:
    json.dump(output, f, indent=2)
print("Updated data.json successfully.")
