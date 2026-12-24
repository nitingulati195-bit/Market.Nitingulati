import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import pandas as pd
import yfinance as yf

# Default groups highlighted in the "Strong Themes" table
WATCHED_GROUPS = ["Aerospace & Defense", "Information Technology Services"]

# --- 1. Load symbols from stocks.txt ---
with open("stocks.txt", "r") as f:
    raw = f.read()
symbols = sorted(set(s.strip().upper() for s in re.split(r"[,\s]+", raw) if s.strip()))
print(f"Loaded {len(symbols)} symbols from stocks.txt")

# --- 2. Download 1Y price data in batches ---
all_data = {}
batch_size = 150
for i in range(0, len(symbols), batch_size):
    batch = symbols[i:i + batch_size]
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
    curr_c = float(df["Close"].iloc[-1])
    if curr_c < 20:  # Price floor: ₹20
        continue
    avg_turnover_20d = float((df["Close"] * df["Volume"]).tail(20).mean())
    if avg_turnover_20d < 10_000_000:  # Min ₹1 Cr avg daily turnover
        continue
    circuit_days = int((df["High"].tail(30) == df["Low"].tail(30)).sum())
    if circuit_days >= 3:  # Remove circuit-locked / operator-prone stocks
        continue
    clean_data[sym] = df

print(f"Passed liquidity & operator filter: {len(clean_data)} of {len(symbols)} stocks")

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
    print(f"Fetching industries for {len(missing)} new stocks...")
    with ThreadPoolExecutor(max_workers=10) as ex:
        for sym, ind in ex.map(fetch_industry, missing):
            industries[sym] = ind
    with open(ind_file, "w") as f:
        json.dump(industries, f, indent=2)

# --- 5. Calculate Breadth & 4-Quarter RS ---
def calc_snapshot(offset):
    rows = []
    for sym, df in clean_data.items():
        if len(df) < 70 + offset:
            continue
        sub = df.iloc[:-offset] if offset > 0 else df
        close, high, low = sub["Close"], sub["High"], sub["Low"]
        curr_c, curr_h, curr_l = float(close.iloc[-1]), float(high.iloc[-1]), float(low.iloc[-1])

        ma50 = float(close.rolling(50).mean().iloc[-1])
        high_26w = float(high.tail(126).max())

        # IBD-style 4-quarter weighted RS (40% 3M + 20% 6M + 20% 9M + 20% 12M)
        r_3m = (curr_c / float(close.iloc[-63]) - 1) if len(close) >= 63 else 0
        r_6m = (curr_c / float(close.iloc[-126]) - 1) if len(close) >= 126 else r_3m
        r_9m = (curr_c / float(close.iloc[-189]) - 1) if len(close) >= 189 else r_6m
        r_1y = (curr_c / float(close.iloc[0]) - 1)
        rs_raw = (0.40 * r_3m) + (0.20 * r_6m) + (0.20 * r_9m) + (0.20 * r_1y)

        rows.append({
            "symbol": sym,
            "industry": industries.get(sym, "Other"),
            "price": round(curr_c, 2),
            "above_50d": curr_c > ma50,
            "near_26w": curr_c >= (0.90 * high_26w),
            "h1m": curr_h >= float(high.tail(21).max()),
            "l1m": curr_l <= float(low.tail(21).min()),
            "h6m": curr_h >= high_26w,
            "l6m": curr_l <= float(low.tail(126).min()),
            "h52w": curr_h >= float(high.max()),
            "l52w": curr_l <= float(low.min()),
            "rs_raw": rs_raw
        })

    df_s = pd.DataFrame(rows)
    if not df_s.empty:
        df_s["rs"] = (df_s["rs_raw"].rank(pct=True) * 98 + 1).round().astype(int)
    return df_s

now_df = calc_snapshot(0)
prev_df = calc_snapshot(5)

# --- 6. Rank Industry Groups (only industries with >= 3 stocks) ---
def rank_groups(df):
    if df.empty:
        return pd.DataFrame()
    g = df.groupby("industry").agg(
        count=("symbol", "count"),
        pct_50d=("above_50d", lambda x: round(x.mean() * 100)),
        pct_26w=("near_26w", lambda x: round(x.mean() * 100)),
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
        prev_rank = int(p["rank"])
        d_50d = int(r["pct_50d"] - p["pct_50d"])
        d_26w = int(r["pct_26w"] - p["pct_26w"])
    else:
        prev_rank, d_50d, d_26w = int(r["rank"]), 0, 0

    rank_change = prev_rank - int(r["rank"])
    if rank_change > 0 and (d_50d >= 0 or d_26w >= 0):
        verdict = "Improving"
    elif rank_change < 0 and (d_50d <= 0 and d_26w <= 0):
        verdict = "Weakening"
    else:
        verdict = "Mixed"

    if d_50d >= 5 and d_26w >= 5:
        steam = "Building"
    elif d_50d <= -5 and d_26w <= -5:
        steam = "Fading"
    else:
        steam = "Holding"

    themes.append({
        "group": ind,
        "watched": ind in WATCHED_GROUPS,
        "verdict": verdict,
        "rank_now": int(r["rank"]),
        "rank_prev": prev_rank,
        "total_groups": total_groups,
        "above_50d": int(r["pct_50d"]),
        "above_50d_diff": d_50d,
        "near_26w": int(r["pct_26w"]),
        "near_26w_diff": d_26w,
        "median_rs": int(r["median_rs"]),
        "steam": steam
    })

total = len(now_df)
stocks_out = now_df.sort_values("rs", ascending=False)[["symbol", "industry", "price", "rs", "h52w"]].to_dict(orient="records") if total else []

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
