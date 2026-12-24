import json
from datetime import datetime
import pandas as pd
import yfinance as yf

# Starter list (Symbol: Industry). Add as many NSE stocks as you want!
STOCKS = {
    "RELIANCE": "Energy", "ONGC": "Energy", "NTPC": "Energy",
    "TCS": "Software Services", "INFY": "Software Services", "HCLTECH": "Software Services", "PERSISTENT": "Software Services",
    "HDFCBANK": "Banks", "ICICIBANK": "Banks", "SBIN": "Banks", "AXISBANK": "Banks",
    "SUNPHARMA": "Pharmaceuticals", "DIVISLAB": "Pharmaceuticals", "LAURUSLABS": "Pharmaceuticals", "APLLTD": "Pharmaceuticals",
    "HAL": "Aerospace & Defense", "BEL": "Aerospace & Defense", "DATAPATTNS": "Aerospace & Defense", "ASTRAMICRO": "Aerospace & Defense",
    "M&M": "Auto", "TVSMOTOR": "Auto", "LUMAXTECH": "Auto Ancillaries", "RAYMOND": "Textiles", "TRENT": "Retail"
}

# Default groups highlighted in the "Strong Themes" table
WATCHED_GROUPS = ["Aerospace & Defense", "Software Services"]

tickers = [f"{s}.NS" for s in STOCKS.keys()]
data = yf.download(tickers, period="1y", group_by="ticker", progress=False)

def calc_snapshot(offset):
    """Calculates stock metrics at `offset` trading days ago (0 = today, 5 = 5 sessions ago)."""
    rows = []
    for sym, ind in STOCKS.items():
        t = f"{sym}.NS"
        if t not in data or data[t].dropna().empty:
            continue
        df = data[t].dropna()
        if len(df) < 70 + offset:
            continue

        sub = df.iloc[:-offset] if offset > 0 else df
        close, high, low = sub["Close"], sub["High"], sub["Low"]
        curr_c, curr_h, curr_l = float(close.iloc[-1]), float(high.iloc[-1]), float(low.iloc[-1])

        ma50 = float(close.rolling(50).mean().iloc[-1])
        high_26w = float(high.tail(126).max())

        # RS raw: 1-year return with last 3 months (63 days) double-weighted
        r_3m = (curr_c / float(close.iloc[-63]) - 1) if len(close) >= 63 else 0
        r_1y = (curr_c / float(close.iloc[0]) - 1)

        rows.append({
            "symbol": sym,
            "industry": ind,
            "price": round(curr_c, 2),
            "above_50d": curr_c > ma50,
            "near_26w": curr_c >= (0.90 * high_26w),  # within 10% of 26-week high
            "h1m": curr_h >= float(high.tail(21).max()),
            "l1m": curr_l <= float(low.tail(21).min()),
            "h6m": curr_h >= high_26w,
            "l6m": curr_l <= float(low.tail(126).min()),
            "h52w": curr_h >= float(high.max()),
            "l52w": curr_l <= float(low.min()),
            "rs_raw": (2 * r_3m) + r_1y
        })

    df_s = pd.DataFrame(rows)
    if not df_s.empty:
        df_s["rs"] = (df_s["rs_raw"].rank(pct=True) * 98 + 1).round().astype(int)
    return df_s

now_df = calc_snapshot(0)
prev_df = calc_snapshot(5)

# --- Build Industry Group Rankings (Now vs 5 Sessions Ago) ---
def rank_groups(df):
    if df.empty:
        return pd.DataFrame()
    g = df.groupby("industry").agg(
        count=("symbol", "count"),
        pct_50d=("above_50d", lambda x: round(x.mean() * 100)),
        pct_26w=("near_26w", lambda x: round(x.mean() * 100)),
        median_rs=("rs", "median")
    ).reset_index()
    g["median_rs"] = g["median_rs"].round().astype(int)
    # Composite score for ranking groups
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
        d_rs = int(r["median_rs"] - p["median_rs"])
    else:
        prev_rank, d_50d, d_26w, d_rs = int(r["rank"]), 0, 0, 0

    rank_change = prev_rank - int(r["rank"])  # positive = moved up in rank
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

# --- Overall Market Breadth ---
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
