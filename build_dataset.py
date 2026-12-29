import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"
RAW_START = "2024-03-20"
DATA_START = "2025-03-21"
COMPONENTS = ["momentum", "strength", "breadth", "put_call", "volatility", "safe_haven"]


def clean_date(s):
    return pd.to_datetime(s).dt.normalize()


def download_index():
    import pytse_client as tse

    print("downloading index...", flush=True)

    df = tse.FinancialIndex(symbol="شاخص کل").history.copy()
    df["date"] = clean_date(df["date"])
    df = df[["date", "close"]].rename(columns={"close": "tedpix"})
    df = df[df["date"] >= RAW_START].sort_values("date").drop_duplicates("date")
    df.to_csv(RAW / "tedpix.csv", index=False)
    return df


def download_panel():
    import time

    import pytse_client as tse

    cache = RAW / "chunks"
    cache.mkdir(parents=True, exist_ok=True)
    print("getting symbol list...", flush=True)
    symbols = list(tse.all_symbols())
    print(f"{len(symbols)} symbols", flush=True)
    frames = []
    for start in range(0, len(symbols), 50):
        part = cache / f"chunk_{start // 50:03d}.parquet"
        if part.exists():
            frames.append(pd.read_parquet(part))
            print(f"cached {min(start + 50, len(symbols))}/{len(symbols)}", flush=True)
            continue
        data = None
        for attempt in range(3):
            try:
                data = tse.download(symbols=symbols[start:start + 50],
                                    write_to_csv=False, adjust=True, include_jdate=True)
                break
            except Exception as e:
                print(f"retry {attempt + 1}: {type(e).__name__}", flush=True)
                time.sleep(10 * (attempt + 1))
        if not data:
            print(f"skipped symbols {start}-{start + 50}")
            continue
        chunk = []
        for symbol, df in data.items():
            if df is None or len(df) == 0:
                continue
            x = df.copy()
            x["date"] = clean_date(x["date"])
            x = x[x["date"] >= RAW_START]
            if len(x) == 0:
                continue
            x["symbol"] = symbol
            x["jdate"] = x["jdate"].astype(str)
            chunk.append(x[["date", "jdate", "symbol", "open", "high", "low", "close", "volume"]])
        if chunk:
            part_df = pd.concat(chunk, ignore_index=True)
            part_df.to_parquet(part, index=False)
            frames.append(part_df)
        print(f"done {min(start + 50, len(symbols))}/{len(symbols)}", flush=True)
    panel = pd.concat(frames, ignore_index=True)
    panel = panel.sort_values(["symbol", "date"]).drop_duplicates(["symbol", "date"])
    panel.to_parquet(RAW / "panel.parquet", index=False)
    return panel


def download_gold():
    import pytse_client as tse

    print("downloading gold fund...", flush=True)
    data = tse.download(symbols=["عیار"], write_to_csv=False, adjust=True, include_jdate=True)
    df = list(data.values())[0].copy()
    df["date"] = clean_date(df["date"])
    df = df[["date", "close"]].rename(columns={"close": "gold"})
    df = df[df["date"] >= RAW_START].sort_values("date").drop_duplicates("date")
    df.to_csv(RAW / "gold.csv", index=False)
    return df


def load_optional(name, value_name):
    path = RAW / name
    if not path.exists():
        return None
    df = pd.read_csv(path)
    df["date"] = clean_date(df["date"])
    return df[["date", value_name]].sort_values("date").drop_duplicates("date")


def trailing_score(s, window=504):
    lo = s.rolling(window, min_periods=60).min()
    hi = s.rolling(window, min_periods=60).max()
    return (100 * (s - lo) / (hi - lo)).clip(0, 100)


def label(score):
    bins = [-np.inf, 25, 45, 55, 75, np.inf]
    names = ["extreme_fear", "fear", "neutral", "greed", "extreme_greed"]
    return pd.cut(score, bins=bins, labels=names)


def build(index, panel, gold=None, options=None):
    df = index.copy().sort_values("date")
    df["momentum"] = df["tedpix"] - df["tedpix"].rolling(125).mean()
    ret = np.log(df["tedpix"]).diff()
    vol = ret.rolling(252).std() * np.sqrt(252)
    df["volatility"] = -(vol / vol.shift(1))

    p = panel.sort_values(["symbol", "date"]).copy()
    g = p.groupby("symbol", sort=False)
    p["prev_close"] = g["close"].shift(1)
    p["high_52w"] = g["close"].transform(lambda s: s.rolling(252, min_periods=200).max())
    p["low_52w"] = g["close"].transform(lambda s: s.rolling(252, min_periods=200).min())
    p["at_high"] = (p["close"] >= p["high_52w"]).astype(float)
    p["at_low"] = (p["close"] <= p["low_52w"]).astype(float)
    p.loc[p["high_52w"].isna(), ["at_high", "at_low"]] = np.nan
    p["up_volume"] = np.where(p["close"] > p["prev_close"], p["volume"], 0)
    p["down_volume"] = np.where(p["close"] < p["prev_close"], p["volume"], 0)
    daily = p.groupby("date").agg(
        symbols=("symbol", "nunique"),
        highs=("at_high", "sum"),
        lows=("at_low", "sum"),
        up_volume=("up_volume", "sum"),
        down_volume=("down_volume", "sum"),
    ).reset_index()
    daily["strength"] = daily["highs"] - daily["lows"]
    daily["breadth"] = daily["up_volume"] - daily["down_volume"]
    df = df.merge(daily, on="date", how="left")

    if gold is not None:
        df = df.merge(gold, on="date", how="left")
        df["gold"] = df["gold"].ffill()
        df["safe_haven"] = df["tedpix"].pct_change(30) - df["gold"].pct_change(30)
    else:
        df["safe_haven"] = np.nan

    if options is not None:
        df = df.merge(options, on="date", how="left")
        df["put_call"] = df["call_volume"] / df["put_volume"].replace(0, np.nan)
    else:
        df["put_call"] = np.nan

    for c in COMPONENTS:
        df[c + "_score"] = trailing_score(df[c])
    scores = [c + "_score" for c in COMPONENTS]
    df["components_used"] = df[scores].notna().sum(axis=1)
    df["fear_greed"] = df[scores].mean(axis=1, skipna=True)
    df["label"] = label(df["fear_greed"])
    df = df[df["date"] >= DATA_START].reset_index(drop=True)
    cols = ["date", "tedpix", "symbols"] + COMPONENTS + scores + [
        "components_used", "fear_greed", "label"]
    return df[cols]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-download", action="store_true")
    args = ap.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    if args.skip_download:
        index = pd.read_csv(RAW / "tedpix.csv", parse_dates=["date"])
        panel = pd.read_parquet(RAW / "panel.parquet")
    else:
        index = download_index()
        panel = download_panel()
    gold = load_optional("gold.csv", "gold")
    if gold is None and not args.skip_download:
        gold = download_gold()
    options = None
    if (RAW / "options.csv").exists():
        options = pd.read_csv(RAW / "options.csv", parse_dates=["date"])
    data = build(index, panel, gold, options)
    data.to_parquet(OUT / "tehran_fear_greed.parquet", index=False)
    data.to_csv(OUT / "tehran_fear_greed.csv", index=False)
    print(data.tail())
    print(f"rows={len(data)}  {data['date'].min().date()} .. {data['date'].max().date()}")


if __name__ == "__main__":
    main()
