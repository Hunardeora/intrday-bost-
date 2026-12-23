import io
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
import pytz
import requests
import streamlit as st
import yfinance as yf

IST = pytz.timezone("Asia/Kolkata")

FALLBACK_SYMBOLS = [
    "RELIANCE", "TCS", "HDFCBANK", "ICICIBANK", "INFY", "SBIN", "BHARTIARTL",
    "ITC", "KOTAKBANK", "LT", "AXISBANK", "HINDUNILVR", "MARUTI", "SUNPHARMA",
    "TATAMOTORS", "M&M", "TITAN", "BAJFINANCE", "ULTRACEMCO", "WIPRO",
]


@st.cache_data(ttl=3600, show_spinner=False)
def get_nse_symbols() -> tuple[list[str], str]:
    url = "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv"
    headers = {
        "User-Agent": "Mozilla/5.0",
        "Accept": "text/csv,application/xhtml+xml,*/*",
        "Referer": "https://www.nseindia.com/",
    }
    try:
        resp = requests.get(url, headers=headers, timeout=10)
        resp.raise_for_status()
        df = pd.read_csv(io.StringIO(resp.text))
        col = "SYMBOL" if "SYMBOL" in df.columns else df.columns[0]
        syms = (
            df[col]
            .dropna()
            .astype(str)
            .str.strip()
            .unique()
            .tolist()
        )
        syms = [s for s in syms if s.isalnum() and len(s) <= 15]
        if len(syms) >= 50:
            return sorted(syms[:250]), "NSE live CSV"
    except Exception:
        pass
    return FALLBACK_SYMBOLS, "Fallback list (NSE blocked/timeout)"


def _to_ist_df(raw: pd.DataFrame) -> pd.DataFrame:
    if raw is None or raw.empty:
        return pd.DataFrame()
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    df = raw.copy()
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC").tz_convert(IST)
    else:
        df.index = df.index.tz_convert(IST)
    return df[["Open", "High", "Low", "Close", "Volume"]].dropna()


def score_symbol(symbol: str, min_vol_spike: float) -> dict | None:
    ticker = f"{symbol}.NS"
    try:
        raw = yf.download(
            ticker,
            period="5d",
            interval="5m",
            progress=False,
            auto_adjust=False,
            threads=False,
        )
    except Exception:
        return None

    df = _to_ist_df(raw)
    if len(df) < 30:
        return None

    now_ist = pd.Timestamp.now(tz=IST)
    if (now_ist - df.index[-1]).total_seconds() < 300:
        df = df.iloc[:-1]
    if len(df) < 26:
        return None

    today = df.index[-1].date()
    today_df = df[df.index.date == today]
    if today_df.empty:
        return None

    close = df["Close"]
    ema20 = close.ewm(span=20, adjust=False).mean()
    vol_avg20 = df["Volume"].shift(1).rolling(20).mean()
    rng = (df["High"] - df["Low"]).replace(0, np.nan)
    rng_avg20 = rng.shift(1).rolling(20).mean()
    body = (df["Close"] - df["Open"]).abs()
    body_ratio = (body / rng).fillna(0.0).clip(0.0, 1.0)

    vol_spike = df["Volume"] / vol_avg20.replace(0, np.nan)
    range_exp = rng / rng_avg20.replace(0, np.nan)
    base_score = 0.6 * vol_spike.fillna(0.0) + 0.4 * range_exp.fillna(0.0)
    r_factor = base_score * (1.0 + 0.25 * body_ratio)

    day_open = float(today_df["Open"].iloc[0])
    is_green = df["Close"] > df["Open"]
    is_red = df["Close"] < df["Open"]
    above_ema = (df["Close"] > ema20) & (df["Close"] > day_open)
    below_ema = (df["Close"] < ema20) & (df["Close"] < day_open)

    bull_mask = (df.index.date == today) & above_ema & is_green & (vol_spike >= min_vol_spike)
    bear_mask = (df.index.date == today) & below_ema & is_red & (vol_spike >= min_vol_spike)

    last_idx = df.index[-1]
    last_vol_spike = float(vol_spike.iloc[-1]) if pd.notna(vol_spike.iloc[-1]) else 0.0
    last_rf = float(r_factor.iloc[-1]) if pd.notna(r_factor.iloc[-1]) else 0.0
    ltp = float(df["Close"].iloc[-1])
    chg_pct = ((ltp - day_open) / day_open * 100.0) if day_open else 0.0
    pre_930 = (last_idx.hour == 9 and last_idx.minute < 30)

    if bull_mask.any():
        sig_time = bull_mask[bull_mask].index[0].strftime("%H:%M")
        side = "BULLISH"
    elif bear_mask.any():
        sig_time = bear_mask[bear_mask].index[0].strftime("%H:%M")
        side = "BEARISH"
    else:
        return None

    return {
        "Symbol": symbol,
        "Side": side,
        "Signal": sig_time,
        "R-Factor": round(last_rf, 2),
        "Vol x": round(last_vol_spike, 2),
        "Chg %": round(chg_pct, 2),
        "LTP": round(ltp, 2),
        "Early9:30": "Yes" if pre_930 else "No",
    }


@st.cache_data(ttl=120, show_spinner=False)
def run_scan(symbols: tuple[str, ...], min_vol_spike: float) -> pd.DataFrame:
    rows = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = {pool.submit(score_symbol, s, min_vol_spike): s for s in symbols}
        for fut in as_completed(futures):
            res = fut.result()
            if res:
                rows.append(res)
            time.sleep(0.02)
    if not rows:
        return pd.DataFrame(columns=["Symbol", "Side", "Signal", "R-Factor", "Vol x", "Chg %", "LTP", "Early9:30"])
    out = pd.DataFrame(rows)
    return out.sort_values("R-Factor", ascending=False).reset_index(drop=True)


st.set_page_config(page_title="5m R-Factor Scanner", layout="centered")
st.title("5m R-Factor Scanner")

symbols, source = get_nse_symbols()
st.caption(f"Universe: {source} ({len(symbols)} stocks)")

col1, col2 = st.columns([2, 1])
with col1:
    search = st.text_input("Filter symbol", placeholder="e.g. RELIANCE, TCS").strip().upper()
with col2:
    min_vol = st.number_input("Min Vol x", min_value=1.0, max_value=10.0, value=1.5, step=0.25)

if st.button("Scan Now", type="primary", use_container_width=True):
    st.cache_data.clear()

with st.spinner("Scanning 5m candles..."):
    df = run_scan(tuple(symbols), float(min_vol))

if search and not df.empty:
    df = df[df["Symbol"].str.contains(search, na=False)]

bull_df = df[df["Side"] == "BULLISH"].drop(columns=["Side"]) if not df.empty else pd.DataFrame()
bear_df = df[df["Side"] == "BEARISH"].drop(columns=["Side"]) if not df.empty else pd.DataFrame()

st.subheader(f"Bullish ({len(bull_df)})")
st.dataframe(bull_df, hide_index=True, use_container_width=True)

st.subheader(f"Bearish ({len(bear_df)})")
st.dataframe(bear_df, hide_index=True, use_container_width=True)
