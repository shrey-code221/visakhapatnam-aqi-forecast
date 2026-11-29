import os
import json
import urllib.request
from datetime import date

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

HERE = os.path.dirname(os.path.abspath(__file__))
AQI_CSV = os.path.join(HERE, "station_daily_2017_2026.csv")
WX_CSV = os.path.join(HERE, "visakhapatnam_weather_daily.csv")
LAT, LON = 17.68, 83.20

FEATURES = ["aqi", "lag1", "lag2", "lag7", "roll7", "change_today", "month_sin", "month_cos",
            "rain_today", "rain_7d", "temp_today", "temp_max_today",
            "wind_mean", "wind_max", "wind_u", "wind_v", "rh_mean"]

CATEGORIES = [(50, "Good"), (100, "Satisfactory"), (200, "Moderate"),
              (300, "Poor"), (400, "Very poor"), (500, "Severe")]

def category(aqi):
    for upper, name in CATEGORIES:
        if aqi <= upper:
            return name
    return "Severe"

@st.cache_data
def load_daily():
    raw = pd.read_csv(AQI_CSV, parse_dates=["date"]).set_index("date")["aqi"]
    raw = raw.loc[:raw.last_valid_index()]
    return raw, raw.ffill()

@st.cache_data
def load_weather():
    return pd.read_csv(WX_CSV, parse_dates=["date"]).set_index("date")

def hourly_to_daily(h):
    """h columns: time, temp, rain, wind, wdir, rh (local time). Returns daily weather."""
    rad = np.deg2rad(h["wdir"])
    h = h.assign(u=-h["wind"] * np.sin(rad), v=-h["wind"] * np.cos(rad), day=h["time"].dt.normalize())
    return h.groupby("day").agg(temp_mean=("temp", "mean"), temp_max=("temp", "max"),
                                rain_sum=("rain", "sum"), wind_mean=("wind", "mean"),
                                wind_max=("wind", "max"), wind_u=("u", "mean"),
                                wind_v=("v", "mean"), rh_mean=("rh", "mean"))

@st.cache_data(ttl=3600)
def fetch_forecast_weather():
    """Daily weather forecast for the next ~16 days. Returns None if it can't be fetched."""
    url = (f"https://api.open-meteo.com/v1/forecast?latitude={LAT}&longitude={LON}"
           "&hourly=temperature_2m,rain,wind_speed_10m,wind_direction_10m,relative_humidity_2m"
           "&timezone=Asia%2FKolkata&forecast_days=16")
    try:
        with urllib.request.urlopen(url, timeout=10) as r:
            data = json.loads(r.read().decode())
        h = pd.DataFrame(data["hourly"]).rename(columns={
            "temperature_2m": "temp", "rain": "rain", "wind_speed_10m": "wind",
            "wind_direction_10m": "wdir", "relative_humidity_2m": "rh"})
        h["time"] = pd.to_datetime(h["time"])
        daily = hourly_to_daily(h)
        daily.index = pd.to_datetime(daily.index)
        return daily
    except Exception:
        return None

def weather_table(wx_obs, end):
    """Observed weather up to its last date, then the forecast, then seasonal averages."""
    idx = pd.date_range(wx_obs.index.min(), end)
    out = wx_obs.reindex(idx)
    fc = fetch_forecast_weather()
    if fc is not None:
        out = out.fillna(fc.reindex(idx))
    past = wx_obs.loc["2017":"2025"]
    clim = past.groupby(past.index.month).mean()
    out = out.fillna(clim.reindex(idx.month).set_axis(idx))
    return out

def make_features(s, wx):
    w = wx.reindex(s.index)
    f = pd.DataFrame(index=s.index)
    f["aqi"] = s
    f["lag1"] = s.shift(1)
    f["lag2"] = s.shift(2)
    f["lag7"] = s.shift(7)
    f["roll7"] = s.shift(1).rolling(7, min_periods=5).mean()
    f["change_today"] = s - s.shift(1)
    f["month_sin"] = np.sin(2 * np.pi * s.index.month / 12)
    f["month_cos"] = np.cos(2 * np.pi * s.index.month / 12)
    f["rain_today"] = w["rain_sum"]
    f["rain_7d"] = w["rain_sum"].rolling(7, min_periods=5).sum()
    f["temp_today"] = w["temp_mean"]
    f["temp_max_today"] = w["temp_max"]
    f["wind_mean"] = w["wind_mean"]
    f["wind_max"] = w["wind_max"]
    f["wind_u"] = w["wind_u"]
    f["wind_v"] = w["wind_v"]
    f["rh_mean"] = w["rh_mean"]
    return f

COMPASS = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]

def wind_from(u, v):
    deg = (np.degrees(np.arctan2(-u, -v)) + 360) % 360
    return COMPASS[int((deg + 22.5) // 45) % 8]

def info_card(icon, label, value, sub, accent):
    return f"""
<div class="wx-card" style="--accent:{accent}">
  <div class="wx-icon">{icon}</div>
  <div class="wx-label">{label}</div>
  <div class="wx-value">{value}</div>
  <div class="wx-sub">{sub}</div>
</div>"""

def fit_linear(X, y):
    A = np.column_stack([np.ones(len(X)), X.values.astype(float)])
    coef, *_ = np.linalg.lstsq(A, y.values.astype(float), rcond=None)
    return coef

def predict_linear(coef, X):
    A = np.column_stack([np.ones(len(X)), X.values.astype(float)])
    return A @ coef

def forecast_for_date(raw, s, wx_obs, target):
    """Past dates: one-day-ahead forecast trained only on data known by the day before.
    Future dates: the one-day model is rolled forward day by day."""
    last = raw.last_valid_index()
    wx = weather_table(wx_obs, max(target, last))
    feats = make_features(s, wx)
    data = feats.assign(y=s.shift(-1) - s).dropna(subset=FEATURES + ["y"])

    if target <= last:
        origin = target - pd.Timedelta(days=1)
        if origin not in feats.index or feats.loc[origin, FEATURES].isna().any():
            return None
        train = data[data.index <= origin - pd.Timedelta(days=1)]
        coef = fit_linear(train[FEATURES], train["y"])
        today = s.loc[origin]
        pred = max(0.0, today + predict_linear(coef, feats.loc[[origin], FEATURES])[0])
        return {"future": False, "pred": pred, "baseline": today, "actual": raw.get(target, np.nan),
                "origin": origin, "h": 1, "wx": wx.loc[target].to_dict()}

    coef = fit_linear(data[FEATURES], data["y"])
    ext = s.copy()
    for _ in range((target - last).days):
        f = make_features(ext, wx).iloc[[-1]]
        nxt = ext.index[-1] + pd.Timedelta(days=1)
        ext.loc[nxt] = max(0.0, ext.iloc[-1] + predict_linear(coef, f[FEATURES])[0])

    fc = fetch_forecast_weather()
    if target <= wx_obs.index.max():
        source = "observed weather"
    elif fc is not None and target <= fc.index.max():
        source = "weather forecast"
    else:
        source = "seasonal average weather"
    return {"future": True, "pred": ext.iloc[-1], "baseline": s.loc[last],
            "origin": last, "h": (target - last).days, "source": source,
            "wx": wx.loc[target].to_dict()}

# ---------- Page setup and styling ----------
st.set_page_config(page_title="Visakhapatnam AQI Forecast", layout="wide")

st.markdown("""
<style>
header[data-testid="stHeader"] { display: none; }

.stApp {
  background-color: #0b0914;
  background-image:
    radial-gradient(circle at 12% 18%, rgba(168, 85, 247, 0.35) 0, transparent 38%),
    radial-gradient(circle at 88% 12%, rgba(34, 197, 94, 0.28) 0, transparent 40%),
    radial-gradient(circle at 70% 85%, rgba(168, 85, 247, 0.22) 0, transparent 42%),
    radial-gradient(circle at 15% 90%, rgba(34, 197, 94, 0.2) 0, transparent 40%),
    url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' width='1600' height='1200' viewBox='0 0 1600 1200' fill='none'><g stroke-linecap='round' stroke-width='2'><path d='M-50 220 C 300 80, 520 380, 820 210 S 1300 40, 1650 260' stroke='rgba(168,85,247,0.45)'/><path d='M-50 300 C 280 160, 560 460, 860 290 S 1320 130, 1650 340' stroke='rgba(168,85,247,0.25)'/><path d='M-50 950 C 300 800, 600 1080, 900 900 S 1300 760, 1650 980' stroke='rgba(34,197,94,0.42)'/><path d='M-50 1030 C 330 880, 620 1160, 930 980 S 1330 840, 1650 1060' stroke='rgba(34,197,94,0.2)'/><path d='M1650 600 C 1380 520, 1250 760, 1000 640 S 700 520, 380 700' stroke='rgba(168,85,247,0.3)'/><path d='M1650 680 C 1400 600, 1260 840, 1010 720 S 710 600, 390 780' stroke='rgba(34,197,94,0.25)'/></g></svg>");
  background-size: cover;
  background-attachment: fixed;
}
/* No backdrop-filter or transform here: those would stop the fixed title from staying at the top */
.block-container {
  background: rgba(18, 14, 32, 0.78);
  border: 1px solid rgba(168, 85, 247, 0.18);
  border-radius: 18px;
  padding: 0 2.5rem 2rem 2.5rem;
  margin-top: 1rem;
  box-shadow: 0 8px 40px rgba(0, 0, 0, 0.45);
}

/* Spacer that holds the hero's place in the page flow */
.title-slot { height: 62vh; }

/* Title: fixed to the top of the window. Bar by default; the script adds
   .hero at the top of the page so it starts large, then it shrinks into the bar. */
.title-box {
  position: fixed; top: 3.5rem; left: 0; right: 0; height: 3.6rem; z-index: 1000;
  display: flex; flex-direction: column; justify-content: center; align-items: center;
  text-align: center; overflow: hidden;
  background: rgba(11, 9, 20, 0.94);
  border-bottom: 1px solid rgba(168, 85, 247, 0.35);
  box-shadow: 0 4px 18px rgba(0, 0, 0, 0.4);
  transition: top 0.45s ease, height 0.45s ease, background 0.45s ease, box-shadow 0.45s ease;
}
.title-text {
  font-size: 1.25rem; font-weight: 800; line-height: 1.05;
  background: linear-gradient(90deg, #c084fc, #4ade80);
  -webkit-background-clip: text; background-clip: text; color: transparent;
  transition: font-size 0.45s ease;
}
.title-sub {
  font-size: 1.15rem; color: #c9c4d6; margin-top: 0; max-width: 640px;
  opacity: 0; max-height: 0; overflow: hidden;
  transition: opacity 0.3s ease, max-height 0.45s ease;
}
.title-hint {
  margin-top: 0; color: #c084fc; font-size: 0.9rem;
  opacity: 0; max-height: 0; overflow: hidden;
  transition: opacity 0.3s ease, max-height 0.45s ease, margin 0.45s ease;
}
/* Streamlit wrappers with containment or transforms trap fixed elements inside them,
   so the title would scroll away. Remove those properties from the wrappers. */
div[data-testid="stElementContainer"], div[data-testid="stMarkdownContainer"],
div[data-testid="stVerticalBlock"], div[data-testid="stMain"], div[data-testid="stAppViewContainer"],
section[data-testid="stMain"], .stMain, .main {
  contain: none !important; transform: none !important; filter: none !important;
  backdrop-filter: none !important; perspective: none !important; will-change: auto !important;
}
.title-box.hero {
  top: 3.5rem; height: 62vh; background: transparent; border-bottom: none; box-shadow: none;
}
.title-box.hero .title-text { font-size: clamp(2.6rem, 7vw, 5.5rem); }
.title-box.hero .title-sub { opacity: 1; max-height: 4rem; margin-top: 1rem; }
.title-box.hero .title-hint { opacity: 0.85; max-height: 3rem; margin-top: 2.5rem; }
</style>
""", unsafe_allow_html=True)

# Fixed title that transitions into the header bar as the page scrolls.
st.markdown("""
<div class="title-slot"></div>
<div class="title-box" id="title-box">
<div class="title-text">Visakhapatnam AQI Forecast</div>
<div class="title-sub">Predict daily air quality from ten years of readings, one to three days ahead.</div>
<div class="title-hint">Scroll down to open the forecast</div>
</div>
""", unsafe_allow_html=True)

# Adds the .hero class at the top of the page and removes it once the page scrolls.
components.html("""
<script>
(function () {
  var win = window.parent;
  var doc = win.document;
  function scrolledBy() {
    var y = win.scrollY || 0;
    var sels = ['[data-testid="stMain"]', '[data-testid="stAppViewContainer"]', 'section.main', '.main'];
    for (var i = 0; i < sels.length; i++) {
      var el = doc.querySelector(sels[i]);
      if (el && el.scrollTop > y) y = el.scrollTop;
    }
    return y;
  }
  function update() {
    var boxes = doc.querySelectorAll('.title-box');
    var atTop = scrolledBy() <= 60;
    for (var i = 0; i < boxes.length; i++) {
      boxes[i].classList.toggle('hero', atTop);
    }
  }
  win.__titleUpdate = update;
  if (!win.__titleListening) {
    win.__titleListening = true;
    doc.addEventListener('scroll', function () { win.__titleUpdate(); }, true);
    win.addEventListener('scroll', function () { win.__titleUpdate(); }, true);
  }
  update();
  var n = 0;
  var t = setInterval(function () { win.__titleUpdate(); if (++n > 40) clearInterval(t); }, 250);
})();
</script>
""", height=0)

# ---------- Forecast section ----------
CARD_CSS = """
<style>
.cards-row { display: flex; gap: 1rem; flex-wrap: wrap; margin: 0.5rem 0 1.5rem 0; }
.wx-card {
  flex: 1 1 200px; padding: 1.1rem 1.3rem; border-radius: 16px;
  background: linear-gradient(145deg, rgba(30, 24, 52, 0.92), rgba(14, 11, 26, 0.92));
  border: 1px solid rgba(168, 85, 247, 0.22); border-top: 3px solid var(--accent);
  box-shadow: 0 6px 22px rgba(0, 0, 0, 0.35);
}
.wx-icon { font-size: 1.9rem; line-height: 1; }
.wx-label { font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.08em;
            color: #a9a3bd; margin-top: 0.6rem; }
.wx-value { font-size: 2rem; font-weight: 700; color: #f3eefc; margin-top: 0.15rem; }
.wx-sub { font-size: 0.85rem; color: #c9c4d6; margin-top: 0.2rem; }
</style>
"""
st.markdown(CARD_CSS, unsafe_allow_html=True)

st.write("Choose a date to see its predicted AQI and the weather for that day.")

raw, s = load_daily()
wx_obs = load_weather()

choice = st.date_input(
    "Pick a date",
    value=date(2026, 11, 1),
    min_value=date(2017, 1, 10),
    max_value=date(2030, 12, 31),
    format="DD/MM/YYYY",
)

result = forecast_for_date(raw, s, wx_obs, pd.Timestamp(choice))

if result is None:
    st.warning("Not enough history to forecast this date.")
else:
    pred = result["pred"]
    wx = result["wx"]
    wind_dir = wind_from(wx["wind_u"], wx["wind_v"])

    cards = [
        info_card("🌫️", "Air quality (AQI)", f"{pred:.0f}", category(pred), "#a855f7"),
        info_card("🌡️", "Temperature", f"{wx['temp_mean']:.1f} °C",
                  f"Max {wx['temp_max']:.1f} °C", "#fb923c"),
        info_card("🌧️", "Rain", f"{wx['rain_sum']:.1f} mm",
                  "No rain" if wx["rain_sum"] < 0.1 else "Total for the day", "#38bdf8"),
        info_card("💨", "Wind", f"{wx['wind_mean']:.1f} km/h",
                  f"From {wind_dir} · gusts to {wx['wind_max']:.0f} km/h", "#4ade80"),
    ]
    st.markdown('<div class="cards-row">' + "".join(cards) + "</div>", unsafe_allow_html=True)

    if not result["future"]:
        st.caption(f"Based on data up to {result['origin']:%d %b %Y}, forecasting 1 day ahead, "
                   "using observed weather.")
        col1, col2 = st.columns(2)
        col1.metric("Persistence baseline", f"{result['baseline']:.0f}",
                    help="Assumes the day's AQI equals the previous day's AQI.")
        if pd.notna(result["actual"]):
            col2.metric("Actual AQI", f"{result['actual']:.0f}",
                        delta=f"{pred - result['actual']:+.0f} vs forecast", delta_color="off")
            st.caption(f"Forecast error: {abs(pred - result['actual']):.1f} AQI points.")
        else:
            col2.metric("Actual AQI", "No reading recorded")

st.caption("Uses past AQI and weather (rain, temperature, wind, humidity). Future weather comes from "
           "a forecast for about the next 16 days, then seasonal averages. Forecasts can miss sudden changes.")
