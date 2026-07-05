"""
Stock Technical Analysis App
=============================
אפליקציית Streamlit שמושכת נתוני מניה (yfinance), מחשבת RSI ו-MACD,
ומייצרת איתות מסחר (קנייה/מכירה/ניטרלי/אזהרת פריצת שווא).

הרצה:
    pip install streamlit yfinance pandas numpy plotly
    streamlit run stock_analyzer_app.py
"""

import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from plotly.subplots import make_subplots
import plotly.graph_objects as go


# ----------------------------------------------------------------------
# פונקציות עזר - אינדיקטורים
# ----------------------------------------------------------------------

def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """חישוב RSI סטנדרטי (Wilder's smoothing)."""
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()

    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))
    rsi = rsi.where(avg_loss != 0, 100.0)  # אם אין הפסדים בכלל -> RSI=100
    return rsi


def compute_macd(series: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
    """חישוב MACD, קו סיגנל והיסטוגרמה."""
    ema_fast = series.ewm(span=fast, adjust=False).mean()
    ema_slow = series.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    histogram = macd_line - signal_line
    return macd_line, signal_line, histogram


# ----------------------------------------------------------------------
# משיכת נתונים
# ----------------------------------------------------------------------

@st.cache_data(ttl=900)
def load_data(ticker: str) -> pd.DataFrame:
    df = yf.download(ticker, period="6mo", interval="1d", progress=False, auto_adjust=True)
    if df.empty:
        return df

    # אם yfinance מחזיר MultiIndex בעמודות (קורה לפעמים) - נשטח
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df.dropna(subset=["Close"])
    return df


# ----------------------------------------------------------------------
# לוגיקת האיתותים
# ----------------------------------------------------------------------

def analyze_signals(df: pd.DataFrame, lookback: int = 20):
    """
    מחזיר dict עם:
      - signal: 'BUY' / 'SELL' / 'NEUTRAL' / 'FALSE_BREAKOUT_UP' / 'FALSE_BREAKOUT_DOWN'
      - reasons: רשימת הסברים
    מבוסס על שני הימים האחרונים (הנוכחי מול הקודם) כדי לתפוס "חציה"/"הצטלבות".
    """
    reasons = []
    signal = "NEUTRAL"

    last = df.iloc[-1]
    prev = df.iloc[-2]

    rsi_now, rsi_prev = last["RSI"], prev["RSI"]
    macd_now, macd_prev = last["MACD"], prev["MACD"]
    sig_now, sig_prev = last["MACD_signal"], prev["MACD_signal"]

    # --- תנאי בסיס: RSI חוצה 30 כלפי מעלה / 70 כלפי מטה ---
    rsi_cross_up_30 = (rsi_prev < 30) and (rsi_now >= 30)
    rsi_cross_down_70 = (rsi_prev > 70) and (rsi_now <= 70)

    # --- הצטלבות MACD ---
    macd_bullish_cross = (macd_prev <= sig_prev) and (macd_now > sig_now)
    macd_bearish_cross = (macd_prev >= sig_prev) and (macd_now < sig_now)

    # --- זיהוי פריצות שווא (20 יום) ---
    window = df.iloc[-(lookback + 1):-1]  # 20 הימים שלפני הנר האחרון
    high_20 = window["High"].max()
    low_20 = window["Low"].min()

    close_now = last["Close"]
    high_now = last["High"]
    low_now = last["Low"]

    false_breakout_up = (
        high_now > high_20          # פרץ שיא תוך-יומי
        and close_now < high_20     # אבל נסגר בחזרה מתחת לשיא הקודם
        and rsi_now > 65            # RSI קיצוני/חלש - חוסר תמיכה בפריצה
    )

    false_breakout_down = (
        low_now < low_20             # שבר שפל תוך-יומי
        and close_now > low_20       # אבל נסגר בחזרה מעל השפל הקודם
        and rsi_now < 35              # RSI קיצוני/חלש
    )

    # --- קביעת האיתות הסופי (סדר עדיפות: פריצת שווא > קנייה/מכירה > ניטרלי) ---
    if false_breakout_up:
        signal = "FALSE_BREAKOUT_UP"
        reasons.append(
            f"המחיר פרץ שיא 20 יום ({high_20:.2f}) אך נסגר בחזרה מתחתיו "
            f"({close_now:.2f}) בצירוף RSI גבוה ({rsi_now:.1f}) - חשד למלכודת שוורים."
        )
    elif false_breakout_down:
        signal = "FALSE_BREAKOUT_DOWN"
        reasons.append(
            f"המחיר שבר שפל 20 יום ({low_20:.2f}) אך נסגר בחזרה מעליו "
            f"({close_now:.2f}) בצירוף RSI נמוך ({rsi_now:.1f}) - חשד למלכודת דובים."
        )
    else:
        if rsi_cross_up_30 or macd_bullish_cross:
            signal = "BUY"
            if rsi_cross_up_30:
                reasons.append(f"RSI חצה חזרה מעל 30 ({rsi_prev:.1f} -> {rsi_now:.1f}).")
            if macd_bullish_cross:
                reasons.append("הצטלבות שורית ב-MACD (הקו חצה את קו הסיגנל כלפי מעלה).")
        elif rsi_cross_down_70 or macd_bearish_cross:
            signal = "SELL"
            if rsi_cross_down_70:
                reasons.append(f"RSI חצה מטה מתחת ל-70 ({rsi_prev:.1f} -> {rsi_now:.1f}).")
            if macd_bearish_cross:
                reasons.append("הצטלבות דובית ב-MACD (הקו חצה את קו הסיגנל כלפי מטה).")
        else:
            reasons.append("לא זוהה תנאי חציה/הצטלבות מובהק בנר האחרון.")

    return {
        "signal": signal,
        "reasons": reasons,
        "rsi_now": rsi_now,
        "macd_now": macd_now,
        "macd_signal_now": sig_now,
        "close_now": close_now,
    }


# ----------------------------------------------------------------------
# ממשק משתמש
# ----------------------------------------------------------------------

st.set_page_config(page_title="Stock Signal Analyzer", layout="wide")
st.title("📈 מנתח איתותי מסחר טכני")
st.caption("RSI + MACD + זיהוי פריצות שווא | מבוסס נתוני yfinance")

ticker_input = st.text_input("הזן טיקר מניה (למשל AAPL, MSFT, TSLA):", value="AAPL").strip().upper()

if st.button("נתח מניה", type="primary") or ticker_input:
    if not ticker_input:
        st.warning("אנא הזן טיקר.")
        st.stop()

    with st.spinner(f"טוען נתונים עבור {ticker_input}..."):
        data = load_data(ticker_input)

    if data.empty or len(data) < 35:
        st.error(
            "לא נמצאו מספיק נתונים עבור הטיקר הזה. "
            "ודא שהטיקר תקין (ולפחות 35 ימי מסחר של היסטוריה זמינה)."
        )
        st.stop()

    # חישוב אינדיקטורים
    data["RSI"] = compute_rsi(data["Close"], 14)
    data["MACD"], data["MACD_signal"], data["MACD_hist"] = compute_macd(data["Close"])
    data = data.dropna(subset=["RSI", "MACD", "MACD_signal"])

    if len(data) < 21:
        st.error("אין מספיק נתונים אחרי חישוב האינדיקטורים (נדרשים לפחות 20 ימים).")
        st.stop()

    result = analyze_signals(data, lookback=20)

    # --- תצוגת האיתות ---
    signal = result["signal"]
    style_map = {
        "BUY": ("🟢 קנייה", "success"),
        "SELL": ("🔴 מכירה", "error"),
        "NEUTRAL": ("⚪ ניטרלי", "info"),
        "FALSE_BREAKOUT_UP": ("⚠️ אזהרת פריצת שווא (כלפי מעלה)", "warning"),
        "FALSE_BREAKOUT_DOWN": ("⚠️ אזהרת פריצת שווא (כלפי מטה)", "warning"),
    }
    label, box_type = style_map[signal]

    col1, col2, col3 = st.columns(3)
    col1.metric("מחיר נוכחי", f"${result['close_now']:.2f}")
    col2.metric("RSI (14)", f"{result['rsi_now']:.1f}")
    col3.metric("MACD / Signal", f"{result['macd_now']:.3f} / {result['macd_signal_now']:.3f}")

    getattr(st, box_type)(f"### {label}")
    for reason in result["reasons"]:
        st.write(f"- {reason}")

    # --- גרפים ---
    fig = make_subplots(
        rows=3, cols=1, shared_xaxes=True,
        row_heights=[0.5, 0.25, 0.25],
        vertical_spacing=0.04,
        subplot_titles=(f"{ticker_input} - מחיר", "RSI (14)", "MACD"),
    )

    # גרף מחיר (נרות)
    fig.add_trace(
        go.Candlestick(
            x=data.index, open=data["Open"], high=data["High"],
            low=data["Low"], close=data["Close"], name="מחיר",
        ),
        row=1, col=1,
    )

    # גרף RSI
    fig.add_trace(go.Scatter(x=data.index, y=data["RSI"], name="RSI", line=dict(color="purple")), row=2, col=1)
    fig.add_hline(y=70, line_dash="dash", line_color="red", row=2, col=1)
    fig.add_hline(y=30, line_dash="dash", line_color="green", row=2, col=1)

    # גרף MACD
    fig.add_trace(go.Scatter(x=data.index, y=data["MACD"], name="MACD", line=dict(color="blue")), row=3, col=1)
    fig.add_trace(go.Scatter(x=data.index, y=data["MACD_signal"], name="Signal", line=dict(color="orange")), row=3, col=1)
    fig.add_trace(go.Bar(x=data.index, y=data["MACD_hist"], name="Histogram", marker_color="gray"), row=3, col=1)

    fig.update_layout(height=800, xaxis_rangeslider_visible=False, showlegend=True)

    st.plotly_chart(fig, use_container_width=True)

    with st.expander("צפייה בנתונים הגולמיים (20 ימים אחרונים)"):
        st.dataframe(data[["Close", "RSI", "MACD", "MACD_signal", "MACD_hist"]].tail(20))

st.divider()
st.caption(
    "⚠️ כלי זה מיועד למטרות לימוד וניתוח טכני בלבד ואינו מהווה ייעוץ השקעות. "
    "יש לבצע בדיקה עצמאית לפני כל החלטת מסחר."
)
