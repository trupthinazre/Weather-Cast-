import numpy as np
import pandas as pd
import joblib
import streamlit as st
import tensorflow as tf
import matplotlib.pyplot as plt
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

st.set_page_config(page_title="WeatherCastDL", page_icon="🌦️", layout="wide")

WINDOW_SIZE = 24
TARGET_COL = "T (degC)"


# ---------- Loaders ----------
@st.cache_resource
def load_assets():
    m1 = tf.keras.models.load_model("weathercast_lstm_1h.keras")
    m24 = tf.keras.models.load_model("weathercast_lstm_24h.keras")
    scaler = joblib.load("weathercast_scaler.pkl")
    return m1, m24, scaler


@st.cache_data
def load_data():
    return pd.read_csv("weathercast_features.csv", index_col=0, parse_dates=True)


model_1h, model_24h, scaler = load_assets()
data = load_data()

n = len(data)
test_df = data[int(n * 0.9):]
feature_names = list(data.columns)
target_idx = feature_names.index(TARGET_COL)
t_min = scaler.data_min_[target_idx]
t_range = scaler.data_range_[target_idx]


def to_celsius(x):
    return np.asarray(x) * t_range + t_min


@st.cache_data(show_spinner=False)
def predict_whole_test_set(_m1, _m24, _scaler, _test_df):
    """Run both models over every valid window of the test set (cached)."""
    S = _scaler.transform(_test_df)
    N, F = S.shape
    W = WINDOW_SIZE
    windows = sliding_window_view(S, (W, F))[:, 0]          # (N-W+1, W, F)

    # 1h task
    X1 = windows[: N - W]
    p1 = to_celsius(_m1.predict(X1, batch_size=512, verbose=0).flatten())
    df1 = pd.DataFrame({
        "actual": to_celsius(S[W:, target_idx]),
        "lstm": p1,
        "baseline": to_celsius(X1[:, -1, target_idx]),
    }, index=_test_df.index[W:])

    # 24h task
    X24 = windows[: N - W - 23]
    p24 = to_celsius(_m24.predict(X24, batch_size=512, verbose=0).flatten())
    df24 = pd.DataFrame({
        "actual": to_celsius(S[W + 23:, target_idx]),
        "lstm": p24,
        "baseline": to_celsius(X24[:, -1, target_idx]),
    }, index=_test_df.index[W + 23:])
    return df1, df24


def metric_row(df):
    return {
        "RMSE": np.sqrt(mean_squared_error(df["actual"], df["lstm"])),
        "MAE": mean_absolute_error(df["actual"], df["lstm"]),
        "R²": r2_score(df["actual"], df["lstm"]),
    }


# ---------- Session state (so the Random button can set the widgets) ----------
first_valid = test_df.index[WINDOW_SIZE - 1]
last_valid = test_df.index[-25]

if "picked_date" not in st.session_state:
    st.session_state.picked_date = (first_valid + pd.Timedelta(days=1)).date()
if "picked_hour" not in st.session_state:
    st.session_state.picked_hour = 12


def pick_random():
    p = np.random.randint(WINDOW_SIZE - 1, len(test_df) - 25)
    t = test_df.index[p]
    st.session_state.picked_date = t.date()
    st.session_state.picked_hour = int(t.hour)


# ---------- Sidebar ----------
with st.sidebar:
    st.header("⚙️ Settings")
    unit = st.radio("Temperature unit", ["°C", "°F"], horizontal=True)
    st.divider()
    st.header("About")
    st.write(
        "**WeatherCastDL** forecasts temperature with LSTM networks trained on the "
        "Jena Climate dataset (2009-2016)."
    )
    st.markdown(
        """
**Pipeline**
1. Clean and resample to hourly
2. Wind vectors + time sine/cosine features
3. Chronological 70/20/10 split
4. Scaler fit on train only
5. 24-hour window → LSTM(64) → LSTM(32) → Dense(1)
"""
    )
    st.caption("All results here use the test set, which the models never saw.")


def conv(c):
    """Celsius -> chosen unit (absolute temperatures)."""
    return np.asarray(c) * 9 / 5 + 32 if unit == "°F" else np.asarray(c)


def conv_delta(d):
    """Celsius difference -> chosen unit (differences only scale)."""
    return np.asarray(d) * 9 / 5 if unit == "°F" else np.asarray(d)


# ---------- Header ----------
st.title("🌦️ WeatherCastDL")
st.caption("Temperature forecasting with LSTM, Jena Climate dataset")

tab_forecast, tab_perf, tab_explore = st.tabs(
    ["🔮 Forecast", "📊 Model performance", "🔍 Data explorer"]
)

# =====================================================================
# TAB 1: FORECAST
# =====================================================================
with tab_forecast:
    st.write(f"Test period: **{test_df.index.min()}** to **{test_df.index.max()}**")

    col1, col2, col3 = st.columns([2, 2, 1])
    with col1:
        picked_date = st.date_input(
            "Date",
            min_value=first_valid.date(),
            max_value=last_valid.date(),
            key="picked_date",
        )
    with col2:
        picked_hour = st.slider("Hour of day", 0, 23, key="picked_hour")
    with col3:
        st.write("")
        st.write("")
        st.button("🎲 Random moment", on_click=pick_random)

    requested = pd.Timestamp(picked_date) + pd.Timedelta(hours=picked_hour)
    pos = test_df.index.get_indexer([requested], method="nearest")[0]
    pos = min(max(pos, WINDOW_SIZE - 1), len(test_df) - 25)   # keep inside valid range
    ts = test_df.index[pos]
    st.caption(f"Using data point: **{ts}**")

    # Build window and predict
    window_df = test_df.iloc[pos - WINDOW_SIZE + 1: pos + 1]
    X = scaler.transform(window_df)[np.newaxis, :, :]

    pred_1h = float(to_celsius(model_1h.predict(X, verbose=0)[0, 0]))
    pred_24h = float(to_celsius(model_24h.predict(X, verbose=0)[0, 0]))

    current = float(window_df[TARGET_COL].iloc[-1])
    actual_1h = float(test_df[TARGET_COL].iloc[pos + 1])
    actual_24h = float(test_df[TARGET_COL].iloc[pos + 24])

    # Metric cards
    m0, m1c, m2c = st.columns(3)
    with m0:
        st.metric("Now", f"{conv(current):.1f} {unit}")
        st.caption(f"{ts}")
    with m1c:
        st.metric(
            "1 hour ahead (LSTM)",
            f"{conv(pred_1h):.1f} {unit}",
            delta=f"{conv_delta(pred_1h - actual_1h):+.2f} {unit} vs actual",
            delta_color="off",
        )
        st.caption(f"Actual: {conv(actual_1h):.1f} {unit} | Baseline: {conv(current):.1f} {unit}")
    with m2c:
        st.metric(
            "24 hours ahead (LSTM)",
            f"{conv(pred_24h):.1f} {unit}",
            delta=f"{conv_delta(pred_24h - actual_24h):+.2f} {unit} vs actual",
            delta_color="off",
        )
        st.caption(f"Actual: {conv(actual_24h):.1f} {unit} | Baseline: {conv(current):.1f} {unit}")

    # Verdict: who was closer, LSTM or baseline?
    err_l24 = abs(pred_24h - actual_24h)
    err_b24 = abs(current - actual_24h)
    if err_l24 < err_b24:
        st.success(
            f"For the 24h forecast the LSTM was closer than the 'same as now' baseline "
            f"({conv_delta(err_l24):.2f} vs {conv_delta(err_b24):.2f} {unit} error)."
        )
    else:
        st.info(
            f"For the 24h forecast the baseline was closer this time "
            f"({conv_delta(err_b24):.2f} vs {conv_delta(err_l24):.2f} {unit} error). "
            f"Single moments vary; the Performance tab shows the average."
        )

    # Chart
    hours_axis = np.arange(-(WINDOW_SIZE - 1), 25)
    full_actual = conv(test_df[TARGET_COL].iloc[pos - WINDOW_SIZE + 1: pos + 25].values)

    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.axvspan(-(WINDOW_SIZE - 1), 0, color="tab:blue", alpha=0.08, label="Model input window")
    ax.plot(hours_axis, full_actual, color="black", linewidth=2, label="Actual temperature")
    ax.scatter([1], [conv(pred_1h)], color="tab:orange", s=90, zorder=5, label="LSTM 1h")
    ax.scatter([24], [conv(pred_24h)], color="tab:red", s=90, marker="D", zorder=5, label="LSTM 24h")
    ax.scatter([1, 24], [conv(current)] * 2, facecolors="none", edgecolors="gray",
               s=90, zorder=4, label="Baseline")
    ax.axvline(0, color="gray", linestyle="--", linewidth=1)
    ax.set_xlabel("Hours relative to selected moment")
    ax.set_ylabel(f"Temperature ({unit})")
    ax.set_title("Input window, actual values, and forecasts")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=8)
    st.pyplot(fig)
    plt.close(fig)

    # Download + input data
    summary = pd.DataFrame({
        "selected_time": [ts],
        "current_C": [current],
        "pred_1h_C": [pred_1h], "actual_1h_C": [actual_1h],
        "pred_24h_C": [pred_24h], "actual_24h_C": [actual_24h],
    })
    st.download_button("⬇️ Download this forecast (CSV)",
                       summary.to_csv(index=False), "forecast.csv", "text/csv")
    with st.expander("Show the 24-hour input data (what the model sees)"):
        st.dataframe(window_df.round(2))

# =====================================================================
# TAB 2: MODEL PERFORMANCE
# =====================================================================
with tab_perf:
    with st.spinner("Running both models on the whole test set (first time only)..."):
        df1, df24 = predict_whole_test_set(model_1h, model_24h, scaler, test_df)

    st.subheader("Test-set metrics")
    rows = {
        "LSTM 1h": metric_row(df1),
        "Baseline 1h": metric_row(df1.assign(lstm=df1["baseline"])),
        "LSTM 24h": metric_row(df24),
        "Baseline 24h": metric_row(df24.assign(lstm=df24["baseline"])),
    }
    res = pd.DataFrame(rows).T
    st.dataframe(res.round(3), use_container_width=True)

    imp1 = (1 - res.loc["LSTM 1h", "RMSE"] / res.loc["Baseline 1h", "RMSE"]) * 100
    imp24 = (1 - res.loc["LSTM 24h", "RMSE"] / res.loc["Baseline 24h", "RMSE"]) * 100
    a, b = st.columns(2)
    a.metric("1h: RMSE reduction vs baseline", f"{imp1:.1f}%")
    b.metric("24h: RMSE reduction vs baseline", f"{imp24:.1f}%")

    # RMSE bar chart
    fig, ax = plt.subplots(figsize=(8, 3.8))
    bars = ax.bar(res.index, res["RMSE"],
                  color=["tab:blue", "lightgray", "tab:red", "lightgray"], edgecolor="black")
    for bar in bars:
        ax.annotate(f"{bar.get_height():.2f}", (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    ha="center", va="bottom")
    ax.set_ylabel("RMSE (°C)")
    ax.set_title("Test RMSE by model and horizon")
    ax.grid(True, axis="y", alpha=0.3)
    st.pyplot(fig)
    plt.close(fig)

    st.divider()
    st.subheader("Explore errors")
    task = st.radio("Task", ["24h ahead", "1h ahead"], horizontal=True)
    df = df24 if task == "24h ahead" else df1
    err = df["lstm"] - df["actual"]

    c1, c2 = st.columns(2)
    with c1:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.scatter(df["actual"], df["lstm"], alpha=0.15, s=5)
        lims = [df["actual"].min(), df["actual"].max()]
        ax.plot(lims, lims, "r-")
        ax.set_xlabel("Actual (°C)")
        ax.set_ylabel("Predicted (°C)")
        ax.set_title("Predicted vs actual")
        ax.grid(True, alpha=0.3)
        st.pyplot(fig)
        plt.close(fig)
    with c2:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.hist(err, bins=50, edgecolor="black")
        ax.axvline(0, color="r")
        ax.set_xlabel("Error (°C)")
        ax.set_title(f"Error distribution (mean {err.mean():+.2f} °C)")
        ax.grid(True, alpha=0.3)
        st.pyplot(fig)
        plt.close(fig)

    c3, c4 = st.columns(2)
    abs_err = err.abs()
    with c3:
        by_hour = abs_err.groupby(abs_err.index.hour).mean()
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.bar(by_hour.index, by_hour.values, edgecolor="black")
        ax.set_xlabel("Hour of day (target time)")
        ax.set_ylabel("Mean absolute error (°C)")
        ax.set_title("Error by hour of day")
        ax.grid(True, axis="y", alpha=0.3)
        st.pyplot(fig)
        plt.close(fig)
    with c4:
        by_month = abs_err.groupby(abs_err.index.month).mean()
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.bar(by_month.index, by_month.values, edgecolor="black", color="tab:green")
        ax.set_xlabel("Month")
        ax.set_ylabel("Mean absolute error (°C)")
        ax.set_title("Error by month")
        ax.grid(True, axis="y", alpha=0.3)
        st.pyplot(fig)
        plt.close(fig)

    st.subheader("Forecast vs actual over a date range")
    d1, d2 = st.columns(2)
    start = d1.date_input("From", value=df.index.min().date() + pd.Timedelta(days=1),
                          min_value=df.index.min().date(), max_value=df.index.max().date(),
                          key="range_from")
    days = d2.slider("Days to show", 1, 14, 7)
    seg = df.loc[pd.Timestamp(start): pd.Timestamp(start) + pd.Timedelta(days=days)]
    if len(seg) > 0:
        fig, ax = plt.subplots(figsize=(12, 4))
        ax.plot(seg.index, conv(seg["actual"]), color="black", linewidth=2, label="Actual")
        ax.plot(seg.index, conv(seg["lstm"]), "--", color="tab:red", label="LSTM")
        ax.plot(seg.index, conv(seg["baseline"]), color="gray", alpha=0.5, label="Baseline")
        ax.set_ylabel(f"Temperature ({unit})")
        ax.legend()
        ax.grid(True, alpha=0.3)
        st.pyplot(fig)
        plt.close(fig)

    st.download_button("⬇️ Download all test predictions (CSV)",
                       df.to_csv(), f"test_predictions_{task.split()[0]}.csv", "text/csv")

# =====================================================================
# TAB 3: DATA EXPLORER
# =====================================================================
with tab_explore:
    st.subheader("Explore the input features")
    feat = st.selectbox("Feature", feature_names, index=0)
    smooth = st.checkbox("Show 24-hour rolling average", value=True)

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(test_df.index, test_df[feat], linewidth=0.6, alpha=0.7, label=feat)
    if smooth:
        ax.plot(test_df.index, test_df[feat].rolling(24).mean(), color="red", linewidth=1.5,
                label="24h average")
    ax.set_title(f"{feat} over the test period")
    ax.legend()
    ax.grid(True, alpha=0.3)
    st.pyplot(fig)
    plt.close(fig)

    st.write("Summary statistics (test period)")
    st.dataframe(test_df.describe().T.round(3), use_container_width=True)

    st.write("Correlation with temperature")
    corr = test_df.corr()[TARGET_COL].drop(TARGET_COL).sort_values()
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(corr.index, corr.values, edgecolor="black")
    ax.set_xlabel("Correlation with T (degC)")
    ax.grid(True, axis="x", alpha=0.3)
    st.pyplot(fig)
    plt.close(fig)