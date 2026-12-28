import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from xgboost import XGBClassifier

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent

st.set_page_config(
    page_title="EV Charging Station Optimizer",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

DATA_PATH = ROOT / "data" / "ev_charging_data.csv"
MODEL_PATH = ROOT / "models" / "charger_failure_model.json"
METRICS_PATH = ROOT / "models" / "model_metrics.json"

# --------------------------------------------------
# CUSTOM STYLING
# --------------------------------------------------

st.markdown("""
<style>
.main {
    background-color: #0e1117;
}
.block-container {
    padding-top: 1.5rem;
}
[data-testid="stMetric"] {
    background-color: #19232f;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #263747;
}
[data-testid="stMetricLabel"] {
    color: #aab7c4;
}
h1, h2, h3 {
    color: #e8f1f8;
}
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# LOAD DATA AND MODEL
# --------------------------------------------------

@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)
    df["start_time"] = pd.to_datetime(df["start_time"])
    return df

@st.cache_resource
def load_model():
    model = XGBClassifier()
    model.load_model(str(MODEL_PATH))
    return model

@st.cache_data
def load_metrics():
    with open(METRICS_PATH, "r") as f:
        return json.load(f)

df = load_data()
model = load_model()
metrics = load_metrics()

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.title("⚡ EV Optimizer")
st.sidebar.caption("Smart Charging Intelligence Platform")

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Overview",
        "Demand Analytics",
        "Predictive Maintenance",
        "Load Optimization",
        "Dataset Explorer"
    ]
)

st.sidebar.divider()
st.sidebar.info(
    "AI-powered electric vehicle charging "
    "station monitoring and optimization."
)

# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.title("⚡ EV Charging Station Optimizer")
st.markdown(
    "### Intelligent Analytics | Predictive Maintenance | Load Management"
)

st.caption(
    "Prototype dashboard using simulated EV charging session data."
)

total_sessions = len(df)
total_stations = df["station_id"].nunique()
failure_count = int(df["failure_next_7_days"].sum())
failure_rate = df["failure_next_7_days"].mean() * 100
avg_energy = df["energy_kwh"].mean()
avg_utilization = df["utilization_rate"].mean() * 100

# --------------------------------------------------
# OVERVIEW
# --------------------------------------------------

if page == "Overview":

    st.subheader("Station Performance Overview")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Charging Sessions", f"{total_sessions:,}")
    c2.metric("Active Stations", total_stations)
    c3.metric("Failure Rate", f"{failure_rate:.1f}%")
    c4.metric("Average Energy", f"{avg_energy:.1f} kWh")

    st.divider()

    left, right = st.columns(2)

    with left:
        st.subheader("Charging Sessions by Charger Type")

        charger_data = (
            df.groupby("charger_type")
            .size()
            .reset_index(name="sessions")
        )

        fig = px.pie(
            charger_data,
            names="charger_type",
            values="sessions",
            hole=0.55,
            title="Charger Distribution"
        )
        st.plotly_chart(fig, use_container_width=True)

    with right:
        st.subheader("Failure Distribution")

        failure_data = (
            df["failure_next_7_days"]
            .value_counts()
            .rename(index={0: "No Predicted Failure", 1: "Failure"})
            .reset_index()
        )
        failure_data.columns = ["Status", "Count"]

        fig = px.bar(
            failure_data,
            x="Status",
            y="Count",
            color="Status",
            title="Observed Failure Labels"
        )
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Charging Energy and Utilization")

    fig = px.scatter(
        df,
        x="energy_kwh",
        y="utilization_rate",
        color="charger_type",
        size="duration_hours",
        hover_data=["station_id"],
        title="Energy Consumption vs Utilization"
    )
    st.plotly_chart(fig, use_container_width=True)

    st.info(
        f"Average charger utilization: {avg_utilization:.1f}%"
    )

# --------------------------------------------------
# DEMAND ANALYTICS
# --------------------------------------------------

elif page == "Demand Analytics":

    st.subheader("Charging Demand Analytics")

    df["hour"] = df["start_time"].dt.hour
    df["date"] = df["start_time"].dt.date

    hourly = (
        df.groupby("hour")
        .size()
        .reset_index(name="sessions")
    )

    daily = (
        df.groupby("date")
        .size()
        .reset_index(name="sessions")
    )

    peak_hour = int(hourly.loc[hourly["sessions"].idxmax(), "hour"])

    a, b, c = st.columns(3)

    a.metric("Peak Charging Hour", f"{peak_hour}:00")
    b.metric("Average Session Duration", f"{df['duration_hours'].mean():.2f} hrs")
    c.metric("Total Energy", f"{df['energy_kwh'].sum():,.0f} kWh")

    st.divider()

    st.subheader("Hourly Charging Demand")

    fig = px.bar(
        hourly,
        x="hour",
        y="sessions",
        title="Charging Sessions by Hour",
        labels={"hour": "Hour of Day", "sessions": "Number of Sessions"}
    )
    fig.update_xaxes(dtick=1)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Daily Charging Trend")

    fig = px.line(
        daily,
        x="date",
        y="sessions",
        markers=True,
        title="Daily Charging Sessions"
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Energy Consumption by Charger Type")

    energy = (
        df.groupby("charger_type")["energy_kwh"]
        .sum()
        .reset_index()
    )

    fig = px.bar(
        energy,
        x="charger_type",
        y="energy_kwh",
        color="charger_type",
        title="Total Energy Consumption"
    )
    st.plotly_chart(fig, use_container_width=True)

# --------------------------------------------------
# PREDICTIVE MAINTENANCE
# --------------------------------------------------

elif page == "Predictive Maintenance":

    st.subheader("AI-Powered Charger Failure Prediction")

    st.write(
        "Enter charger operating conditions to estimate "
        "the probability of a failure within the next 7 days."
    )

    with st.form("prediction_form"):

        col1, col2 = st.columns(2)

        with col1:
            station = st.selectbox(
                "Station ID",
                sorted(df["station_id"].unique())
            )

            charger = st.selectbox(
                "Charger Type",
                sorted(df["charger_type"].unique())
            )

            duration = st.number_input(
                "Session Duration (hours)",
                min_value=0.1,
                max_value=24.0,
                value=2.0
            )

            charger_age = st.number_input(
                "Charger Age (years)",
                min_value=0.0,
                max_value=30.0,
                value=3.0
            )

            temperature = st.number_input(
                "Temperature (°C)",
                min_value=-20.0,
                max_value=60.0,
                value=30.0
            )

        with col2:
            daily_sessions = st.number_input(
                "Daily Sessions",
                min_value=0,
                max_value=500,
                value=25
            )

            maintenance_days = st.number_input(
                "Days Since Maintenance",
                min_value=0,
                max_value=1000,
                value=30
            )

            electricity_price = st.number_input(
                "Electricity Price",
                min_value=0.0,
                value=8.0
            )

            power = st.number_input(
                "Rated Power (kW)",
                min_value=1.0,
                max_value=500.0,
                value=50.0
            )

            energy = st.number_input(
                "Energy Delivered (kWh)",
                min_value=0.0,
                value=40.0
            )

            utilization = st.slider(
                "Utilization Rate",
                min_value=0.0,
                max_value=1.0,
                value=0.65
            )

            peak_hour = st.selectbox(
                "Peak Hour",
                [0, 1],
                format_func=lambda x: "Yes" if x == 1 else "No"
            )

        submitted = st.form_submit_button(
            "Predict Failure Risk",
            use_container_width=True
        )

    if submitted:

        input_data = pd.DataFrame([{
            "station_id": station,
            "charger_type": charger,
            "duration_hours": duration,
            "charger_age_years": charger_age,
            "temperature_c": temperature,
            "daily_sessions": daily_sessions,
            "maintenance_days_ago": maintenance_days,
            "electricity_price": electricity_price,
            "rated_power_kw": power,
            "energy_kwh": energy,
            "utilization_rate": utilization,
            "peak_hour": peak_hour
        }])

        input_data = pd.get_dummies(
            input_data,
            columns=["station_id", "charger_type"],
            dtype=int
        )

        feature_columns = metrics["features"]

        input_data = input_data.reindex(
            columns=feature_columns,
            fill_value=0
        )

        probability = model.predict_proba(input_data)[0][1] * 100

        st.divider()
        st.subheader("Prediction Result")

        st.metric(
            "Estimated Failure Probability",
            f"{probability:.2f}%"
        )

        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=probability,
            title={"text": "Failure Risk (%)"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#00b894"},
                "steps": [
                    {"range": [0, 30], "color": "#d5f5e3"},
                    {"range": [30, 60], "color": "#fff0c2"},
                    {"range": [60, 100], "color": "#f5c6cb"}
                ]
            }
        ))

        st.plotly_chart(fig, use_container_width=True)

        if probability >= 60:
            st.error("High estimated risk. Consider inspecting this charger.")
        elif probability >= 30:
            st.warning("Moderate estimated risk. Monitor charger performance.")
        else:
            st.success("Low estimated risk based on the model.")

        st.caption(
            "This is a model estimate from synthetic training data, "
            "not a validated operational safety assessment."
        )

    st.divider()

    st.subheader("Model Evaluation")

    m1, m2, m3, m4 = st.columns(4)

    m1.metric("Accuracy", f"{metrics['accuracy'] * 100:.2f}%")
    m2.metric("Precision", f"{metrics['precision'] * 100:.2f}%")
    m3.metric("Recall", f"{metrics['recall'] * 100:.2f}%")
    m4.metric("ROC-AUC", f"{metrics['roc_auc']:.3f}")

# --------------------------------------------------
# LOAD OPTIMIZATION
# --------------------------------------------------

elif page == "Load Optimization":

    st.subheader("Charging Load Optimization")

    df["hour"] = df["start_time"].dt.hour

    hourly_load = (
        df.groupby("hour")
        .agg(
            total_energy=("energy_kwh", "sum"),
            sessions=("session_id", "count"),
            average_utilization=("utilization_rate", "mean")
        )
        .reset_index()
    )

    peak = hourly_load.loc[hourly_load["total_energy"].idxmax()]
    lowest = hourly_load.loc[hourly_load["total_energy"].idxmin()]

    a, b, c = st.columns(3)

    a.metric("Peak Load Hour", f"{int(peak['hour'])}:00")
    b.metric("Peak Energy", f"{peak['total_energy']:.1f} kWh")
    c.metric("Lowest Load Hour", f"{int(lowest['hour'])}:00")

    st.divider()

    st.subheader("Hourly Energy Demand")

    fig = px.area(
        hourly_load,
        x="hour",
        y="total_energy",
        title="Hourly Energy Consumption",
        labels={"hour": "Hour", "total_energy": "Energy (kWh)"}
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Station Utilization")

    station_load = (
        df.groupby("station_id")
        .agg(
            utilization=("utilization_rate", "mean"),
            sessions=("session_id", "count")
        )
        .reset_index()
    )

    fig = px.bar(
        station_load,
        x="station_id",
        y="utilization",
        color="sessions",
        title="Average Utilization by Station"
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Load Management Recommendations")

    st.write(
        f"- Highest observed energy demand occurs around {int(peak['hour'])}:00."
    )
    st.write(
        f"- Lowest observed energy demand occurs around {int(lowest['hour'])}:00."
    )
    st.write(
        "- Consider shifting flexible charging sessions to lower-demand periods."
    )
    st.write(
        "- Monitor highly utilized stations to avoid overloading."
    )

    st.caption(
        "These are historical-data-based suggestions, not real-time "
        "grid control or measured electrical load forecasts."
    )

# --------------------------------------------------
# DATASET EXPLORER
# --------------------------------------------------

elif page == "Dataset Explorer":

    st.subheader("EV Charging Dataset Explorer")

    a, b = st.columns(2)

    with a:
        selected_charger = st.multiselect(
            "Filter by Charger Type",
            df["charger_type"].unique(),
            default=list(df["charger_type"].unique())
        )

    with b:
        selected_station = st.multiselect(
            "Filter by Station",
            sorted(df["station_id"].unique()),
            default=sorted(df["station_id"].unique())
        )

    filtered = df[
        df["charger_type"].isin(selected_charger)
        & df["station_id"].isin(selected_station)
    ]

    st.metric("Filtered Records", len(filtered))

    st.dataframe(
        filtered,
        use_container_width=True,
        hide_index=True
    )

    csv = filtered.to_csv(index=False).encode("utf-8")

    st.download_button(
        "Download Filtered Dataset",
        data=csv,
        file_name="ev_charging_filtered_data.csv",
        mime="text/csv"
    )

    st.subheader("Statistical Summary")
    st.dataframe(
        filtered.describe(include="all"),
        use_container_width=True
    )

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "EV Charging Station Optimizer | "
    "Python • Streamlit • XGBoost • Pandas • Plotly"
)
