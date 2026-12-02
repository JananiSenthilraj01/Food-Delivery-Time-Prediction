import json
from datetime import datetime
from pathlib import Path

import altair as alt
import joblib
import pandas as pd
import streamlit as st

# --------------------------------------------------
# 1. PAGE CONFIG
# --------------------------------------------------
st.set_page_config(
    page_title="Food Delivery Time Prediction",
    page_icon="🚚",
    layout="wide",
)

# --------------------------------------------------
# 2. CONSTANTS
# --------------------------------------------------
BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "food_delivery_model.pkl"
DATA_PATH = BASE_DIR / "Food_Delivery_Times.csv"
METRICS_PATH = BASE_DIR / "model_metrics.json"
COMPARISON_PATH = BASE_DIR / "model_comparison.csv"
RESULTS_PATH = BASE_DIR / "prediction_results.csv"

TARGET = "Delivery_Time_min"
FEATURES = [
    "Distance_km",
    "Weather",
    "Traffic_Level",
    "Time_of_Day",
    "Vehicle_Type",
    "Preparation_Time_min",
    "Courier_Experience_yrs",
]

# Logical (not alphabetical) ordering for categorical charts
ORDERS = {
    "Traffic_Level": ["Low", "Medium", "High"],
    "Time_of_Day": ["Morning", "Afternoon", "Evening", "Night"],
}

ACCENT = "#FF4B4B"
MUTED = "#8ecdff"


# --------------------------------------------------
# 3. LOADERS (cached)
# --------------------------------------------------
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_dataset() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


@st.cache_data
def load_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


@st.cache_data
def load_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def safe_optional(loader, path: Path, label: str):
    """Load an optional file; warn (not crash) if it is unreadable."""
    if not path.exists():
        return None
    try:
        return loader(path)
    except Exception as error:  # noqa: BLE001
        st.warning(f"Could not read {label}: {error}")
        return None


try:
    model = load_model()
    df = load_dataset()
except FileNotFoundError as error:
    st.error(f"Required project file not found: {error}")
    st.stop()
except Exception as error:  # noqa: BLE001
    st.error(f"Could not load the model or dataset: {error}")
    st.stop()

missing_cols = [c for c in FEATURES + [TARGET] if c not in df.columns]
if missing_cols:
    st.error(f"Dataset is missing expected columns: {missing_cols}")
    st.stop()

metrics = safe_optional(load_json, METRICS_PATH, "model metrics")
comparison_df = safe_optional(load_csv, COMPARISON_PATH, "model comparison")
results_df = safe_optional(load_csv, RESULTS_PATH, "prediction results")

# Session state
st.session_state.setdefault("prediction_history", [])
st.session_state.setdefault("latest_prediction", None)


# --------------------------------------------------
# 4. HELPERS
# --------------------------------------------------
def fmt(value, spec=".2f", suffix=""):
    """Format a metric safely; show N/A instead of a fake 0.00."""
    if value is None:
        return "N/A"
    try:
        return f"{float(value):{spec}}{suffix}"
    except (TypeError, ValueError):
        return "N/A"


def category_bar(data: pd.DataFrame, column: str, title: str):
    """Mean delivery time by category with a logical order and value labels."""
    agg = (
        data.groupby(column, dropna=True)[TARGET]
        .mean()
        .reset_index(name="Avg Delivery Time (min)")
    )
    order = ORDERS.get(column)
    sort = order if order else "-y"

    base = alt.Chart(agg).encode(
        x=alt.X(f"{column}:N", sort=sort, title=None),
        y=alt.Y("Avg Delivery Time (min):Q", title="Avg delivery time (min)"),
        tooltip=[column, alt.Tooltip("Avg Delivery Time (min):Q", format=".1f")],
    )
    bars = base.mark_bar(color=MUTED, cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
    labels = base.mark_text(dy=-8, color="white").encode(
        text=alt.Text("Avg Delivery Time (min):Q", format=".1f")
    )
    st.altair_chart(
        (bars + labels).properties(title=title, height=300),
        use_container_width=True,
    )


def get_feature_importance(fitted_model) -> pd.DataFrame | None:
    """Best-effort feature importance for sklearn Pipelines (optional)."""
    try:
        steps = getattr(fitted_model, "named_steps", None)
        if not steps:
            return None
        names = list(steps.keys())
        estimator = steps[names[-1]]
        preprocessor = steps[names[0]]
        feature_names = preprocessor.get_feature_names_out()

        if hasattr(estimator, "feature_importances_"):
            values = estimator.feature_importances_
        elif hasattr(estimator, "coef_"):
            values = abs(estimator.coef_).ravel()
        else:
            return None

        out = pd.DataFrame({"Feature": feature_names, "Importance": values})
        out["Feature"] = out["Feature"].str.replace(
            r"^(num__|cat__|remainder__)", "", regex=True
        )
        return out.sort_values("Importance", ascending=False).head(10)
    except Exception:  # noqa: BLE001
        return None


# --------------------------------------------------
# 5. SIDEBAR
# --------------------------------------------------
with st.sidebar:
    st.header("🚚 About")
    st.write(
        "Predicts food delivery time (minutes) from distance, weather, "
        "traffic, time of day, vehicle, preparation time and courier experience."
    )
    st.markdown(
        "**Stack:** Python · Pandas · Scikit-learn · Streamlit · Altair"
    )
    st.divider()
    st.subheader("Analytics filters")
    weather_filter = st.multiselect(
        "Weather",
        sorted(df["Weather"].dropna().astype(str).unique()),
        default=[],
        help="Leave empty to include all.",
    )
    traffic_filter = st.multiselect(
        "Traffic level",
        [t for t in ORDERS["Traffic_Level"] if t in set(df["Traffic_Level"].dropna())],
        default=[],
        help="Leave empty to include all.",
    )

filtered_df = df.copy()
if weather_filter:
    filtered_df = filtered_df[filtered_df["Weather"].isin(weather_filter)]
if traffic_filter:
    filtered_df = filtered_df[filtered_df["Traffic_Level"].isin(traffic_filter)]

# --------------------------------------------------
# 6. HEADER
# --------------------------------------------------
st.title("🚚 Food Delivery Time Prediction")
st.caption("Machine-learning powered delivery analytics dashboard")

tab_predict, tab_perf, tab_data, tab_analytics = st.tabs(
    ["🔮 Predict", "📊 Model Performance", "📁 Dataset", "📈 Analytics"]
)

# --------------------------------------------------
# 7. TAB: PREDICT
# --------------------------------------------------
with tab_predict:
    st.header("Predict Delivery Time")
    st.write("Enter the order and courier details to estimate the delivery time.")

    weather_options = sorted(df["Weather"].dropna().astype(str).unique())
    traffic_options = [
        t for t in ORDERS["Traffic_Level"] if t in set(df["Traffic_Level"].dropna())
    ] or sorted(df["Traffic_Level"].dropna().astype(str).unique())
    time_options = [
        t for t in ORDERS["Time_of_Day"] if t in set(df["Time_of_Day"].dropna())
    ] or sorted(df["Time_of_Day"].dropna().astype(str).unique())
    vehicle_options = sorted(df["Vehicle_Type"].dropna().astype(str).unique())

    with st.form("prediction_form"):
        st.subheader("📦 Order Details")
        col1, col2 = st.columns(2)

        with col1:
            distance = st.slider(
                "Distance (km)",
                min_value=float(df["Distance_km"].min()),
                max_value=float(df["Distance_km"].max()),
                value=float(df["Distance_km"].median()),
                step=0.5,
            )
            weather = st.selectbox("Weather", weather_options)
            traffic = st.selectbox("Traffic Level", traffic_options)

        with col2:
            time_of_day = st.selectbox("Time of Day", time_options)
            vehicle = st.selectbox("Vehicle Type", vehicle_options)
            preparation = st.slider(
                "Preparation Time (minutes)",
                min_value=float(df["Preparation_Time_min"].min()),
                max_value=float(df["Preparation_Time_min"].max()),
                value=float(df["Preparation_Time_min"].median()),
                step=1.0,
            )

        experience = st.slider(
            "Courier Experience (years)",
            min_value=float(df["Courier_Experience_yrs"].min()),
            max_value=float(df["Courier_Experience_yrs"].max()),
            value=float(df["Courier_Experience_yrs"].median()),
            step=0.5,
        )

        predict_button = st.form_submit_button(
            "🚀 Predict Delivery Time", use_container_width=True
        )

    if predict_button:
        input_data = pd.DataFrame(
            [
                {
                    "Distance_km": distance,
                    "Weather": weather,
                    "Traffic_Level": traffic,
                    "Time_of_Day": time_of_day,
                    "Vehicle_Type": vehicle,
                    "Preparation_Time_min": preparation,
                    "Courier_Experience_yrs": experience,
                }
            ]
        )
        try:
            prediction = float(model.predict(input_data[FEATURES])[0])
            st.session_state["latest_prediction"] = prediction
            st.session_state["prediction_history"].append(
                {
                    "Time": datetime.now().strftime("%H:%M:%S"),
                    **input_data.iloc[0].to_dict(),
                    "Predicted_Delivery_Time_min": round(prediction, 2),
                }
            )
        except Exception as error:  # noqa: BLE001
            st.session_state["latest_prediction"] = None
            st.error(f"Prediction failed: {error}")

    # Shown from session state, so it survives reruns
    latest = st.session_state["latest_prediction"]
    if latest is not None:
        st.success("Prediction completed successfully!")
        mae = metrics.get("mae") if metrics else None

        r1, r2 = st.columns(2)
        r1.metric("Estimated Delivery Time", f"{latest:.1f} minutes")
        if mae is not None:
            r2.metric(
                "Likely range (± model MAE)",
                f"{max(latest - float(mae), 0):.0f} – {latest + float(mae):.0f} min",
                help="Typical error of the model on unseen data.",
            )

    st.subheader("🕘 Prediction History")
    history = st.session_state["prediction_history"]
    if history:
        history_df = pd.DataFrame(history)
        st.dataframe(history_df, use_container_width=True, hide_index=True)

        d1, d2, _ = st.columns([1, 1, 3])
        d1.download_button(
            "⬇️ Download CSV",
            data=history_df.to_csv(index=False).encode("utf-8"),
            file_name="delivery_prediction_history.csv",
            mime="text/csv",
        )
        if d2.button("🗑️ Clear history"):
            st.session_state["prediction_history"] = []
            st.session_state["latest_prediction"] = None
            st.rerun()
    else:
        st.info("Your predictions will appear here after you make the first one.")

# --------------------------------------------------
# 8. TAB: MODEL PERFORMANCE
# --------------------------------------------------
with tab_perf:
    st.header("Model Performance")

    if metrics is not None:
        st.caption(f"Selected model: **{metrics.get('best_model', 'N/A')}**")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("MAE", fmt(metrics.get("mae"), ".2f", " min"),
                  help="Mean Absolute Error: average absolute prediction error.")
        m2.metric("MSE", fmt(metrics.get("mse")),
                  help="Mean Squared Error: average squared error.")
        m3.metric("RMSE", fmt(metrics.get("rmse"), ".2f", " min"),
                  help="Root Mean Squared Error, in minutes.")
        m4.metric("R² Score", fmt(metrics.get("r2"), ".4f"),
                  help="Share of delivery-time variation the model explains.")

        t1, t2 = st.columns(2)
        t1.metric("Training Records", metrics.get("training_records", "N/A"))
        t2.metric("Testing Records", metrics.get("testing_records", "N/A"))

        st.info(
            "Lower MAE means smaller prediction errors. "
            "R² measures model fit; it is not classification accuracy."
        )
    else:
        st.warning("Model metrics file is missing. Run train_model.py to generate it.")

    st.subheader("🏆 Model Comparison (cross-validation MAE)")
    if comparison_df is not None and not comparison_df.empty:
        model_col = next(
            (c for c in comparison_df.columns
             if c.lower() in ["model", "model_name", "algorithm"]),
            None,
        )
        mae_col = next((c for c in comparison_df.columns if "mae" in c.lower()), None)

        if model_col and mae_col:
            chart_df = comparison_df[[model_col, mae_col]].copy()
            chart_df[mae_col] = pd.to_numeric(chart_df[mae_col], errors="coerce")
            chart_df = chart_df.dropna().sort_values(mae_col)

            if not chart_df.empty:
                best_name = chart_df.iloc[0][model_col]
                chart_df["Best"] = chart_df[model_col] == best_name

                base = alt.Chart(chart_df).encode(
                    y=alt.Y(f"{model_col}:N", sort=None, title=None),
                    x=alt.X(f"{mae_col}:Q", title="CV MAE (lower is better)"),
                )
                bars = base.mark_bar().encode(
                    color=alt.condition(
                        alt.datum.Best, alt.value(ACCENT), alt.value(MUTED)
                    ),
                    tooltip=[model_col, alt.Tooltip(f"{mae_col}:Q", format=".4f")],
                )
                labels = base.mark_text(align="left", dx=4, color="white").encode(
                    text=alt.Text(f"{mae_col}:Q", format=".3f")
                )
                st.altair_chart(
                    (bars + labels).properties(height=180), use_container_width=True
                )
                st.success(f"Best model by cross-validation MAE: **{best_name}**")
                with st.expander("View comparison table"):
                    st.dataframe(comparison_df, use_container_width=True, hide_index=True)
            else:
                st.warning("No valid MAE values were found.")
        else:
            st.warning("Could not identify the model and MAE columns in model_comparison.csv.")
    else:
        st.warning("Model comparison file is missing. Run train_model.py first.")

    importance = get_feature_importance(model)
    if importance is not None and not importance.empty:
        st.subheader("🧠 What drives the prediction?")
        imp_chart = (
            alt.Chart(importance)
            .mark_bar(color=MUTED)
            .encode(
                y=alt.Y("Feature:N", sort="-x", title=None),
                x=alt.X("Importance:Q"),
                tooltip=["Feature", alt.Tooltip("Importance:Q", format=".3f")],
            )
            .properties(height=300)
        )
        st.altair_chart(imp_chart, use_container_width=True)
        st.caption("For linear models this is the absolute coefficient size.")

    st.subheader("🎯 Actual vs Predicted")
    if results_df is not None and not results_df.empty:
        if {"Actual", "Predicted"}.issubset(results_df.columns):
            res = results_df[["Actual", "Predicted"]].apply(
                pd.to_numeric, errors="coerce"
            ).dropna()
            res["Error"] = res["Predicted"] - res["Actual"]

            lo = float(min(res["Actual"].min(), res["Predicted"].min()))
            hi = float(max(res["Actual"].max(), res["Predicted"].max()))
            scale = alt.Scale(domain=[lo, hi])

            points = (
                alt.Chart(res)
                .mark_circle(size=40, opacity=0.6, color=MUTED)
                .encode(
                    x=alt.X("Actual:Q", scale=scale),
                    y=alt.Y("Predicted:Q", scale=scale),
                    tooltip=[
                        alt.Tooltip("Actual:Q", format=".1f"),
                        alt.Tooltip("Predicted:Q", format=".1f"),
                        alt.Tooltip("Error:Q", format="+.1f"),
                    ],
                )
            )
            ideal = (
                alt.Chart(pd.DataFrame({"Actual": [lo, hi], "Predicted": [lo, hi]}))
                .mark_line(color=ACCENT, strokeDash=[6, 4])
                .encode(x="Actual:Q", y="Predicted:Q")
            )
            st.altair_chart(
                (points + ideal).properties(height=400), use_container_width=True
            )
            st.caption(
                "Points close to the dashed red line are accurate predictions. "
                "Points below it are under-predictions."
            )

            e1, e2, e3 = st.columns(3)
            e1.metric("Mean error (bias)", f"{res['Error'].mean():+.2f} min")
            e2.metric("Within ±10 min", f"{(res['Error'].abs() <= 10).mean() * 100:.0f}%")
            e3.metric("Largest miss", f"{res['Error'].abs().max():.0f} min")

            with st.expander("View sample predictions"):
                st.dataframe(res.head(20).round(2), use_container_width=True, hide_index=True)
        else:
            st.warning("The results CSV must contain 'Actual' and 'Predicted' columns.")
    else:
        st.warning("Prediction results file is missing. Run train_model.py first.")

# --------------------------------------------------
# 9. TAB: DATASET
# --------------------------------------------------
with tab_data:
    st.header("Dataset Overview")

    c1, c2, c3 = st.columns(3)
    c1.metric("Total Records", f"{df.shape[0]:,}")
    c2.metric("Total Columns", df.shape[1])
    c3.metric("Missing Values", int(df.isnull().sum().sum()))

    st.subheader("Column summary")
    info = pd.DataFrame(
        {
            "Type": df.dtypes.astype(str),
            "Missing": df.isnull().sum(),
            "Missing %": (df.isnull().mean() * 100).round(1),
            "Unique": df.nunique(),
        }
    )
    st.dataframe(info, use_container_width=True)
    st.caption(
        "Missing values are handled inside the model pipeline "
        "(imputation during training), so predictions never fail on blanks."
    )

    with st.expander("View dataset"):
        st.dataframe(df, use_container_width=True)
    with st.expander("Numeric summary"):
        st.dataframe(df.describe().round(2), use_container_width=True)

# --------------------------------------------------
# 10. TAB: ANALYTICS
# --------------------------------------------------
with tab_analytics:
    st.header("Delivery Data Analytics")

    if filtered_df.empty:
        st.warning("No rows match the selected filters.")
    else:
        st.caption(f"Showing {len(filtered_df):,} of {len(df):,} records")

        st.subheader("Delivery time distribution")
        hist_src = filtered_df[TARGET].dropna()
        if hist_src.nunique() > 1:
            binned = pd.cut(hist_src, bins=10)
            hist = binned.value_counts().sort_index()
            hist_df = pd.DataFrame(
                {
                    "Range": [f"{int(i.left)}–{int(i.right)}" for i in hist.index],
                    "Orders": hist.values,
                }
            )
            hist_chart = (
                alt.Chart(hist_df)
                .mark_bar(color=MUTED)
                .encode(
                    x=alt.X("Range:N", sort=None, title="Delivery time (min)"),
                    y=alt.Y("Orders:Q"),
                    tooltip=["Range", "Orders"],
                )
                .properties(height=300)
            )
            st.altair_chart(hist_chart, use_container_width=True)

        col1, col2 = st.columns(2)
        with col1:
            category_bar(filtered_df, "Traffic_Level", "Delivery time by traffic")
        with col2:
            category_bar(filtered_df, "Weather", "Delivery time by weather")

        col3, col4 = st.columns(2)
        with col3:
            category_bar(filtered_df, "Time_of_Day", "Delivery time by time of day")
        with col4:
            category_bar(filtered_df, "Vehicle_Type", "Delivery time by vehicle")

        st.subheader("Distance vs delivery time")
        scatter_df = filtered_df[["Distance_km", TARGET, "Traffic_Level"]].dropna()
        scatter = (
            alt.Chart(scatter_df)
            .mark_circle(size=35, opacity=0.5)
            .encode(
                x=alt.X("Distance_km:Q", title="Distance (km)"),
                y=alt.Y(f"{TARGET}:Q", title="Delivery time (min)"),
                color=alt.Color("Traffic_Level:N", sort=ORDERS["Traffic_Level"]),
                tooltip=["Distance_km", TARGET, "Traffic_Level"],
            )
        )
        trend = scatter.transform_regression(
            "Distance_km", TARGET
        ).mark_line(color=ACCENT)
        st.altair_chart((scatter + trend).properties(height=400), use_container_width=True)

# --------------------------------------------------
# 11. FOOTER
# --------------------------------------------------
st.divider()
st.caption(
    "Food Delivery Time Prediction | Python • Pandas • Scikit-learn • Streamlit • Altair"
)
