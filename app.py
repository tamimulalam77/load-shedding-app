
import streamlit as st
import pandas as pd
import numpy as np
import joblib

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Dhaka Electricity Prediction",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# 2. CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.main-title {
    font-size: 32px;
    font-weight: 700;
    color: #2563EB;
}

.subtitle {
    font-size: 16px;
    color: #94A3B8;
}

.metric-card {
    background-color: #172554;
    padding: 20px;
    border-radius: 12px;
    text-align: center;
}

div[data-testid="stMetric"] {
    background-color: #172554;
    padding: 18px;
    border-radius: 12px;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. LOAD MODEL AND DATASET
# ==========================================

@st.cache_resource
def load_model():

    model = joblib.load("date_model.pkl")

    features = ["Year", "Month", "Day", "Weekday"]

    return model, features


@st.cache_data
def load_dataset():

    df = pd.read_csv("cleaned_Bangladesh_Electricity_Dataset.csv")

    df["Date"] = pd.to_datetime(df["Date"])

    df = df.sort_values("Date")

    df = df.set_index("Date")

    return df


try:

    model, features = load_model()

    df = load_dataset()

except Exception as e:

    st.error(f"File loading error: {e}")

    st.stop()


# ==========================================
# 5. DASHBOARD HEADER
# ==========================================

st.markdown(
    '<p class="main-title">⚡ Dhaka Electricity Prediction</p>',
    unsafe_allow_html=True
)

st.markdown(
    '<p class="subtitle">Machine Learning Based Load Shedding Forecasting System</p>',
    unsafe_allow_html=True
)

st.divider()


# ==========================================
# 6. SIDEBAR
# ==========================================

with st.sidebar:

    st.title("⚡ Control Panel")

    st.write("Prediction Settings")

    st.info(
        "This application predicts Dhaka electricity "
        "load shedding using a Random Forest model."
    )

    st.divider()

    st.subheader("Model Information")

    st.write("**Algorithm:** Random Forest")

    st.write("**Target:** Dhaka_load")

    st.write("**Unit:** Megawatts (MW)")

    st.write("**Prediction:** Selected Date")

    st.divider()

    st.caption("Dhaka Electricity Prediction Project")


# ==========================================
# 7. HISTORICAL INFORMATION
# ==========================================

latest_date = df.index.max().normalize()

next_day = latest_date + pd.Timedelta(days=1)

col1, col2, col3 = st.columns(3)

col1.metric(
    "Total Historical Records",
    f"{len(df):,}"
)

col2.metric(
    "Last Available Date",
    latest_date.strftime("%d %b %Y")
)

col3.metric(
    "Date Range",
    "1900 - 2200"
)

st.divider()


# ==========================================
# 8. DATE AND HOLIDAY SELECTION
# ==========================================

st.subheader("📅 Prediction Configuration")

selected_date = st.date_input(

    "Select Prediction Date",

    value=next_day.date(),

    min_value=pd.Timestamp("1900-01-01").date(),

    max_value=pd.Timestamp("2200-12-31").date()

)

holiday_cat = 0

st.caption(
    "Future dates are rough estimates and may be far from actual values."
)


def create_prediction_features(target_date, holiday_cat):

    return pd.DataFrame([{
        "Year": target_date.year, "Month": target_date.month,
        "Day": target_date.day, "Weekday": target_date.weekday()
    }])


# ==========================================
# 10. PREDICTION FUNCTION
# ==========================================

def predict_load(target_date, holiday_cat):

    X = create_prediction_features(

        target_date,

        holiday_cat

    )

    prediction = model.predict(X)[0]

    return float(prediction), X


# ==========================================
# 11. PREDICTION BUTTON
# ==========================================

st.divider()

st.subheader("🔮 Generate Prediction")

if st.button(

    "Predict Dhaka Load Shedding",

    type="primary",

    use_container_width=True

):

    try:

        with st.spinner("Analyzing historical electricity data..."):

            prediction, input_features = predict_load(

                pd.Timestamp(selected_date),

                holiday_cat

            )

        st.session_state["prediction"] = prediction

        st.session_state["prediction_date"] = selected_date

        st.session_state["input_features"] = input_features

        st.success("Prediction generated successfully!")

    except Exception as e:

        st.error(f"Prediction Error: {e}")


# ==========================================
# 12. DISPLAY PREDICTION RESULT
# ==========================================

if "prediction" in st.session_state:

    prediction = st.session_state["prediction"]

    st.divider()

    st.subheader("📊 Prediction Results")

    col1, col2 = st.columns(2)

    col1.metric(

        "Predicted Dhaka Load Shedding",

        f"{prediction:,.2f} MW"

    )

    col2.metric(

        "Prediction Date",

        st.session_state["prediction_date"].strftime("%d %B %Y")

    )

    if prediction < 0:

        st.warning(
            "The model returned a negative value. "
            "The model needs further validation."
        )

    else:

        st.success(
            f"Estimated Dhaka Load Shedding: {prediction:,.2f} MW"
        )

    with st.expander("View Prediction Input Features"):

        st.dataframe(

            st.session_state["input_features"].T,

            use_container_width=True

        )


# ==========================================
# 13. HISTORICAL LOAD SHEDDING GRAPH
# ==========================================

st.divider()

st.subheader("📈 Historical Load Shedding Analysis")

st.write(
    "Explore recent historical Dhaka electricity load shedding."
)

history_days = st.selectbox(

    "Select Historical Period",

    [7, 15, 30, 60, 90],

    index=2

)

history = df["Dhaka_load"].dropna().tail(history_days)

if not history.empty:

    st.line_chart(

        history,

        x_label="Date",

        y_label="Load Shedding (MW)"

    )

else:

    st.warning("Historical load data is unavailable.")


# ==========================================
# 14. HISTORICAL DATA
# ==========================================

with st.expander("View Historical Dataset"):

    st.dataframe(

        df.tail(30),

        use_container_width=True

    )


# ==========================================
# 15. FOOTER
# ==========================================

st.divider()

st.caption(

    "⚡ Dhaka Electricity Load Shedding Prediction System | "
    "Powered by Random Forest Machine Learning"

)
