
# ==========================================
# 1. IMPORT LIBRARIES
# ==========================================

import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)


# ==========================================
# 2. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Supply Chain Analytics Dashboard",
    page_icon="📦",
    layout="wide"
)

# Main dashboard title
st.title("📦 Global Supply Chain Analytics Dashboard")

st.write(
    "Analyze shipment performance, explore disruption patterns, "
    "and predict potential shipment disruptions using Machine Learning."
)


# ==========================================
# 3. LOAD AND PREPARE DATA
# ==========================================

@st.cache_data
def load_data():

    # Read the dataset
    df = pd.read_csv("global_supply_chain_risk_2026_2.csv")

    # Convert Date column into datetime format
    df["Date"] = pd.to_datetime(df["Date"])

    # Extract month from the date
    df["Month"] = df["Date"].dt.month

    # Create cyclical month features
    df["Month_Sin"] = np.sin(2 * np.pi * df["Month"] / 12)
    df["Month_Cos"] = np.cos(2 * np.pi * df["Month"] / 12)

    return df


df = load_data()


# ==========================================
# 4. TRAIN THE MACHINE LEARNING MODEL
# ==========================================

@st.cache_resource
def train_model(data):

    # Select numerical features
    numerical_features = [
        "Distance_km",
        "Weight_MT",
        "Geopolitical_Risk_Score",
        "Month_Sin",
        "Month_Cos"
    ]

    # Select categorical features
    categorical_features = [
        "Transport_Mode",
        "Weather_Condition"
    ]

    # Prepare input features and target
    X = data[numerical_features + categorical_features]
    y = data["Disruption_Occurred"]

    # Split data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    # Encode categorical variables
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_features
            )
        ],
        remainder="passthrough"
    )

    # Create Random Forest model
    rf_model = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        n_jobs=-1
    )

    # Combine preprocessing and model into one pipeline
    model = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", rf_model)
    ])

    # Train the model
    model.fit(X_train, y_train)

    # Generate predictions
    y_pred = model.predict(X_test)

    # Generate disruption probabilities
    y_prob = model.predict_proba(X_test)[:, 1]

    # Calculate evaluation metrics
    metrics = {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1-Score": f1_score(y_test, y_pred),
        "ROC-AUC": roc_auc_score(y_test, y_prob)
    }

    # Calculate confusion matrix
    cm = confusion_matrix(y_test, y_pred)

    return model, metrics, cm, numerical_features, categorical_features


model, metrics, cm, numerical_features, categorical_features = train_model(df)


# ==========================================
# 5. SIDEBAR FILTERS
# ==========================================

st.sidebar.header("Dashboard Filters")

# Select transport mode
selected_transport = st.sidebar.multiselect(
    "Transport Mode",
    options=sorted(df["Transport_Mode"].unique()),
    default=sorted(df["Transport_Mode"].unique())
)

# Select weather condition
selected_weather = st.sidebar.multiselect(
    "Weather Condition",
    options=sorted(df["Weather_Condition"].unique()),
    default=sorted(df["Weather_Condition"].unique())
)

# Filter the dataset
filtered_df = df[
    (df["Transport_Mode"].isin(selected_transport)) &
    (df["Weather_Condition"].isin(selected_weather))
]


# ==========================================
# 6. PROJECT OVERVIEW
# ==========================================

st.header("1. Project Overview")

# Calculate important KPIs
total_shipments = len(filtered_df)

disrupted_shipments = filtered_df["Disruption_Occurred"].sum()

disruption_rate = (
    disrupted_shipments / total_shipments * 100
    if total_shipments > 0 else 0
)

average_lead_time = (
    filtered_df["Lead_Time_Days"].mean()
    if total_shipments > 0 else 0
)

# Display KPIs in four columns
col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Shipments", f"{total_shipments:,}")
col2.metric("Disrupted Shipments", f"{disrupted_shipments:,}")
col3.metric("Disruption Rate", f"{disruption_rate:.2f}%")
col4.metric("Average Lead Time", f"{average_lead_time:.2f} Days")


# ==========================================
# 7. DATA VISUALIZATION
# ==========================================

st.subheader("Shipment Analysis")

# Create two columns for charts
chart1, chart2 = st.columns(2)

with chart1:

    st.write("Disruptions by Transport Mode")

    transport_data = (
        filtered_df.groupby("Transport_Mode")["Disruption_Occurred"]
        .mean() * 100
    )

    st.bar_chart(transport_data)


with chart2:

    st.write("Disruptions by Weather Condition")

    weather_data = (
        filtered_df.groupby("Weather_Condition")["Disruption_Occurred"]
        .mean() * 100
    )

    st.bar_chart(weather_data)


# Monthly shipment analysis
st.subheader("Monthly Shipment Trends")

monthly_data = (
    filtered_df.groupby("Month")["Disruption_Occurred"]
    .mean() * 100
)

st.line_chart(monthly_data)


# Average lead time by transport mode
st.subheader("Average Lead Time by Transport Mode")

lead_time_data = filtered_df.groupby(
    "Transport_Mode"
)["Lead_Time_Days"].mean()

st.bar_chart(lead_time_data)


# ==========================================
# 8. MACHINE LEARNING PERFORMANCE
# ==========================================

st.header("2. Machine Learning Model Performance")

st.write("Random Forest Classification Model")

# Display model evaluation metrics
col1, col2, col3, col4, col5 = st.columns(5)

col1.metric("Accuracy", f"{metrics['Accuracy']:.3f}")
col2.metric("Precision", f"{metrics['Precision']:.3f}")
col3.metric("Recall", f"{metrics['Recall']:.3f}")
col4.metric("F1-Score", f"{metrics['F1-Score']:.3f}")
col5.metric("ROC-AUC", f"{metrics['ROC-AUC']:.3f}")


# Display confusion matrix
st.subheader("Confusion Matrix")

confusion_df = pd.DataFrame(
    cm,
    index=["Actual No Disruption", "Actual Disruption"],
    columns=["Predicted No Disruption", "Predicted Disruption"]
)

st.dataframe(confusion_df, width="stretch")


# ==========================================
# 9. SHIPMENT DISRUPTION PREDICTION
# ==========================================

st.header("3. Predict Shipment Disruption")

st.write(
    "Enter shipment details below to predict the probability "
    "of a potential disruption."
)

# Create input fields
distance = st.number_input(
    "Distance (km)",
    min_value=1.0,
    value=1000.0
)

weight = st.number_input(
    "Weight (MT)",
    min_value=0.1,
    value=10.0
)

risk = st.slider(
    "Geopolitical Risk Score",
    min_value=0.0,
    max_value=10.0,
    value=5.0
)

month = st.selectbox(
    "Shipment Month",
    list(range(1, 13))
)

transport = st.selectbox(
    "Transport Mode",
    sorted(df["Transport_Mode"].unique())
)

weather = st.selectbox(
    "Weather Condition",
    sorted(df["Weather_Condition"].unique())
)


# Predict when the user clicks the button
if st.button("Predict Disruption"):

    # Prepare month features
    month_sin = np.sin(2 * np.pi * month / 12)
    month_cos = np.cos(2 * np.pi * month / 12)

    # Create input data in the same format used for training
    new_shipment = pd.DataFrame([{
        "Distance_km": distance,
        "Weight_MT": weight,
        "Geopolitical_Risk_Score": risk,
        "Month_Sin": month_sin,
        "Month_Cos": month_cos,
        "Transport_Mode": transport,
        "Weather_Condition": weather
    }])

    # Predict the class
    prediction = model.predict(new_shipment)[0]

    # Predict the probability of disruption
    probability = model.predict_proba(new_shipment)[0][1]

    # Display prediction result
    st.subheader("Prediction Result")

    st.metric(
        "Disruption Probability",
        f"{probability * 100:.2f}%"
    )

    if prediction == 1:

        st.error("⚠️ High Risk: Shipment Disruption Predicted")

    else:

        st.success("✅ Low Risk: No Shipment Disruption Predicted")


# ==========================================
# 10. FOOTER
# ==========================================

st.divider()

st.caption(
    "Global Supply Chain Risk Analysis | "
    "Python, Data Analytics & Machine Learning"
)
