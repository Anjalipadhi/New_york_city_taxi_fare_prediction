
import streamlit as st
import torch
from torch import nn
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

st.title("🎈 My new app")

st.write(
    "Let's start building! For help and inspiration, "
    "head over to [docs.streamlit.io](https://docs.streamlit.io/)."
)

# ------------------------------------------------
# Page configuration
# ------------------------------------------------

st.set_page_config(
    page_title="NYC Taxi Fare Prediction",
    page_icon="🚕",
    layout="centered"
)

st.title("🚕 NYC Taxi Fare Prediction")
st.write(
    "Estimate your New York City taxi fare "
    "using a trained Deep Neural Network."
)

# ------------------------------------------------
# Model architecture (must match training notebook)
# ------------------------------------------------

class TaxiFareDNN(nn.Module):
    def __init__(self, input_dim=14):
        super().__init__()

        layers = []
        previous = input_dim

        for units in (128, 64, 32):
            layers.extend([
                nn.Linear(previous, units),
                nn.ReLU(),
                nn.BatchNorm1d(units),
                nn.Dropout(0.20)
            ])
            previous = units

        layers.append(nn.Linear(previous, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


# ------------------------------------------------
# Load trained model and preprocessing files
# ------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = BASE_DIR / "artifacts"

@st.cache_resource
def load_model():
    model_path = ARTIFACT_DIR / "taxi_fare_dnn_model.pth"
    scaler_path = ARTIFACT_DIR / "feature_scaler.joblib"
    columns_path = ARTIFACT_DIR / "feature_columns.joblib"

    for path in (model_path, scaler_path, columns_path):
        if not path.exists():
            raise FileNotFoundError(f"Missing file: {path}")

    feature_columns = joblib.load(columns_path)
    scaler = joblib.load(scaler_path)

    if len(feature_columns) != 14:
        raise ValueError("Expected 14 model input features.")

    model = TaxiFareDNN(input_dim=len(feature_columns))

    state_dict = torch.load(
        model_path,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(state_dict)
    model.eval()

    return model, scaler, feature_columns


# ------------------------------------------------
# Calculate distance using Haversine formula
# ------------------------------------------------

def haversine_km(lat1, lon1, lat2, lon2):
    earth_radius_km = 6371.0

    lat1, lon1, lat2, lon2 = map(
        np.radians, [lat1, lon1, lat2, lon2]
    )

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (
        np.sin(dlat / 2) ** 2
        + np.cos(lat1) * np.cos(lat2)
        * np.sin(dlon / 2) ** 2
    )

    a = np.clip(a, 0, 1)

    return float(
        2 * earth_radius_km * np.arcsin(np.sqrt(a))
    )


# ------------------------------------------------
# Prediction function
# ------------------------------------------------

def predict_fare(
    model,
    scaler,
    feature_columns,
    pickup_lat,
    pickup_lon,
    dropoff_lat,
    dropoff_lon,
    pickup_datetime,
    passenger_count
):

    pickup_datetime = pd.to_datetime(
        pickup_datetime, utc=True
    )

    trip_distance = haversine_km(
        pickup_lat,
        pickup_lon,
        dropoff_lat,
        dropoff_lon
    )

    hour = pickup_datetime.hour
    day_of_week = pickup_datetime.dayofweek
    month = pickup_datetime.month

    is_weekend = int(day_of_week >= 5)

    is_rush_hour = int(
        day_of_week < 5
        and (
            7 <= hour <= 10
            or 16 <= hour <= 19
        )
    )

    row = {
        "trip_distance_km": trip_distance,
        "passenger_count": passenger_count,
        "hour": hour,
        "day_of_week": day_of_week,
        "month": month,
        "is_weekend": is_weekend,
        "is_rush_hour": is_rush_hour,
        "lat_diff": abs(pickup_lat - dropoff_lat),
        "lon_diff": abs(pickup_lon - dropoff_lon),
        "distance_per_passenger": (
            trip_distance / max(passenger_count, 1)
        ),
        "pickup_longitude": pickup_lon,
        "pickup_latitude": pickup_lat,
        "dropoff_longitude": dropoff_lon,
        "dropoff_latitude": dropoff_lat
    }

    input_df = pd.DataFrame(
        [row], columns=feature_columns
    )

    scaled_input = scaler.transform(input_df).astype(
        "float32"
    )

    with torch.no_grad():
        prediction = model(
            torch.tensor(scaled_input, dtype=torch.float32)
        )

    return max(float(prediction.item()), 0), trip_distance


# ------------------------------------------------
# User input section
# ------------------------------------------------

st.subheader("Enter Your Trip Details")

col1, col2 = st.columns(2)

with col1:
    st.markdown("**Pickup Location**")

    pickup_lat = st.number_input(
        "Pickup Latitude",
        value=40.7580,
        format="%.6f"
    )

    pickup_lon = st.number_input(
        "Pickup Longitude",
        value=-73.9855,
        format="%.6f"
    )

with col2:
    st.markdown("**Drop-off Location**")

    dropoff_lat = st.number_input(
        "Drop-off Latitude",
        value=40.7306,
        format="%.6f"
    )

    dropoff_lon = st.number_input(
        "Drop-off Longitude",
        value=-73.9352,
        format="%.6f"
    )

st.markdown("**Trip Information**")

pickup_date = st.date_input("Pickup Date")
pickup_time = st.time_input("Pickup Time")

passenger_count = st.selectbox(
    "Number of Passengers",
    options=[1, 2, 3, 4, 5, 6]
)

# ------------------------------------------------
# Prediction button
# ------------------------------------------------

if st.button("Predict Taxi Fare", type="primary"):

    if not (
        -90 <= pickup_lat <= 90
        and -90 <= dropoff_lat <= 90
        and -180 <= pickup_lon <= 180
        and -180 <= dropoff_lon <= 180
    ):
        st.error("Please enter valid geographic coordinates.")

    elif (
        pickup_lat == dropoff_lat
        and pickup_lon == dropoff_lon
    ):
        st.error("Pickup and drop-off locations must differ.")

    else:
        try:
            with st.spinner("Predicting your taxi fare..."):

                model, scaler, feature_columns = load_model()

                pickup_datetime = pd.Timestamp.combine(
                    pickup_date, pickup_time
                )

                predicted_fare, distance = predict_fare(
                    model,
                    scaler,
                    feature_columns,
                    pickup_lat,
                    pickup_lon,
                    dropoff_lat,
                    dropoff_lon,
                    pickup_datetime,
                    passenger_count
                )

            st.success("Fare prediction completed!")

            st.metric(
                "Estimated Taxi Fare",
                f"${predicted_fare:.2f}"
            )

            st.metric(
                "Estimated Straight-line Distance",
                f"{distance:.2f} km"
            )

            st.caption(
                "This is a machine-learning estimate, "
                "not an official taxi quote. Actual fares "
                "may differ due to traffic, route, tolls, "
                "and applicable charges."
            )

        except Exception as error:
            st.error(f"Prediction could not be completed: {error}")

# ------------------------------------------------
# Footer
# ------------------------------------------------

st.divider()

st.caption(
    "NYC Taxi Fare Prediction | Deep Feedforward "
    "Neural Network | PyTorch"
)
