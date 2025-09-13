# app.py
import os
import json
import joblib
import numpy as np
import pandas as pd
import dash
from dash import dcc, html, Input, Output, State

# -------------------------------
# Paths for pipeline and assets
# -------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "deploy_assets", "best_model_pipeline.joblib")
ASSETS_PATH = os.path.join(BASE_DIR, "deploy_assets", "assets.json")

# -------------------------------
# Load model pipeline
# -------------------------------
if os.path.exists(MODEL_PATH):
    model = joblib.load(MODEL_PATH)
else:
    raise FileNotFoundError(f"Model file not found at {MODEL_PATH}")

# -------------------------------
# Load assets (feature metadata)
# -------------------------------
if os.path.exists(ASSETS_PATH):
    with open(ASSETS_PATH, "r") as f:
        assets = json.load(f)
        features = assets.get("features", [])
        num_cols = assets.get("num_cols", [])
        cat_cols = assets.get("cat_cols", [])
else:
    raise FileNotFoundError(f"Assets file not found at {ASSETS_PATH}")

# -------------------------------
# Optional: define dropdown options for categorical features
# -------------------------------
# Ideally, store the unique values in assets.json or compute from training data
cat_options = {
    "fuel": ["Petrol", "Diesel", "Electric"],
    "seller_type": ["Individual", "Dealer", "Trustmark Dealer"],
    "transmission": ["Manual", "Automatic"],
    "brand": ["Maruti", "Hyundai", "Honda", "Toyota", "Ford"]  # expand as needed
}

# -------------------------------
# Initialize Dash app
# -------------------------------
app = dash.Dash(__name__)
app.title = "Car Price Predictor"


# Function to dynamically create input fields
def create_input_fields():
    fields = []
    for col in features:
        if col in num_cols:
            fields.append(html.Div([
                html.Label(f"{col}:"),
                dcc.Input(id=f"input-{col}", type="number", step=1)
            ]))
        else:
            # Use dropdown for categorical columns
            options = cat_options.get(col, [])
            fields.append(html.Div([
                html.Label(f"{col}:"),
                dcc.Dropdown(
                    id=f"input-{col}",
                    options=[{'label': opt, 'value': opt} for opt in options],
                    value=options[0] if options else ""
                )
            ]))
    return fields

# -------------------------------
# Layout
# -------------------------------
app.layout = html.Div([
    html.Nav([
        html.H2("Chacky Car Price Prediction 2.0", style={"margin": "10px"})
    ], style={"backgroundColor": "#4CAF50", "color": "white", "padding": "10px"}),

    # Add this in your app.layout before the input fields or at the top
    html.Div([
        html.H3("How to Use the Car Price Predictor:"),
        html.Ul([
            html.Li("Enter the car details in the fields below. You can skip any field; defaults will be used."),
            html.Li("For numeric fields like year, km_driven, mileage, engine, max_power, seats, enter numbers."),
            html.Li("For categorical fields like fuel, transmission, seller_type, brand, enter the text (e.g., 'Petrol', 'Manual', 'Dealer')."),
            html.Li("Click the 'Predict Price' button to get the estimated car price."),
            html.Li("The predicted price is based on a machine learning model trained on a cleaned dataset of used cars.")
        ]),
        html.Br(),
        html.H4("Why this model is better than the previous one:"),
        html.Ul([
            html.Li("Uses Xavier weight initialization for better convergence compared to zeros."),
            html.Li("Supports momentum in gradient descent, which helps faster and more stable training."),
            html.Li("Includes polynomial, Lasso, Ridge, and normal regression with cross-validation to select the best."),
            html.Li("Outputs feature importance so you know which car features influence the price most."),
            html.Li("Handles missing fields using imputation, making the app robust for incomplete input."),
            html.Li("Target variable (selling price) is log-transformed for stable predictions, then converted back for user-friendly output.")
        ]),
        html.Hr()
    ], style={"padding": "15px", "backgroundColor": "#f9f9f9", "border": "1px solid #ddd"}),

    html.Div([
        html.H3("Enter Car Features:"),
        html.Div(create_input_fields()),
        html.Br(),
        html.Button("Predict Price", id="predict-button", n_clicks=0),
        html.Br(), html.Br(),
        html.Div(id="prediction-output", style={"fontSize": "20px", "fontWeight": "bold"})
    ], style={"padding": "20px"})
])

# -------------------------------
# Callback for prediction
# -------------------------------
@app.callback(
    Output("prediction-output", "children"),
    Input("predict-button", "n_clicks"),
    [State(f"input-{col}", "value") for col in features]
)
def predict_car_price(n_clicks, *values):
    if n_clicks == 0:
        return ""
    try:
        # Convert user input into DataFrame
        user_input = dict(zip(features, values))
        df_input = pd.DataFrame([user_input], columns=features)

        # Predict using full pipeline
        y_pred_log = model.predict(df_input)
        y_pred = np.exp(y_pred_log)  # exponentiate since model trained on log

        return f"Predicted Car Price: ₹{y_pred[0]:,.0f}"
    except Exception as e:
        return f"Error in prediction: {str(e)}"

# -------------------------------
# Run Dash server
# -------------------------------
if __name__ == "__main__":
    app.run(debug=True)
