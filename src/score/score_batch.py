import os
import pandas as pd
import joblib

DATA_PATH = "data/bank_marketing_data.csv"
MODEL_PATH = "models/model.pkl"
OUTPUT_PATH = "outputs/predictions.csv"

print("Loading model...")
model = joblib.load(MODEL_PATH)

print("Loading data...")
df = pd.read_csv(DATA_PATH, sep=";")

data = df.copy()

print("Preparing features...")
if "y" in df.columns:
    df = df.drop(columns=["y"])

print("Running predictions...")
predictions = model.predict(df)
probabilities = model.predict_proba(df)[:, 1]

data["prediction"] = predictions
data["propensity_score"] = probabilities

os.makedirs("outputs", exist_ok=True)

print("Saving results...")
data.to_csv(OUTPUT_PATH, index=False)

print("SCORING COMPLETE")
print(f"Predictions saved to: {OUTPUT_PATH}")