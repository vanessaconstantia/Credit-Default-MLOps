
import mlflow
import mlflow.sklearn
import pandas as pd

from src.preprocess import prepare_data

# ==========================================
# CONFIGURATION
# ==========================================

MODEL_URI = "models:/CreditDefaultBestModel/54"
DATA_PATH = "data/UCI_Credit_Card.csv"

print("=" * 50)
print("CANDIDATE MODEL VALIDATION")
print("=" * 50)

# ==========================================
# 1. LOAD CANDIDATE MODEL
# ==========================================

print("\nLoading candidate model version 54...")

model = mlflow.sklearn.load_model(MODEL_URI)

print("Candidate model loaded successfully.")

# ==========================================
# 2. LOAD DATASET
# ==========================================

print("\nLoading dataset...")

df = pd.read_csv(DATA_PATH)

print(f"Original dataset shape: {df.shape}")

# ==========================================
# 3. PREPROCESS DATA
# ==========================================

print("\nPreparing features using training pipeline...")

X, y = prepare_data(df)

print(f"Features shape: {X.shape}")
print(f"Target shape: {y.shape}")

# ==========================================
# 4. VALIDATE MODEL INPUT
# ==========================================

print("\nChecking model input compatibility...")

sample = X.head(5)

predictions = model.predict(sample)
probabilities = model.predict_proba(sample)[:, 1]

print("Input compatibility check passed.")

# ==========================================
# 5. DISPLAY PREDICTIONS
# ==========================================

print("\nPrediction results:")

for i, (prediction, probability) in enumerate(
    zip(predictions, probabilities),
    start=1
):
    print(
        f"Sample {i}: "
        f"prediction={prediction}, "
        f"probability_default={probability:.4f}"
    )

# ==========================================
# 6. VALIDATION SUMMARY
# ==========================================

print("\n" + "=" * 50)
print("VALIDATION SUMMARY")
print("=" * 50)

print("Model: CreditDefaultBestModel")
print("Candidate Version: 54")
print("Model loading: PASSED")
print("Prediction test: PASSED")
print(f"Test samples: {len(sample)}")

print("\nProduction champion was NOT modified.")
print("Candidate model validation completed.")

print("=" * 50)
