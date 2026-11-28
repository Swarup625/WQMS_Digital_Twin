from pathlib import Path
# hybrid_security_engine.py
# AquaTwin-Secure: Isolation Forest + Temporal GRU hybrid security engine

import os
import json
import warnings
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import GRU, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

warnings.filterwarnings("ignore")

PROJECT_DIR = Path(__file__).resolve().parent.parent
TWIN_DIR = os.path.join(PROJECT_DIR, "digital_twin")
MODEL_DIR = os.path.join(TWIN_DIR, "security_models")
os.makedirs(MODEL_DIR, exist_ok=True)

PARAMETERS = ["WT", "pH", "DO", "CODMn", "NH3-N", "TP", "TN", "EC", "Turbidity"]

SEQUENCE_LENGTH = 12
IF_CONTAMINATION = 0.01
IF_N_ESTIMATORS = 200
IF_RANDOM_STATE = 42
GRU_UNITS = 32
DROPOUT = 0.20
EPOCHS = 50
BATCH_SIZE = 32
PATIENCE = 8
GRU_PERCENTILE = 99

np.random.seed(42)
tf.random.set_seed(42)


def load_replay(dataset_name, path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Replay file not found:\n{path}\nRun twin_replay.py first.")
    df = pd.read_csv(path)
    print("\n" + "=" * 70)
    print(f"LOADED REPLAY â€” {dataset_name}")
    print("=" * 70)
    print(f"Rows: {len(df)}")
    return df


def build_residual_matrix(df):
    cols = [f"{p}_residual" for p in PARAMETERS]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing residual columns: {missing}")
    x = df[cols].apply(pd.to_numeric, errors="coerce")
    x = x.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return x.to_numpy(dtype=np.float32)


def normalize_residuals(x):
    scaler = StandardScaler()
    return scaler.fit_transform(x), scaler


def train_isolation_forest(x):
    print("\n" + "=" * 70)
    print("TRAINING ISOLATION FOREST")
    print("=" * 70)
    model = IsolationForest(
        n_estimators=IF_N_ESTIMATORS,
        contamination=IF_CONTAMINATION,
        random_state=IF_RANDOM_STATE,
        n_jobs=-1,
    )
    model.fit(x)
    pred = model.predict(x)
    flags = (pred == -1).astype(int)
    scores = -model.score_samples(x)
    print(f"Isolation Forest anomalies: {int(flags.sum())}")
    return model, flags, scores


def create_sequences(x, sequence_length):
    X, y = [], []
    for i in range(sequence_length, len(x)):
        X.append(x[i-sequence_length:i])
        y.append(x[i])
    return np.asarray(X, dtype=np.float32), np.asarray(y, dtype=np.float32)


def build_gru_model(input_shape):
    model = Sequential([
        GRU(GRU_UNITS, input_shape=input_shape, return_sequences=False),
        Dropout(DROPOUT),
        Dense(GRU_UNITS, activation="relu"),
        Dense(len(PARAMETERS)),
    ])
    model.compile(optimizer="adam", loss="mse")
    return model


def train_temporal_gru(x):
    print("\n" + "=" * 70)
    print("TRAINING TEMPORAL GRU")
    print("=" * 70)

    X, y = create_sequences(x, SEQUENCE_LENGTH)
    if len(X) < 30:
        raise ValueError("Not enough replay samples for temporal GRU.")

    train_end = int(0.70 * len(X))
    val_end = int(0.85 * len(X))

    X_train, y_train = X[:train_end], y[:train_end]
    X_val, y_val = X[train_end:val_end], y[train_end:val_end]
    X_test, y_test = X[val_end:], y[val_end:]

    print(f"Training sequences: {len(X_train)}")
    print(f"Validation sequences: {len(X_val)}")
    print(f"Test sequences: {len(X_test)}")

    model = build_gru_model((X_train.shape[1], X_train.shape[2]))
    early = EarlyStopping(monitor="val_loss", patience=PATIENCE, restore_best_weights=True)

    model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=[early],
        verbose=1,
    )
    return model, X, y


def calculate_gru_residuals(model, X, y):
    pred = model.predict(X, verbose=0)
    error = np.abs(y - pred)
    norm = np.linalg.norm(error, axis=1)
    threshold = np.percentile(norm, GRU_PERCENTILE)
    flags = (norm > threshold).astype(int)
    return pred, error, norm, threshold, flags


def map_gru_results(df_length, flags, scores):
    full_flags = np.zeros(df_length, dtype=int)
    full_scores = np.zeros(df_length, dtype=float)
    n = min(len(flags), df_length - SEQUENCE_LENGTH)
    full_flags[SEQUENCE_LENGTH:SEQUENCE_LENGTH+n] = flags[:n]
    full_scores[SEQUENCE_LENGTH:SEQUENCE_LENGTH+n] = scores[:n]
    return full_flags, full_scores


def combine_detectors(df, if_flags, if_scores, gru_flags, gru_scores, gru_threshold):
    result = df.copy()
    result["isolation_forest_flag"] = if_flags
    result["isolation_forest_score"] = if_scores
    result["temporal_gru_flag"] = gru_flags
    result["temporal_gru_score"] = gru_scores

    result["security_decision"] = np.where(
        (result["isolation_forest_flag"] == 1) |
        (result["temporal_gru_flag"] == 1),
        "REJECT",
        "ACCEPT",
    )
    result["security_alert"] = (result["security_decision"] == "REJECT").astype(int)

    def source(row):
        a = row["isolation_forest_flag"] == 1
        b = row["temporal_gru_flag"] == 1
        if a and b:
            return "ISOLATION_FOREST+TEMPORAL_GRU"
        if a:
            return "ISOLATION_FOREST"
        if b:
            return "TEMPORAL_GRU"
        return "NONE"

    result["detector_source"] = result.apply(source, axis=1)
    normalized = result["temporal_gru_score"] / max(gru_threshold, 1e-12)
    result["combined_security_score"] = np.maximum(
        result["isolation_forest_score"], normalized
    )
    return result


def save_models(dataset_name, isolation_forest, gru_model, scaler):
    import joblib
    prefix = dataset_name.lower()
    if_path = os.path.join(MODEL_DIR, f"{prefix}_isolation_forest.pkl")
    gru_path = os.path.join(MODEL_DIR, f"{prefix}_temporal_gru.keras")
    scaler_path = os.path.join(MODEL_DIR, f"{prefix}_residual_scaler.npz")
    joblib.dump(isolation_forest, if_path)
    gru_model.save(gru_path)
    np.savez(scaler_path, mean=scaler.mean_, scale=scaler.scale_)
    print("\nSecurity models saved:")
    print(if_path)
    print(gru_path)
    print(scaler_path)


def generate_summary(result, dataset_name, gru_threshold):
    total = len(result)
    if_count = int(result["isolation_forest_flag"].sum())
    gru_count = int(result["temporal_gru_flag"].sum())
    reject_count = int(result["security_alert"].sum())
    both = int(((result["isolation_forest_flag"] == 1) &
                (result["temporal_gru_flag"] == 1)).sum())
    return {
        "dataset": dataset_name,
        "total_rows": int(total),
        "isolation_forest_alerts": if_count,
        "temporal_gru_alerts": gru_count,
        "both_detectors_alert": both,
        "accept_count": int(total - reject_count),
        "reject_count": reject_count,
        "reject_percentage": float(100 * reject_count / max(total, 1)),
        "temporal_gru_threshold": float(gru_threshold),
        "decision_logic": "REJECT if Isolation Forest OR Temporal GRU detects inconsistency",
    }


def process_dataset(dataset_name, replay_path):
    df = load_replay(dataset_name, replay_path)
    residuals = build_residual_matrix(df)
    scaled, scaler = normalize_residuals(residuals)

    isolation_forest, if_flags, if_scores = train_isolation_forest(scaled)
    gru_model, X, y = train_temporal_gru(scaled)
    _, _, error_norm, threshold, gru_flags = calculate_gru_residuals(gru_model, X, y)

    gru_full_flags, gru_full_scores = map_gru_results(
        len(df), gru_flags, error_norm
    )

    result = combine_detectors(
        df, if_flags, if_scores,
        gru_full_flags, gru_full_scores, threshold
    )

    prefix = dataset_name.lower()
    csv_path = os.path.join(TWIN_DIR, f"{prefix}_hybrid_security_results.csv")
    json_path = os.path.join(TWIN_DIR, f"{prefix}_hybrid_security_summary.json")

    result.to_csv(csv_path, index=False)

    summary = generate_summary(result, dataset_name, threshold)
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=4)

    save_models(dataset_name, isolation_forest, gru_model, scaler)

    print("\n" + "=" * 70)
    print(f"HYBRID SECURITY COMPLETE â€” {dataset_name}")
    print("=" * 70)
    print(f"Rows analysed: {len(result)}")
    print(f"Isolation Forest alerts: {summary['isolation_forest_alerts']}")
    print(f"Temporal GRU alerts: {summary['temporal_gru_alerts']}")
    print(f"Both detectors: {summary['both_detectors_alert']}")
    print(f"ACCEPT: {summary['accept_count']}")
    print(f"REJECT: {summary['reject_count']}")
    print(f"REJECT percentage: {summary['reject_percentage']:.2f}%")
    print(f"Temporal GRU threshold: {threshold:.6f}")
    print(f"Output: {csv_path}")
    print(f"Summary: {json_path}")


def main():
    print("\n" + "=" * 70)
    print("AquaTwin-Secure")
    print("HYBRID SECURITY ENGINE")
    print("Isolation Forest + Temporal GRU")
    print("=" * 70)

    han_replay = os.path.join(TWIN_DIR, "han_twin_replay.csv")
    jin_replay = os.path.join(TWIN_DIR, "jin_twin_replay.csv")

    process_dataset("Han", han_replay)
    process_dataset("Jin", jin_replay)

    config = {
        "architecture": "Isolation Forest + Temporal GRU",
        "parameters": PARAMETERS,
        "sequence_length": SEQUENCE_LENGTH,
        "isolation_forest_estimators": IF_N_ESTIMATORS,
        "isolation_forest_contamination": IF_CONTAMINATION,
        "gru_units": GRU_UNITS,
        "gru_epochs": EPOCHS,
        "gru_batch_size": BATCH_SIZE,
        "gru_threshold_percentile": GRU_PERCENTILE,
        "decision": "REJECT if Isolation Forest OR Temporal GRU detects inconsistency",
        "interpretation": (
            "REJECT indicates inconsistency with learned statistical or temporal "
            "behavior. It is a security alert, not automatic proof of an FDI attack."
        ),
    }

    config_path = os.path.join(
        TWIN_DIR, "hybrid_security_configuration.json"
    )
    with open(config_path, "w") as f:
        json.dump(config, f, indent=4)

    print("\n" + "=" * 70)
    print("ALL HYBRID SECURITY ANALYSIS COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()

