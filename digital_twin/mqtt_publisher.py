from pathlib import Path
import os
import json
import time
import math

import pandas as pd
import paho.mqtt.client as mqtt


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = os.path.join(PROJECT_DIR, "data")
CONFIG_PATH = os.path.join(
    PROJECT_DIR,
    "digital_twin",
    "mqtt_config.json"
)


# ============================================================
# CONFIGURATION
# ============================================================

PARAMETERS = [
    "WT",
    "pH",
    "DO",
    "CODMn",
    "NH3-N",
    "TP",
    "TN",
    "EC",
    "Turbidity"
]

MAX_CYCLES = 10000
INTERVAL = 2.0


# ============================================================
# LOAD MQTT CONFIGURATION
# ============================================================

with open(CONFIG_PATH, "r", encoding="utf-8") as f:
    MQTT_CONFIG = json.load(f)


BROKER = MQTT_CONFIG["broker"]
PORT = MQTT_CONFIG["port"]
KEEPALIVE = MQTT_CONFIG.get("keepalive", 60)

TOPICS = MQTT_CONFIG["topics"]

QOS = MQTT_CONFIG.get("qos", 1)
RETAIN = MQTT_CONFIG.get("retain", False)


# ============================================================
# MQTT CALLBACKS
# ============================================================

def on_connect(client, userdata, flags, rc):
    if rc == 0:
        print("Connected to MQTT broker")
        print(f"Broker : {BROKER}:{PORT}")
    else:
        print(f"MQTT connection failed. Return code: {rc}")


def on_disconnect(client, userdata, rc):
    print(f"Disconnected from MQTT broker. Return code: {rc}")


# ============================================================
# DATASET LOADING
# ============================================================

def load_dataset(dataset):
    """
    Load and validate a river dataset.

    Invalid rows containing NaN, +inf or -inf in any of the
    required water-quality parameters are removed.
    """

    filename = f"{dataset}_River_processed.csv"
    filepath = os.path.join(DATA_DIR, filename)

    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"Dataset not found: {filepath}"
        )

    print()
    print("=" * 60)
    print(f"Loading {dataset} River dataset")
    print(f"File: {filepath}")
    print("=" * 60)

    df = pd.read_csv(filepath)

    # --------------------------------------------------------
    # Check required columns
    # --------------------------------------------------------

    missing_columns = [
        parameter
        for parameter in PARAMETERS
        if parameter not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"{dataset} dataset is missing required columns: "
            f"{missing_columns}"
        )

    original_rows = len(df)

    # --------------------------------------------------------
    # Convert required columns to numeric
    # --------------------------------------------------------

    for parameter in PARAMETERS:
        df[parameter] = pd.to_numeric(
            df[parameter],
            errors="coerce"
        )

    # --------------------------------------------------------
    # Identify invalid rows
    # --------------------------------------------------------

    valid_mask = df[PARAMETERS].notna().all(axis=1)

    for parameter in PARAMETERS:
        valid_mask &= df[parameter].apply(math.isfinite)

    invalid_count = int((~valid_mask).sum())

    # --------------------------------------------------------
    # Remove invalid rows
    # --------------------------------------------------------

    df = df.loc[valid_mask].reset_index(drop=True)

    print(f"Original rows : {original_rows}")
    print(f"Valid rows    : {len(df)}")
    print(f"Skipped rows  : {invalid_count}")

    if invalid_count > 0:
        print(
            f"WARNING: {invalid_count} invalid rows were removed "
            f"from the {dataset} stream."
        )

    if len(df) == 0:
        raise ValueError(
            f"No valid rows remain in {dataset} dataset."
        )

    print(f"{dataset} dataset ready for MQTT streaming.")

    return df


# ============================================================
# MESSAGE CREATION
# ============================================================

def create_message(dataset, row, sequence):
    """
    Create one MQTT telemetry message.

    Returns None if any required value is invalid.
    """

    telemetry = {}

    # --------------------------------------------------------
    # Validate all water-quality parameters
    # --------------------------------------------------------

    for parameter in PARAMETERS:

        value = row[parameter]

        try:
            value = float(value)
        except (TypeError, ValueError):
            print(
                f"[SKIP] Invalid {parameter} value "
                f"for {dataset}, sequence {sequence}"
            )
            return None

        if not math.isfinite(value):
            print(
                f"[SKIP] Non-finite {parameter} value "
                f"for {dataset}, sequence {sequence}: {value}"
            )
            return None

        telemetry[parameter] = value

    # --------------------------------------------------------
    # Timestamp
    # --------------------------------------------------------

    timestamp = None

    if "timestamp" in row.index:
        if pd.notna(row["timestamp"]):
            timestamp = str(row["timestamp"])

    if timestamp is None:
        timestamp = pd.Timestamp.now().isoformat()

    # --------------------------------------------------------
    # Complete message
    # --------------------------------------------------------

    message = {
        "dataset": dataset,
        "source": "public_dataset_simulator",
        "sequence": sequence,
        "timestamp": timestamp,
        "telemetry": telemetry
    }

    return message


# ============================================================
# PUBLISH MESSAGE
# ============================================================

def publish_message(client, dataset, row, sequence):
    """
    Create and publish one telemetry message.

    Returns True if published successfully.
    Returns False if the row was invalid.
    """

    message = create_message(
        dataset,
        row,
        sequence
    )

    # Invalid message
    if message is None:
        return False

    # --------------------------------------------------------
    # JSON serialization
    # --------------------------------------------------------

    try:
        payload = json.dumps(
            message,
            allow_nan=False
        )
    except ValueError as e:
        print(
            f"[ERROR] JSON serialization failed for "
            f"{dataset}, sequence {sequence}: {e}"
        )
        return False

    # --------------------------------------------------------
    # MQTT topic
    # --------------------------------------------------------
    # mqtt_config.json uses lowercase keys:
    # "han" and "jin"
    #
    # The rest of the program uses:
    # "Han" and "Jin"
    #
    # Convert here so both conventions work.

    topic = TOPICS[dataset.lower()]

    # --------------------------------------------------------
    # Publish
    # --------------------------------------------------------

    result = client.publish(
        topic,
        payload,
        qos=QOS,
        retain=RETAIN
    )

    if result.rc != mqtt.MQTT_ERR_SUCCESS:
        print(
            f"[ERROR] MQTT publish failed for "
            f"{dataset}, sequence {sequence}. "
            f"Return code: {result.rc}"
        )
        return False

    print(
        f"[MQTT] {dataset:<4} | "
        f"Seq: {sequence:<5} | "
        f"Topic: {topic}"
    )

    return True


# ============================================================
# MAIN
# ============================================================

def main():

    print()
    print("=" * 70)
    print("WQMS MQTT PUBLIC DATASET SIMULATOR")
    print("=" * 70)

    print(f"Broker      : {BROKER}:{PORT}")
    print(f"QoS         : {QOS}")
    print(f"Retain      : {RETAIN}")
    print(f"Interval    : {INTERVAL} seconds")
    print(f"Max cycles  : {MAX_CYCLES}")
    print("=" * 70)

    # --------------------------------------------------------
    # Load datasets
    # --------------------------------------------------------

    han_df = load_dataset("Han")
    jin_df = load_dataset("Jin")

    # --------------------------------------------------------
    # Create MQTT client
    # --------------------------------------------------------

    client = mqtt.Client(
        mqtt.CallbackAPIVersion.VERSION1
    )

    client.on_connect = on_connect
    client.on_disconnect = on_disconnect

    # --------------------------------------------------------
    # Connect
    # --------------------------------------------------------

    print()
    print("Connecting to MQTT broker...")

    client.connect(
        BROKER,
        PORT,
        KEEPALIVE
    )

    client.loop_start()

    # Give the client time to establish connection
    time.sleep(1)

    # --------------------------------------------------------
    # Streaming
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("STARTING MQTT STREAM")
    print("=" * 70)

    han_index = 0
    jin_index = 0

    han_sequence = 0
    jin_sequence = 0

    try:

        for cycle in range(MAX_CYCLES):

            # =================================================
            # HAN
            # =================================================

            han_row = han_df.iloc[
                han_index % len(han_df)
            ]

            publish_message(
                client,
                "Han",
                han_row,
                han_sequence
            )

            han_index += 1
            han_sequence += 1

            # =================================================
            # JIN
            # =================================================

            jin_row = jin_df.iloc[
                jin_index % len(jin_df)
            ]

            publish_message(
                client,
                "Jin",
                jin_row,
                jin_sequence
            )

            jin_index += 1
            jin_sequence += 1

            # =================================================
            # Cycle information
            # =================================================

            print(
                f"[CYCLE {cycle + 1}/{MAX_CYCLES}] "
                f"Han seq={han_sequence - 1}, "
                f"Jin seq={jin_sequence - 1}"
            )

            time.sleep(INTERVAL)

    except KeyboardInterrupt:

        print()
        print("=" * 70)
        print("MQTT STREAM STOPPED BY USER")
        print("=" * 70)

    finally:

        print()
        print("Stopping MQTT client...")

        client.loop_stop()
        client.disconnect()

        print("MQTT publisher stopped.")


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()