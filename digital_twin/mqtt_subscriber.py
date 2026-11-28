from pathlib import Path
"""
============================================================
WQMS Digital Twin
MQTT Telemetry Subscriber
============================================================

Purpose:
    Receive real-time water-quality telemetry from MQTT.

Current:
    Public dataset simulator

Future:
    ESP32 physical sensor node

The subscriber currently validates and stores incoming
telemetry. The next integration step will connect this
stream directly to the Digital Twin processing pipeline.

============================================================
"""

import os
import json
import csv
from datetime import datetime

import paho.mqtt.client as mqtt


# ============================================================
# 1. PATHS
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

CONFIG_PATH = os.path.join(
    PROJECT_DIR,
    "digital_twin",
    "mqtt_config.json"
)

LOG_DIR = os.path.join(
    PROJECT_DIR,
    "digital_twin",
    "mqtt_logs"
)

os.makedirs(
    LOG_DIR,
    exist_ok=True
)


# ============================================================
# 2. PARAMETERS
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


# ============================================================
# 3. CONFIGURATION
# ============================================================

with open(
    CONFIG_PATH,
    "r"
) as file:

    CONFIG = json.load(file)


BROKER = CONFIG["broker"]
PORT = CONFIG["port"]
KEEPALIVE = CONFIG["keepalive"]

TOPICS = CONFIG["topics"]

QOS = CONFIG.get(
    "qos",
    1
)


# ============================================================
# 4. VALIDATE TELEMETRY
# ============================================================

def validate_message(
    message
):

    if not isinstance(
        message,
        dict
    ):

        return False, "Message is not a JSON object"

    if "telemetry" not in message:

        return False, "Missing telemetry field"

    telemetry = message[
        "telemetry"
    ]

    missing = [
        parameter
        for parameter in PARAMETERS
        if parameter not in telemetry
    ]

    if missing:

        return False, (
            f"Missing parameters: {missing}"
        )

    return True, "OK"


# ============================================================
# 5. SAVE TELEMETRY
# ============================================================

def save_telemetry(
    dataset,
    message
):

    filename = (
        f"{dataset.lower()}_mqtt_stream.csv"
    )

    path = os.path.join(
        LOG_DIR,
        filename
    )

    telemetry = message[
        "telemetry"
    ]

    file_exists = os.path.exists(
        path
    )

    row = {

        "received_at":
            datetime.now().isoformat(),

        "dataset":
            dataset,

        "source":
            message.get(
                "source"
            ),

        "sequence":
            message.get(
                "sequence"
            ),

        "timestamp":
            message.get(
                "timestamp"
            ),

    }

    for parameter in PARAMETERS:

        row[parameter] = telemetry[
            parameter
        ]

    with open(
        path,
        "a",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=row.keys()
        )

        if not file_exists:

            writer.writeheader()

        writer.writerow(
            row
        )


# ============================================================
# 6. MQTT CONNECT CALLBACK
# ============================================================

def on_connect(
    client,
    userdata,
    flags,
    reason_code,
    properties=None
):

    print("\n")
    print("=" * 70)

    print(
        "CONNECTED TO MQTT BROKER"
    )

    print(
        f"Broker: {BROKER}:{PORT}"
    )

    print("=" * 70)

    for dataset, topic in TOPICS.items():

        client.subscribe(
            topic,
            qos=QOS
        )

        print(
            f"Subscribed: {topic}"
        )


# ============================================================
# 7. MQTT MESSAGE CALLBACK
# ============================================================

def on_message(
    client,
    userdata,
    msg
):

    try:

        payload = msg.payload.decode(
            "utf-8"
        )

        message = json.loads(
            payload
        )

        valid, reason = (
            validate_message(
                message
            )
        )

        if not valid:

            print(
                f"[INVALID] "
                f"{reason}"
            )

            return

        dataset = str(
            message.get(
                "dataset",
                "unknown"
            )
        )

        telemetry = message[
            "telemetry"
        ]

        print("\n")
        print(
            f"[MQTT RECEIVED] "
            f"{dataset}"
        )

        print(
            f"Topic: {msg.topic}"
        )

        print(
            f"Sequence: "
            f"{message.get('sequence')}"
        )

        print(
            f"Timestamp: "
            f"{message.get('timestamp')}"
        )

        print(
            f"WT={telemetry['WT']:.3f} | "
            f"pH={telemetry['pH']:.3f} | "
            f"DO={telemetry['DO']:.3f}"
        )

        print(
            f"CODMn={telemetry['CODMn']:.3f} | "
            f"NH3-N={telemetry['NH3-N']:.3f} | "
            f"TP={telemetry['TP']:.3f}"
        )

        print(
            f"TN={telemetry['TN']:.3f} | "
            f"EC={telemetry['EC']:.3f} | "
            f"Turbidity={telemetry['Turbidity']:.3f}"
        )

        save_telemetry(
            dataset,
            message
        )

    except Exception as error:

        print(
            f"[ERROR] "
            f"Could not process message: "
            f"{error}"
        )


# ============================================================
# 8. MAIN
# ============================================================

def main():

    client = mqtt.Client(
        mqtt.CallbackAPIVersion.VERSION2,
        client_id="wqms_digital_twin_subscriber"
    )

    client.on_connect = on_connect

    client.on_message = on_message

    print(
        f"Connecting to "
        f"{BROKER}:{PORT} ..."
    )

    client.connect(
        BROKER,
        PORT,
        KEEPALIVE
    )

    try:

        client.loop_forever()

    except KeyboardInterrupt:

        print(
            "\nSubscriber stopped."
        )

        client.disconnect()


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()
