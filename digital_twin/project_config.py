from pathlib import Path


# ============================================================
# WQMS DIGITAL TWIN - PROJECT PATH CONFIGURATION
# ============================================================

# Project root:
# This file is located inside:
#     WQMS Digital Twin/digital_twin/project_config.py
#
# Therefore, parent.parent gives:
#     WQMS Digital Twin/

PROJECT_DIR = Path(__file__).resolve().parent.parent

# Main directories
DATA_DIR = PROJECT_DIR / "data"
MODELS_DIR = PROJECT_DIR / "models"
RESULTS_DIR = PROJECT_DIR / "results"
DIGITAL_TWIN_DIR = PROJECT_DIR / "digital_twin"

# Frequently used subdirectories
SECURITY_MODELS_DIR = DIGITAL_TWIN_DIR / "security_models"
MQTT_LOG_DIR = DIGITAL_TWIN_DIR / "mqtt_logs"

# Dataset files
HAN_DATA_PATH = DATA_DIR / "Han_River_processed.csv"
JIN_DATA_PATH = DATA_DIR / "Jin_River_processed.csv"


def ensure_directories():
    """
    Create runtime directories if they do not already exist.
    """
    DIGITAL_TWIN_DIR.mkdir(parents=True, exist_ok=True)
    SECURITY_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    MQTT_LOG_DIR.mkdir(parents=True, exist_ok=True)


if __name__ == "__main__":
    print("=" * 60)
    print("WQMS DIGITAL TWIN - PATH CONFIGURATION")
    print("=" * 60)

    print(f"Project directory : {PROJECT_DIR}")
    print(f"Data directory    : {DATA_DIR}")
    print(f"Models directory  : {MODELS_DIR}")
    print(f"Results directory : {RESULTS_DIR}")
    print(f"Digital Twin dir  : {DIGITAL_TWIN_DIR}")