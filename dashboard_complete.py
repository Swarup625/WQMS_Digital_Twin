from pathlib import Path
import json
import os
import signal
import subprocess
import sys
import time

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates


# ============================================================
# PATHS
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent
DIGITAL_TWIN_DIR = PROJECT_DIR / "digital_twin"

DASHBOARD_DIR = PROJECT_DIR / "dashboard"
TEMPLATES_DIR = DASHBOARD_DIR / "templates"
STATIC_DIR = DASHBOARD_DIR / "static"

LOG_DIR = DIGITAL_TWIN_DIR / "dashboard_logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# FASTAPI
# ============================================================

app = FastAPI(
    title="WQMS Secure Digital Twin",
    version="1.0"
)


app.mount(
    "/static",
    StaticFiles(directory=str(STATIC_DIR)),
    name="static"
)

templates = Jinja2Templates(
    directory=str(TEMPLATES_DIR)
)


# ============================================================
# PROCESS TABLES
# ============================================================

script_processes = {
    "twin": None,
    "anomaly": None,
    "security": None,
    "semantic": None,
}

mqtt_processes = {
    "publisher": None,
    "bridge": None,
}


# ============================================================
# JSON READER
# ============================================================

def read_json(filename, retries=8, delay=0.05):

    path = DIGITAL_TWIN_DIR / filename

    if not path.exists():
        return {
            "status": "not_available",
            "message": f"{path.name} not found"
        }

    last_error = None

    for _ in range(retries):

        try:

            with open(
                path,
                "r",
                encoding="utf-8"
            ) as file:

                return json.load(file)

        except (
            json.JSONDecodeError,
            PermissionError,
            OSError
        ) as exc:

            last_error = exc
            time.sleep(delay)

    return {
        "status": "temporarily_unavailable",
        "message": (
            f"Could not read {path.name}: "
            f"{last_error}"
        )
    }


# ============================================================
# PROCESS HELPERS
# ============================================================

def process_running(process):

    return (
        process is not None
        and process.poll() is None
    )


def stop_process(process, timeout=5):

    if process is None:
        return False

    if process.poll() is not None:
        return False

    try:

        if os.name == "nt":
            process.terminate()
        else:
            process.send_signal(signal.SIGTERM)

        process.wait(timeout=timeout)
        return True

    except Exception:

        try:
            process.kill()
        except Exception:
            pass

        return True


def start_python_process(
    table,
    key,
    script_name,
    log_name
):

    existing = table.get(key)

    if process_running(existing):

        return {
            "success": True,
            "already_running": True,
            "message": f"{script_name} is already running.",
            "pid": existing.pid
        }


    script_path = DIGITAL_TWIN_DIR / script_name

    if not script_path.exists():

        return {
            "success": False,
            "message": f"Script not found: {script_path}"
        }


    log_path = LOG_DIR / log_name

    try:

        log_file = open(
            log_path,
            "a",
            encoding="utf-8",
            buffering=1
        )

        log_file.write(
            "\n\n"
            + "=" * 80
            + "\n"
            + f"STARTING {script_name}\n"
            + f"Time: {time.strftime('%Y-%m-%d %H:%M:%S')}\n"
            + "=" * 80
            + "\n"
        )

        log_file.flush()


        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"


        creationflags = 0

        if os.name == "nt":
            creationflags = subprocess.CREATE_NEW_PROCESS_GROUP


        process = subprocess.Popen(
            [
                sys.executable,
                str(script_path)
            ],
            cwd=str(PROJECT_DIR),
            stdin=subprocess.DEVNULL,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            text=True,
            env=env,
            creationflags=creationflags
        )


        table[key] = process


        return {
            "success": True,
            "already_running": False,
            "message": f"{script_name} started successfully.",
            "pid": process.pid
        }


    except Exception as exc:

        return {
            "success": False,
            "message": str(exc)
        }


def process_info(process):

    if process is None:

        return {
            "running": False,
            "pid": None,
            "return_code": None
        }


    return {
        "running": process_running(process),
        "pid": process.pid,
        "return_code": process.poll()
    }


# ============================================================
# HOME
# ============================================================

@app.get("/", response_class=HTMLResponse)
async def dashboard(request: Request):

    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={"request": request}
    )


# ============================================================
# HEALTH
# ============================================================

@app.get("/api/health")
async def health():

    return {
        "status": "running",
        "project": "WQMS Secure Digital Twin"
    }


# ============================================================
# LIVE STATE
# ============================================================

@app.get("/api/live-state/{river}")
async def get_live_state(river: str):

    river = river.lower()

    files = {
        "han": "han_live_twin_state.json",
        "jin": "jin_live_twin_state.json"
    }

    if river not in files:

        return JSONResponse(
            {
                "status": "error",
                "message": "Unknown river"
            },
            status_code=400
        )

    return read_json(files[river])


# ============================================================
# STATIC / BATCH DIGITAL TWIN STATE
# ============================================================

@app.get("/api/state/{river}")
async def get_state(river: str):

    river = river.lower()

    files = {
        "han": "han_twin_state.json",
        "jin": "jin_twin_state.json"
    }

    if river not in files:

        return JSONResponse(
            {
                "status": "error",
                "message": "Unknown river"
            },
            status_code=400
        )

    return read_json(files[river])


# ============================================================
# ANOMALY
# ============================================================

@app.get("/api/anomaly/{river}")
async def get_anomaly(river: str):

    river = river.lower()

    files = {
        "han": "han_anomaly_summary.json",
        "jin": "jin_anomaly_summary.json"
    }

    if river not in files:

        return JSONResponse(
            {
                "status": "error",
                "message": "Unknown river"
            },
            status_code=400
        )

    return read_json(files[river])


# ============================================================
# SECURITY
# ============================================================

@app.get("/api/security/{river}")
async def get_security(river: str):

    river = river.lower()

    files = {
        "han": "han_hybrid_security_summary.json",
        "jin": "jin_hybrid_security_summary.json"
    }

    if river not in files:

        return JSONResponse(
            {
                "status": "error",
                "message": "Unknown river"
            },
            status_code=400
        )

    return read_json(files[river])


# ============================================================
# SEMANTIC
# ============================================================

@app.get("/api/semantic/{river}")
async def get_semantic(river: str):

    river = river.lower()

    if river not in ("han", "jin"):

        return JSONResponse(
            {
                "status": "error",
                "message": "Unknown river"
            },
            status_code=400
        )

    path = (
        DIGITAL_TWIN_DIR
        / "semantic_results"
        / f"{river}_semantic_summary.json"
    )

    return read_json(path.relative_to(DIGITAL_TWIN_DIR))


# ============================================================
# THRESHOLDS
# ============================================================

@app.get("/api/thresholds")
async def get_thresholds():

    return read_json(
        "anomaly_thresholds.json"
    )


# ============================================================
# RUN PROGRAMS
# ============================================================

@app.post("/api/run/twin")
async def run_twin():

    return start_python_process(
        script_processes,
        "twin",
        "digital_twin_core.py",
        "twin.log"
    )


@app.post("/api/run/anomaly")
async def run_anomaly():

    return start_python_process(
        script_processes,
        "anomaly",
        "anomaly_engine.py",
        "anomaly.log"
    )


@app.post("/api/run/security")
async def run_security():

    return start_python_process(
        script_processes,
        "security",
        "hybrid_security_engine.py",
        "security.log"
    )


@app.post("/api/run/semantic")
async def run_semantic():

    return start_python_process(
        script_processes,
        "semantic",
        "semantic_demo.py",
        "semantic.log"
    )


# ============================================================
# PROCESS STATUS
# ============================================================

@app.get("/api/processes")
async def process_status():

    return {
        "twin": process_info(
            script_processes["twin"]
        ),
        "anomaly": process_info(
            script_processes["anomaly"]
        ),
        "security": process_info(
            script_processes["security"]
        ),
        "semantic": process_info(
            script_processes["semantic"]
        ),
        "mqtt_publisher": process_info(
            mqtt_processes["publisher"]
        ),
        "mqtt_twin_bridge": process_info(
            mqtt_processes["bridge"]
        )
    }


# ============================================================
# MQTT START
# ============================================================

@app.post("/api/mqtt/start")
async def start_mqtt():

    bridge = start_python_process(
        mqtt_processes,
        "bridge",
        "mqtt_twin_bridge.py",
        "bridge.log"
    )

    if not bridge["success"]:

        return {
            "success": False,
            "message": "Could not start MQTT Twin Bridge.",
            "details": {
                "bridge": bridge
            }
        }


    time.sleep(1)


    publisher = start_python_process(
        mqtt_processes,
        "publisher",
        "mqtt_publisher.py",
        "publisher.log"
    )


    if not publisher["success"]:

        return {
            "success": False,
            "message": (
                "Bridge started but MQTT publisher "
                "could not be started."
            ),
            "details": {
                "bridge": bridge,
                "publisher": publisher
            }
        }


    return {
        "success": True,
        "message": (
            "MQTT publisher and Digital Twin "
            "bridge are running."
        ),
        "details": {
            "bridge": bridge,
            "publisher": publisher
        }
    }


# ============================================================
# MQTT STOP
# ============================================================

@app.post("/api/mqtt/stop")
async def stop_mqtt():

    stopped = []


    if stop_process(
        mqtt_processes["publisher"]
    ):

        stopped.append("publisher")

    mqtt_processes["publisher"] = None


    if stop_process(
        mqtt_processes["bridge"]
    ):

        stopped.append("bridge")

    mqtt_processes["bridge"] = None


    return {
        "success": True,
        "message": (
            "MQTT publisher and Digital Twin "
            "bridge stopped."
        ),
        "stopped": stopped
    }


# ============================================================
# MQTT STATUS
# ============================================================

@app.get("/api/mqtt/status")
async def mqtt_status():

    publisher = process_running(
        mqtt_processes["publisher"]
    )

    bridge = process_running(
        mqtt_processes["bridge"]
    )

    return {
        "publisher_running": publisher,
        "bridge_running": bridge,
        "mqtt_running": publisher or bridge
    }


# ============================================================
# SHUTDOWN
# ============================================================

@app.on_event("shutdown")
def shutdown_event():

    stop_process(
        mqtt_processes["publisher"]
    )

    stop_process(
        mqtt_processes["bridge"]
    )


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    import uvicorn

    uvicorn.run(
        "dashboard:app",
        host="127.0.0.1",
        port=8000,
        reload=False
    )
