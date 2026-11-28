"""Build static GitHub Pages bundle in ./docs from the FastAPI dashboard."""

import asyncio
import json
import re
import shutil
from pathlib import Path

from fastapi.responses import JSONResponse

import dashboard

PROJECT_DIR = Path(__file__).resolve().parent
TEMPLATES_DIR = PROJECT_DIR / "dashboard" / "templates"
STATIC_DIR = PROJECT_DIR / "dashboard" / "static"
DOCS_DIR = PROJECT_DIR / "docs"
DOCS_API_DIR = DOCS_DIR / "api"
DOCS_STATIC_DIR = DOCS_DIR / "static"

RIVERS = ("han", "jin")
SEMANTIC_TASKS = (
    "DO_FORECASTING",
    "GENERAL_MONITORING",
    "POLLUTION_ASSESSMENT",
    "TURBIDITY_FORECASTING",
    "WATER_QUALITY_RISK",
)


def unwrap_payload(result):
    if isinstance(result, JSONResponse):
        return json.loads(result.body.decode("utf-8"))
    return result


def write_json(relative_path: str, payload) -> None:
    target = DOCS_API_DIR / relative_path
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "w", encoding="utf-8") as fh:
        json.dump(unwrap_payload(payload), fh, ensure_ascii=False, separators=(",", ":"))


async def export_api_snapshots() -> None:
    write_json("health.json", await dashboard.health())
    write_json("thresholds.json", await dashboard.get_thresholds())
    write_json("processes.json", await dashboard.process_status())
    write_json("mqtt/status.json", await dashboard.mqtt_status())

    for river in RIVERS:
        write_json(f"live-state/{river}.json", await dashboard.get_live_state(river))
        write_json(f"state/{river}.json", await dashboard.get_state(river))
        write_json(f"anomaly/{river}.json", await dashboard.get_anomaly(river))
        write_json(f"security/{river}.json", await dashboard.get_security(river))
        write_json(f"mqtt/data/{river}.json", await dashboard.get_mqtt_data(river))

        for task in SEMANTIC_TASKS:
            write_json(
                f"semantic/{river}/{task}.json",
                await dashboard.get_semantic(river, task=task),
            )
            write_json(
                f"semantic-stream/{river}/{task}.json",
                await dashboard.get_semantic_stream(river, task=task),
            )


def transform_html(html: str) -> str:
    # Convert absolute routes to relative GitHub Pages links
    html = re.sub(r'href="/static/style\.css([^"]*)"', r'href="static/style.css\1"', html)
    html = html.replace('href="/"', 'href="index.html"')
    html = html.replace('href="/semantic"', 'href="semantic.html"')
    html = html.replace('href="/mqtt"', 'href="mqtt.html"')
    html = html.replace('href="/security"', 'href="security.html"')

    adapter_tag = '    <script src="static/pages-adapter.js"></script>\n'
    if "pages-adapter.js" not in html:
        html = html.replace("<head>", "<head>\n" + adapter_tag, 1)

    return html


def build_static_pages() -> None:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_STATIC_DIR.mkdir(parents=True, exist_ok=True)

    # Disable Jekyll on GitHub Pages
    (DOCS_DIR / ".nojekyll").write_text("", encoding="utf-8")

    # Copy CSS
    shutil.copy2(STATIC_DIR / "style.css", DOCS_STATIC_DIR / "style.css")

    # Transform HTML templates
    for name in ("index.html", "semantic.html", "mqtt.html", "security.html"):
        raw_html = (TEMPLATES_DIR / name).read_text(encoding="utf-8")
        (DOCS_DIR / name).write_text(transform_html(raw_html), encoding="utf-8")


def main() -> None:
    build_static_pages()
    asyncio.run(export_api_snapshots())
    print(f"Static GitHub Pages bundle generated in: {DOCS_DIR}")


if __name__ == "__main__":
    main()
