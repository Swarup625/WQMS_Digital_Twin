(function () {
    "use strict";

    const originalFetch = window.fetch.bind(window);

    const demoState = {
        mqttRunning: false,
        processes: {
            twin: { running: false },
            anomaly: { running: false },
            security: { running: false },
            mqtt_publisher: { running: false },
            mqtt_twin_bridge: { running: false }
        }
    };

    function jsonResponse(payload, status = 200) {
        return new Response(JSON.stringify(payload), {
            status,
            headers: { "Content-Type": "application/json; charset=utf-8" }
        });
    }

    function resolveStaticApiPath(pathname, searchParams) {
        if (pathname === "/api/health") {
            return "./api/health.json";
        }
        if (pathname === "/api/thresholds") {
            return "./api/thresholds.json";
        }

        const liveMatch = pathname.match(/^\/api\/live-state\/(han|jin)$/i);
        if (liveMatch) {
            return `./api/live-state/${liveMatch[1].toLowerCase()}.json`;
        }

        const stateMatch = pathname.match(/^\/api\/state\/(han|jin)$/i);
        if (stateMatch) {
            return `./api/state/${stateMatch[1].toLowerCase()}.json`;
        }

        const anomalyMatch = pathname.match(/^\/api\/anomaly\/(han|jin)$/i);
        if (anomalyMatch) {
            return `./api/anomaly/${anomalyMatch[1].toLowerCase()}.json`;
        }

        const securityMatch = pathname.match(/^\/api\/security\/(han|jin)$/i);
        if (securityMatch) {
            return `./api/security/${securityMatch[1].toLowerCase()}.json`;
        }

        const mqttDataMatch = pathname.match(/^\/api\/mqtt\/data\/(han|jin)$/i);
        if (mqttDataMatch) {
            return `./api/mqtt/data/${mqttDataMatch[1].toLowerCase()}.json`;
        }

        const semanticStreamMatch = pathname.match(/^\/api\/semantic-stream\/(han|jin)$/i);
        if (semanticStreamMatch) {
            const task = (searchParams.get("task") || "DO_FORECASTING").toUpperCase();
            return `./api/semantic-stream/${semanticStreamMatch[1].toLowerCase()}/${encodeURIComponent(task)}.json`;
        }

        const semanticMatch = pathname.match(/^\/api\/semantic\/(han|jin)$/i);
        if (semanticMatch) {
            const task = (searchParams.get("task") || "DO_FORECASTING").toUpperCase();
            return `./api/semantic/${semanticMatch[1].toLowerCase()}/${encodeURIComponent(task)}.json`;
        }

        return null;
    }

    window.fetch = async function (input, init = {}) {
        const rawUrl = typeof input === "string" ? input : (input && input.url) || "";
        const method = ((init && init.method) || (input && input.method) || "GET").toUpperCase();

        let parsed;
        try {
            parsed = new URL(rawUrl, window.location.href);
        } catch {
            return originalFetch(input, init);
        }

        // Normalize paths whether hosted at "/" or "/<repo-name>/"
        const apiIndex = parsed.pathname.indexOf("/api/");
        if (apiIndex === -1) {
            return originalFetch(input, init);
        }

        const apiPath = parsed.pathname.slice(apiIndex);

        if (method === "POST") {
            if (apiPath === "/api/mqtt/start") {
                demoState.mqttRunning = true;
                demoState.processes.mqtt_publisher.running = true;
                demoState.processes.mqtt_twin_bridge.running = true;
                return jsonResponse({
                    success: true,
                    message: "Static Demo Mode: displaying recorded MQTT telemetry stream."
                });
            }
            if (apiPath === "/api/mqtt/stop") {
                demoState.mqttRunning = false;
                demoState.processes.mqtt_publisher.running = false;
                demoState.processes.mqtt_twin_bridge.running = false;
                return jsonResponse({
                    success: true,
                    message: "Static Demo Mode: simulated MQTT stream stopped."
                });
            }
            const runMatch = apiPath.match(/^\/api\/run\/(twin|anomaly|security|semantic)$/);
            if (runMatch) {
                return jsonResponse({
                    success: true,
                    message: `Static Demo Mode: showing pre-computed ${runMatch[1]} results (run dashboard.py locally for live execution).`
                });
            }
            return jsonResponse({
                success: false,
                message: "Live server actions require running dashboard.py locally."
            }, 200);
        }

        if (apiPath === "/api/mqtt/status") {
            return jsonResponse({
                publisher_running: demoState.mqttRunning,
                bridge_running: demoState.mqttRunning,
                mode: "static_demo"
            });
        }

        if (apiPath === "/api/processes") {
            return jsonResponse(demoState.processes);
        }

        const staticTarget = resolveStaticApiPath(apiPath, parsed.searchParams);
        if (staticTarget) {
            return originalFetch(staticTarget, {
                method: "GET",
                cache: "default"
            });
        }

        return originalFetch(input, init);
    };

    function injectDemoBanner() {
        if (document.getElementById("gh-pages-demo-banner")) {
            return;
        }
        const banner = document.createElement("div");
        banner.id = "gh-pages-demo-banner";
        banner.style.cssText = [
            "position: relative",
            "z-index: 9999",
            "display: flex",
            "align-items: center",
            "justify-content: space-between",
            "gap: 12px",
            "padding: 8px 16px",
            "background: rgba(8, 25, 48, 0.92)",
            "border-bottom: 1px solid rgba(56, 189, 248, 0.28)",
            "color: #cfe8ff",
            "font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif",
            "font-size: 12.5px"
        ].join(";");
        banner.innerHTML =
            '<span><strong style="color:#38bdf8;">GitHub Pages Static Demo</strong> — Showing pre-computed Digital Twin, Semantic Communication, MQTT Telemetry, and Hybrid Security results. Run <code>uvicorn dashboard:app</code> locally for live Python/MQTT execution.</span>' +
            '<button type="button" aria-label="Dismiss banner" style="background:rgba(56,189,248,0.12);border:1px solid rgba(56,189,248,0.35);color:#7dd3fc;border-radius:6px;padding:3px 9px;cursor:pointer;font-size:12px;">Dismiss</button>';
        banner.querySelector("button").addEventListener("click", () => banner.remove());
        document.body.insertBefore(banner, document.body.firstChild);
    }

    if (document.readyState === "loading") {
        document.addEventListener("DOMContentLoaded", injectDemoBanner);
    } else {
        injectDemoBanner();
    }
})();
