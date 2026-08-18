from __future__ import annotations

import csv
import io
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from microfluidic_eis_qc import analyze_dataset, result_rows_for_csv


ROOT = Path(__file__).resolve().parent

# The public repository intentionally ships with no bundled experimental data.
# Add local examples here only in a private working copy, or use the upload UI.
SAMPLE_DATASETS = {}

TEACHING_REGISTRY_PATH = ROOT / "public_eis_data_registry.json"
TEACHING_SUMMARY_PATH = ROOT / "public_eis_results" / "electrochemical_eis_fit_summary.csv"
TEACHING_NOTES_PATH = ROOT / "public_eis_results" / "electrochemical_eis_framework_notes.md"
TEACHING_FIGURES_PATH = ROOT / "public_eis_results" / "electrochemical_eis_figures.json"
TEACHING_NYQUIST_PATH = ROOT / "public_eis_results" / "electrochemical_eis_overview_nyquist.svg"
TEACHING_CORROSION_NYQUIST_PATH = ROOT / "public_eis_results" / "electrochemical_eis_corrosion_characteristic_shapes.svg"


def _read_csv_dicts(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def _read_text_if_exists(path: Path) -> str:
    return path.read_text(errors="ignore") if path.exists() else ""


def _teaching_payload() -> dict:
    registry = {}
    if TEACHING_REGISTRY_PATH.exists():
        registry = json.loads(TEACHING_REGISTRY_PATH.read_text())
    figure_manifest = {"figures": []}
    if TEACHING_FIGURES_PATH.exists():
        figure_manifest = json.loads(TEACHING_FIGURES_PATH.read_text())
    figures = []
    for item in figure_manifest.get("figures", []):
        figure = dict(item)
        nyquist_path = ROOT / item.get("nyquist_svg_path", "")
        bode_path = ROOT / item.get("bode_svg_path", "")
        figure["nyquist_svg"] = _read_text_if_exists(nyquist_path) if item.get("nyquist_svg_path") else ""
        figure["bode_svg"] = _read_text_if_exists(bode_path) if item.get("bode_svg_path") else ""
        figures.append(figure)
    return {
        "registry": registry,
        "summary_rows": _read_csv_dicts(TEACHING_SUMMARY_PATH),
        "notes_markdown": _read_text_if_exists(TEACHING_NOTES_PATH),
        "nyquist_svg": _read_text_if_exists(TEACHING_NYQUIST_PATH),
        "corrosion_nyquist_svg": _read_text_if_exists(TEACHING_CORROSION_NYQUIST_PATH),
        "figures": figures,
        "files": {
            "registry": str(TEACHING_REGISTRY_PATH.relative_to(ROOT)),
            "summary_csv": str(TEACHING_SUMMARY_PATH.relative_to(ROOT)),
            "notes": str(TEACHING_NOTES_PATH.relative_to(ROOT)),
            "figures": str(TEACHING_FIGURES_PATH.relative_to(ROOT)),
            "nyquist_svg": str(TEACHING_NYQUIST_PATH.relative_to(ROOT)),
            "corrosion_nyquist_svg": str(TEACHING_CORROSION_NYQUIST_PATH.relative_to(ROOT)),
        },
    }


def _clean_json(obj):
    if isinstance(obj, float):
        if obj != obj or obj in (float("inf"), float("-inf")):
            return None
        return obj
    if isinstance(obj, dict):
        return {k: _clean_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clean_json(v) for v in obj]
    return obj


def _json_safe(obj):
    text = json.dumps(_clean_json(obj), allow_nan=False)
    return text.encode("utf-8")


class Handler(BaseHTTPRequestHandler):
    server_version = "MicrofluidicEISQC/0.1"

    def log_message(self, fmt, *args):
        print("%s - %s" % (self.address_string(), fmt % args))

    def _send(self, status: int, body: bytes, content_type: str = "application/json") -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> dict:
        n = int(self.headers.get("Content-Length", "0"))
        if n <= 0:
            return {}
        return json.loads(self.rfile.read(n).decode("utf-8"))

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Allow-Methods", "GET,POST,OPTIONS")
        self.end_headers()

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path in ("/", "/index.html"):
            html = (ROOT / "qc_workbench.html").read_bytes()
            self._send(200, html, "text/html; charset=utf-8")
            return

        if parsed.path == "/api/datasets":
            payload = [
                {"label": label, "path": path, "exists": (ROOT / path).exists()}
                for label, path in SAMPLE_DATASETS.items()
            ]
            self._send(200, _json_safe(payload))
            return

        if parsed.path in ("/api/electrochemical_eis", "/api/teaching_eis"):
            try:
                self._send(200, _json_safe(_teaching_payload()))
            except Exception as exc:
                self._send(500, _json_safe({"error": str(exc)}))
            return

        if parsed.path == "/api/analyze_sample":
            query = parse_qs(parsed.query)
            label = query.get("label", ["hiPSC-BMEC barrier formation"])[0]
            path = SAMPLE_DATASETS.get(label)
            if not path:
                self._send(404, _json_safe({"error": "Unknown sample dataset."}))
                return
            params = {
                "time_interval_h": float(query.get("time_interval_h", ["3"])[0]),
                "max_timepoints": int(query.get("max_timepoints", ["12"])[0]),
                "bootstrap_n": int(query.get("bootstrap_n", ["20"])[0]),
                "expected_mode": query.get("expected_mode", ["barrier"])[0],
                "adaptive_qc": query.get("adaptive_qc", ["true"])[0].lower() != "false",
                "baseline_timepoints": int(query.get("baseline_timepoints", ["3"])[0]),
            }
            try:
                text = (ROOT / path).read_text(errors="ignore")
                result = analyze_dataset(text, **params)
                result["source"] = {"label": label, "path": path}
                self._send(200, _json_safe(result))
            except Exception as exc:
                self._send(500, _json_safe({"error": str(exc)}))
            return

        self._send(404, b"Not found", "text/plain")

    def do_POST(self):
        parsed = urlparse(self.path)
        if parsed.path != "/api/analyze_upload":
            self._send(404, b"Not found", "text/plain")
            return
        try:
            payload = self._read_json()
            result = analyze_dataset(
                payload["csv_text"],
                time_interval_h=float(payload.get("time_interval_h", 3)),
                max_timepoints=int(payload.get("max_timepoints", 12)),
                bootstrap_n=int(payload.get("bootstrap_n", 20)),
                expected_mode=payload.get("expected_mode", "barrier"),
                background_text=payload.get("background_csv_text") or None,
                adaptive_qc=bool(payload.get("adaptive_qc", True)),
                baseline_timepoints=int(payload.get("baseline_timepoints", 3)),
            )
            result["source"] = {"label": payload.get("filename", "uploaded CSV"), "path": "upload"}
            self._send(200, _json_safe(result))
        except Exception as exc:
            self._send(500, _json_safe({"error": str(exc)}))


def main() -> None:
    host = "127.0.0.1"
    port = 8501
    server = ThreadingHTTPServer((host, port), Handler)
    print(f"Microfluidic EIS-QC Workbench running at http://{host}:{port}")
    print("Press Ctrl+C to stop.")
    server.serve_forever()


if __name__ == "__main__":
    main()
