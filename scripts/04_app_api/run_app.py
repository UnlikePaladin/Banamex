"""Lanzador de la interfaz (Streamlit).

Objetivo:
    Levantar app/streamlit_app.py en 127.0.0.1, sin telemetría y con límite de carga de 50 MB.

Entradas:
    - configs/config.json: app.host (debe ser loopback), app.port, app.api_url y api.max_upload_mb.
    - La API debe estar levantada (scripts/04_app_api/run_api.py) en otra terminal.

Salidas:
    - Interfaz en http://127.0.0.1:8501. Se detiene con Ctrl+C.

Cómo correrlo (desde la raíz del repo, con el entorno activado):
    python scripts/04_app_api/run_app.py

Listo cuando:
    La página abre en el navegador y la barra lateral dice "API: en línea".
"""

import subprocess
import sys

from _local import ROOT, require_loopback  # agrega la raíz del repo a sys.path

from src.utils import load_config  # noqa: E402


def main() -> int:
    config = load_config()
    host = require_loopback(config["app"]["host"])
    require_loopback(config["app"]["api_url"].split("//", 1)[-1].rsplit(":", 1)[0])
    cmd = [sys.executable, "-m", "streamlit", "run", str(ROOT / "app" / "streamlit_app.py"),
           "--server.address", host, "--server.port", str(config["app"]["port"]),
           "--server.headless", "true", "--browser.gatherUsageStats", "false",
           "--server.maxUploadSize", str(config["api"]["max_upload_mb"])]
    print(f"Interfaz en http://{host}:{config['app']['port']} . Ctrl+C para detenerla.")
    return subprocess.call(cmd, cwd=str(ROOT))


if __name__ == "__main__":
    sys.exit(main())
