"""Lanzador de la API local (FastAPI con uvicorn).

Objetivo:
    Levantar api/main.py en 127.0.0.1 con el puerto de configs/config.json.

Entradas:
    - configs/config.json: api.host (debe ser loopback) y api.port; prediction_mode y evidence_mode.

Salidas:
    - Servidor en http://127.0.0.1:8000 (documentación interactiva en /docs). Se detiene con Ctrl+C.

Cómo correrlo (desde la raíz del repo, con el entorno activado):
    python scripts/04_app_api/run_api.py
    python scripts/04_app_api/run_api.py --puerto 8001

Listo cuando:
    http://127.0.0.1:8000/estado responde con "api": "ok".
"""

import argparse
import sys

from _local import require_loopback  # agrega la raíz del repo a sys.path

from src.utils import load_config  # noqa: E402


def main() -> int:
    config = load_config()
    parser = argparse.ArgumentParser(description="Levanta la API local en 127.0.0.1.")
    parser.add_argument("--puerto", type=int, default=config["api"]["port"])
    args = parser.parse_args()
    host = require_loopback(config["api"]["host"])
    import uvicorn

    print(f"API en http://{host}:{args.puerto} (documentación en /docs). Ctrl+C para detenerla.")
    uvicorn.run("api.main:app", host=host, port=args.puerto, log_level="info")
    return 0


if __name__ == "__main__":
    sys.exit(main())
