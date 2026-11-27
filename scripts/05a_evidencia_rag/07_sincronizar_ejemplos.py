"""07 — Sincronización: compara el formato de la evidencia real con los ejemplos de data/mock/.

Objetivo:
    Que los ejemplos simulados (con los que trabaja el agente mientras evidence_mode = "mock")
    no se desalineen del formato real. Para cada ejemplo de data/mock/ genera el paquete real
    con los mismos parámetros y compara su estructura: estado, claves de parámetros, claves y
    tipo de cada cifra, nombres y columnas de las tablas y campos de versiones.

Entradas:
    - data/mock/evidencia_*.json (los ejemplos simulados).
    - Los insumos de cada consulta (ver src/evidence/sync.py, INPUTS_BY_QUERY): histórico
      (Fase 1), modelos (Fase 2), SHAP y S4 (Fase 3); para C7, el índice de Chroma en
      data/chroma/ (02_indexar_chroma.py) y Ollama con el modelo de embeddings.

Salidas:
    - reports/05a_evidencia_rag/sincronizacion.csv: consulta, ejemplo, disponible (sí/no),
      diferencias (o "ninguna") y motivo (por qué no está disponible).

Cómo correrlo (desde la raíz del repo):
    python scripts/05a_evidencia_rag/07_sincronizar_ejemplos.py
    python scripts/05a_evidencia_rag/07_sincronizar_ejemplos.py --sin-graficas

Listo cuando:
    Termina con código 0 y cualquier diferencia de formato queda reportada en el CSV. Una
    consulta sin insumo queda como "no disponible" (no es falla). Sale con código 1 solo si un
    paquete real no cumple el contrato. Cuando todas las consultas estén disponibles y sin
    diferencias, evidence_mode puede pasar a "real".
"""

# Encabezado estándar: agrega la raíz del repo a sys.path para poder importar src.
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse  # noqa: E402
import csv  # noqa: E402

from src.evidence.service import load_mocks, real_evidence  # noqa: E402
from src.evidence.sync import check_package, missing_inputs, structure_differences  # noqa: E402
from src.utils import get_path, load_config, set_seed  # noqa: E402

COLUMNAS = ["consulta", "ejemplo", "disponible", "diferencias", "motivo"]


# ===== 1. Argumentos =====
def parse_args() -> argparse.Namespace:
    """Lee los argumentos de la línea de comandos."""
    parser = argparse.ArgumentParser(
        description=(
            "07 — Genera la evidencia real de cada ejemplo de data/mock/ (si hay insumos) y compara su "
            "formato con el ejemplo; escribe reports/05a_evidencia_rag/sincronizacion.csv."
        )
    )
    parser.add_argument("--sin-graficas", action="store_true",
                        help="Se acepta por convención; este paso no genera gráficas.")
    return parser.parse_args()


# ===== 2. Cálculo =====
def chroma_ready(config: dict) -> bool:
    """True si existe el índice persistente de Chroma (data/chroma/chroma.sqlite3)."""
    return (get_path(config, "chroma_dir") / "chroma.sqlite3").exists()


def compare_example(name: str, mock: dict, config: dict) -> dict:
    """Genera el paquete real de un ejemplo y lo compara con él.

    Regla de "disponible":
        No disponible si falta un insumo (o, en C7, el índice de Chroma), o si el ejemplo es "ok"
        y el paquete real no lo es (por ejemplo, el lote del ejemplo no existe o Ollama no
        responde): sin cifras no hay formato que comparar. El motivo queda en la fila.
    """
    cid, params = mock["consulta_id"], mock["parametros"]
    row = {"consulta": cid, "ejemplo": name, "disponible": "no", "diferencias": "", "motivo": "", "errores": []}
    if cid == "C7" and not chroma_ready(config):
        row["motivo"] = "No existe el índice de Chroma (corre scripts/05a_evidencia_rag/02_indexar_chroma.py)."
        return row
    faltan = missing_inputs([cid], config)
    if faltan:
        row["motivo"] = " ".join(faltan)
        return row

    real = real_evidence(cid, params, config)
    row["errores"] = check_package(real)
    if mock["estado"] == "ok" and real["estado"] != "ok":
        row["motivo"] = f"El paquete real salió '{real['estado']}': {real['motivo']}"
        return row
    diferencias = structure_differences(real, mock)
    row.update(disponible="sí", diferencias="; ".join(diferencias) if diferencias else "ninguna")
    return row


def compute(config: dict) -> list:
    """Una fila por ejemplo de data/mock/, en orden de nombre."""
    mocks = load_mocks(get_path(config, "mock_dir"))
    return [compare_example(name, mock, config) for name, mock in mocks.items()]


# ===== 3. Guardado =====
def save_results(rows: list, config: dict) -> list:
    """Escribe sincronizacion.csv (UTF-8) y devuelve la lista de archivos escritos."""
    out = get_path(config, "reports_dir") / "05a_evidencia_rag" / "sincronizacion.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNAS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return [out]


# ===== 4. Programa principal =====
def main() -> int:
    """Corre el paso completo. Devuelve 0 si se pudo comparar y 1 si un paquete real no cumple el contrato."""
    parse_args()
    config = load_config()
    set_seed(config["seed"])

    rows = compute(config)
    written = save_results(rows, config)

    disponibles = [r for r in rows if r["disponible"] == "sí"]
    con_diferencias = [r for r in disponibles if r["diferencias"] != "ninguna"]
    con_errores = [r for r in rows if r["errores"]]
    print("Resumen (07 — sincronización con data/mock/):")
    for r in rows:
        detalle = r["diferencias"] if r["disponible"] == "sí" else f"no disponible: {r['motivo']}"
        print(f"  {r['consulta']} {r['ejemplo']}: {detalle}")
        for error in r["errores"]:
            print(f"      error de contrato: {error}")
    print(f"  Ejemplos: {len(rows)}; disponibles: {len(disponibles)}; con diferencias de formato: "
          f"{len(con_diferencias)}; paquetes que no cumplen el contrato: {len(con_errores)}")
    print(f"  Archivos escritos: {len(written)}")
    for path in written:
        print(f"    - {path}")
    return 1 if con_errores else 0


if __name__ == "__main__":
    sys.exit(main())
