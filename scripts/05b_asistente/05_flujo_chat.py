"""05 — Flujo del chat.

Objetivo:
    Correr de principio a fin src/assistant/chat.py (clasificador -> evidencia -> redactor
    -> barrera) con las siete preguntas de ejemplo, o con una pregunta dada por parámetro,
    y mostrar la respuesta con su estado, función, parámetros y versiones.

Entradas:
    - Ejemplos simulados (evidence_mode = "mock" en configs/config.json).
    - Ollama (OLLAMA_MODEL opcional); con --sin-modelo usa reglas y plantilla.

Salidas:
    - reports/05b_asistente/flujo_chat.csv (una fila por pregunta).

Cómo correrlo (desde la raíz del repo):
    python scripts/05b_asistente/05_flujo_chat.py
    python scripts/05b_asistente/05_flujo_chat.py --pregunta "¿Qué significa GCL?"
    python scripts/05b_asistente/05_flujo_chat.py --sin-modelo

Listo cuando:
    Las siete consultas de ejemplo terminan con estado "respondida" y cumplen
    docs/contratos/chat.md (código 1 si alguna falla).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse  # noqa: E402
import json  # noqa: E402

import pandas as pd  # noqa: E402

from src.assistant.chat import answer_timed  # noqa: E402
from src.assistant.intent import EJEMPLOS  # noqa: E402
from src.assistant.llm import LLMUnavailable, get_settings, make_ollama_llm, model_is_available  # noqa: E402
from src.evidence.service import load_mocks  # noqa: E402
from src.utils import get_path, load_config, set_seed  # noqa: E402

CAMPOS_CHAT = {"respuesta", "estado", "consulta_id", "funcion", "parametros", "versiones", "estado_evidencia",
               "motivo", "barrera", "consultas_disponibles", "simulado", "grafica"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="05 — Corre el flujo completo del chat con las preguntas de ejemplo.")
    parser.add_argument("--sin-graficas", action="store_true", help="Sin efecto (este script no hace gráficas).")
    parser.add_argument("--pregunta", help="Una pregunta concreta en lugar de las siete de ejemplo.")
    parser.add_argument("--sin-modelo", action="store_true", help="No usa Ollama (reglas y plantilla).")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config()
    set_seed(config["seed"])
    llm = None
    if not args.sin_modelo:
        try:
            if not model_is_available(get_settings(config)):
                raise LLMUnavailable(f"el modelo {get_settings(config).model} no está descargado")
        except LLMUnavailable as exc:
            print(f"ERROR: {exc}. Corre 01_verificar_ollama.py o usa --sin-modelo.")
            return 1
        llm = make_ollama_llm(config, seed=config["seed"])

    # ===== 1. Sesión de ejemplo: el perfil de C1 y el lote de C6 =====
    mocks = load_mocks(get_path(config, "mock_dir"))
    session = {"perfil": mocks["evidencia_c1"]["parametros"]["perfil"],
               "lote_id": mocks["evidencia_c6"]["parametros"]["lote_id"]}
    questions = {"--": args.pregunta} if args.pregunta else EJEMPLOS

    # ===== 2. Responder =====
    rows, failures = [], []
    for cid, question in questions.items():
        result = answer_timed(question, llm=llm, **session)
        if set(result) - {"segundos"} != CAMPOS_CHAT:
            failures.append(f"{question}: no cumple los campos del contrato")
        if not args.pregunta and (result["estado"], result["consulta_id"]) != ("respondida", cid):
            failures.append(f"{question}: esperado respondida/{cid}, obtenido {result['estado']}/{result['consulta_id']}")
        rows.append({"pregunta": question, **{k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v
                                              for k, v in result.items()}})
        print(f"\n[{result['estado']} | {result['consulta_id']} | {result['funcion']} | {result['segundos']:.1f} s]")
        print(f"  Pregunta: {question}\n  Respuesta: {result['respuesta']}")
        print(f"  Parámetros: {json.dumps(result['parametros'], ensure_ascii=False)}")
        print(f"  Versiones: {json.dumps(result['versiones'], ensure_ascii=False)} | barrera: {result['barrera']}")

    # ===== 3. Guardar =====
    out = get_path(config, "reports_dir") / "05b_asistente" / "flujo_chat.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8")
    print("\nResumen:")
    print(f"  Preguntas: {len(rows)} | fallas: {len(failures)}")
    for f in failures:
        print(f"    - {f}")
    print(f"  Archivo escrito: {out}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
