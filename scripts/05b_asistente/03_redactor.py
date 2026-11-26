"""03 — Redactor.

Objetivo:
    Redactar con el modelo local una respuesta para cada ejemplo simulado con estado "ok"
    (C1–C7) y revisar con la barrera numérica que no use cifras fuera del paquete.

Entradas:
    - data/mock/evidencia_c1.json … evidencia_c7.json.
    - Ollama (configs/config.json; OLLAMA_MODEL opcional).

Salidas:
    - reports/05b_asistente/redactor.csv (consulta, borrador, aprobado, cifras sin respaldo, segundos).

Cómo correrlo (desde la raíz del repo):
    python scripts/05b_asistente/03_redactor.py

Listo cuando:
    Redacta las siete consultas con los ejemplos simulados. Los borradores con cifras fuera
    del paquete quedan marcados (la barrera los cambia por la respuesta de plantilla).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse  # noqa: E402
import time  # noqa: E402

import pandas as pd  # noqa: E402

from src.assistant import guard, writer  # noqa: E402
from src.assistant.chat import _clean_llm_text  # noqa: E402
from src.assistant.intent import EJEMPLOS  # noqa: E402
from src.assistant.llm import LLMUnavailable, get_settings, make_ollama_llm, model_is_available  # noqa: E402
from src.evidence.service import load_mocks  # noqa: E402
from src.utils import get_path, load_config, set_seed  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="03 — Redacta los siete ejemplos simulados y los pasa por la barrera.")
    parser.add_argument("--sin-graficas", action="store_true", help="Sin efecto (este script no hace gráficas).")
    return parser.parse_args()


def main() -> int:
    parse_args()
    config = load_config()
    set_seed(config["seed"])
    try:
        if not model_is_available(get_settings(config)):
            raise LLMUnavailable(f"el modelo {get_settings(config).model} no está descargado")
    except LLMUnavailable as exc:
        print(f"ERROR: {exc}. Corre scripts/05b_asistente/01_verificar_ollama.py.")
        return 1
    llm = make_ollama_llm(config, seed=config["seed"])

    # ===== 1. Redactar y revisar cada ejemplo =====
    mocks = load_mocks(get_path(config, "mock_dir"))
    rows = []
    for cid, question in EJEMPLOS.items():
        paquete = mocks[f"evidencia_{cid.lower()}"]
        start = time.perf_counter()
        draft = _clean_llm_text(writer.write(question, paquete, llm))
        seconds = time.perf_counter() - start
        result = guard.check(draft, paquete)
        rows.append({"consulta_id": cid, "pregunta": question, "borrador": draft, "aprobado": result.aprobada,
                     "cifras_sin_respaldo": "; ".join(result.cifras_sin_respaldo),
                     "lenguaje_causal": "; ".join(result.lenguaje_causal), "segundos": round(seconds, 2)})
    df = pd.DataFrame(rows)

    # ===== 2. Guardar =====
    out = get_path(config, "reports_dir") / "05b_asistente" / "redactor.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, encoding="utf-8")
    print("Resumen:")
    print(f"  Modelo: {get_settings(config).model}")
    for r in df.itertuples():
        state = "aprobado" if r.aprobado else f"RECHAZADO ({r.cifras_sin_respaldo or r.lenguaje_causal})"
        print(f"  {r.consulta_id} [{r.segundos:.1f} s] {state}: {r.borrador[:110]}…")
    print(f"  Borradores aprobados: {df['aprobado'].sum()} de {len(df)} (los rechazados se sustituyen por plantilla).")
    print(f"  Archivo escrito: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
