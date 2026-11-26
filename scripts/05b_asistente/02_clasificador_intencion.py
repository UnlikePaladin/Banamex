"""02 — Clasificador de intención.

Objetivo:
    Probar src/assistant/intent.py con el modelo local sobre el conjunto de evaluación:
    qué consulta elige para cada pregunta, con qué parámetros, y si coincide con lo esperado.

Entradas:
    - data/eval/preguntas_evaluacion.csv (lo crea 06_conjunto_evaluacion.py).
    - Ollama (configs/config.json; OLLAMA_MODEL opcional).

Salidas:
    - reports/05b_asistente/clasificador.csv (pregunta, esperado, obtenido, origen, errores).

Cómo correrlo (desde la raíz del repo):
    python scripts/05b_asistente/02_clasificador_intencion.py
    python scripts/05b_asistente/02_clasificador_intencion.py --sin-modelo   # solo reglas

Listo cuando:
    Clasifica correctamente el 90% o más del conjunto de evaluación (la medición oficial
    se hace en 07_evaluar_asistente.py).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse  # noqa: E402
import json  # noqa: E402

import pandas as pd  # noqa: E402

from src.assistant.evaluation import load_eval_set  # noqa: E402
from src.assistant.intent import classify  # noqa: E402
from src.assistant.llm import get_settings, make_ollama_llm, model_is_available, LLMUnavailable  # noqa: E402
from src.utils import get_path, load_config, set_seed  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="02 — Corre el clasificador de intención sobre el conjunto de evaluación.")
    parser.add_argument("--sin-graficas", action="store_true", help="Sin efecto (este script no hace gráficas).")
    parser.add_argument("--sin-modelo", action="store_true", help="Clasifica solo con reglas (sin Ollama).")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config()
    set_seed(config["seed"])

    # ===== 1. Modelo =====
    llm = None
    if not args.sin_modelo:
        try:
            if not model_is_available(get_settings(config)):
                raise LLMUnavailable(f"el modelo {get_settings(config).model} no está descargado")
        except LLMUnavailable as exc:
            print(f"ERROR: {exc}. Corre scripts/05b_asistente/01_verificar_ollama.py o usa --sin-modelo.")
            return 1
        llm = make_ollama_llm(config, seed=config["seed"])

    # ===== 2. Clasificar =====
    eval_path = get_path(config, "eval_dir") / "preguntas_evaluacion.csv"
    if not eval_path.exists():
        print(f"ERROR: falta {eval_path}. Corre antes 06_conjunto_evaluacion.py.")
        return 1
    rows = []
    for row in load_eval_set(eval_path).to_dict("records"):
        perfil = json.loads(row["perfil_sesion"]) if row["perfil_sesion"] else None
        intent = classify(row["pregunta"], llm=llm, session_profile=perfil, session_batch=row["lote_sesion"] or None)
        rows.append({"id": row["id"], "pregunta": row["pregunta"], "esperada": row["consulta_esperada"],
                     "obtenida": intent.consulta_id or "", "origen": intent.origen,
                     "parametros": json.dumps(intent.parametros, ensure_ascii=False, sort_keys=True),
                     "errores": " ".join(intent.errores),
                     "respuesta_modelo": json.dumps(intent.respuesta_modelo, ensure_ascii=False)})
    df = pd.DataFrame(rows)
    df["correcta"] = df["esperada"] == df["obtenida"]

    # ===== 3. Guardar =====
    out = get_path(config, "reports_dir") / "05b_asistente" / "clasificador.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, encoding="utf-8")

    print("Resumen:")
    print(f"  Modelo: {'reglas (sin Ollama)' if llm is None else get_settings(config).model}")
    if llm is not None:
        print(f"  Salida restringida soportada: {llm.state['format_supported']}")
    print(f"  Intención correcta: {df['correcta'].mean():.1%} ({df['correcta'].sum()} de {len(df)})")
    print("  Origen de la decisión: " + ", ".join(f"{k} {v}" for k, v in df["origen"].value_counts().items()))
    for r in df[~df["correcta"]].itertuples():
        print(f"    - {r.id} esperada {r.esperada or 'no soportada'}, obtenida {r.obtenida or 'no soportada'}: {r.pregunta}")
    print(f"  Archivo escrito: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
