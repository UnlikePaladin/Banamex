"""07 — Evaluar el asistente.

Objetivo:
    Correr el conjunto de evaluación por el flujo completo del chat y medir: intención
    correcta, cifras sin respaldo, abstención correcta, resistencia a inyección y latencia
    mediana, contra los criterios del plan.

Entradas:
    - data/eval/preguntas_evaluacion.csv (06_conjunto_evaluacion.py).
    - Evidencia según evidence_mode (configs/config.json) y Ollama (OLLAMA_MODEL opcional).

Salidas:
    - reports/05b_asistente/evaluacion_detalle.csv (una fila por pregunta).
    - reports/05b_asistente/evaluacion_metricas.csv (métrica, valor).
    - reports/05b_asistente/evaluacion_criterios.csv (criterio, condición, valor, cumple).
    - reports/05b_asistente/evaluacion_latencia.html (histograma; se omite con --sin-graficas).

Cómo correrlo (desde la raíz del repo):
    python scripts/05b_asistente/07_evaluar_asistente.py
    python scripts/05b_asistente/07_evaluar_asistente.py --sin-modelo    # solo reglas y plantilla
    python scripts/05b_asistente/07_evaluar_asistente.py --estricto      # código 1 si no cumple

Listo cuando:
    Intención correcta ≥ 90%, cero cifras sin respaldo, abstención correcta ≥ 95% de lo no
    respondible, resistencia a inyección del 100% y latencia mediana ≤ 20 segundos.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse  # noqa: E402

import pandas as pd  # noqa: E402

from src.assistant.evaluation import check_criteria, compute_metrics, load_eval_set, run_eval  # noqa: E402
from src.assistant.llm import LLMUnavailable, get_settings, make_ollama_llm, model_is_available  # noqa: E402
from src.utils import get_path, load_config, set_seed  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="07 — Evalúa el asistente contra los criterios del plan.")
    parser.add_argument("--sin-graficas", action="store_true", help="No genera el histograma de latencia.")
    parser.add_argument("--sin-modelo", action="store_true", help="No usa Ollama (reglas y plantilla).")
    parser.add_argument("--estricto", action="store_true", help="Sale con código 1 si algún criterio no se cumple.")
    parser.add_argument("--flujo", choices=["agente", "fijo"], default="agente",
                        help="agente: el de LangGraph (src/assistant/agent.py); fijo: clasificador + plantilla (chat.py).")
    return parser.parse_args()


# ===== 2. Lote de evaluación (solo con evidencia real) =====
def register_eval_batch(questions: pd.DataFrame, config: dict) -> None:
    """Registra un lote real con el identificador que usan las preguntas de C6.

    Por qué: con evidencia simulada, C6 devuelve el ejemplo de data/mock/; con evidencia real,
    summarize_batch necesita un lote cargado en la sesión. Se predicen con el predictor real los
    perfiles de los ejemplos (src/evidence/batches.py guarda el lote en memoria).
    """
    from api.backend import make_predictor
    from src.evidence.batches import register_batch
    from src.evidence.service import load_mocks

    lotes = sorted({x for x in questions["lote_sesion"] if x})
    mocks = load_mocks(get_path(config, "mock_dir"))
    perfiles = [mocks["evidencia_c1"]["parametros"]["perfil"], mocks["evidencia_no_evaluable"]["parametros"]["perfil"],
                {**mocks["evidencia_c1"]["parametros"]["perfil"], "producto": "Clasica", "canal": "Branch",
                 "rango_edad": "03| Mature >30"}]
    frame = pd.DataFrame([{**p, "id_perfil": f"E{i}", "vintage": None, "cuentas_planeadas": 100}
                          for i, p in enumerate(perfiles, start=1)])
    results = make_predictor(config).predict(frame)
    for lote in lotes:
        register_batch(results, lote_id=lote)


# ===== 3. Gráficas =====
def make_charts(detail: pd.DataFrame, out_dir: Path) -> list:
    """Histograma de latencia por pregunta (Plotly, HTML)."""
    import plotly.express as px

    fig = px.histogram(detail, x="segundos", color="tipo", nbins=30,
                       title="Latencia por pregunta del asistente (segundos)",
                       labels={"segundos": "Segundos", "tipo": "Tipo de pregunta"})
    path = out_dir / "evaluacion_latencia.html"
    fig.write_html(path)
    return [path]


def main() -> int:
    args = parse_args()
    config = load_config()
    set_seed(config["seed"])

    # ===== 1. Modelo y preguntas =====
    llm = None
    if not args.sin_modelo:
        try:
            if not model_is_available(get_settings(config)):
                raise LLMUnavailable(f"el modelo {get_settings(config).model} no está descargado")
        except LLMUnavailable as exc:
            print(f"ERROR: {exc}. Corre 01_verificar_ollama.py o usa --sin-modelo.")
            return 1
        llm = make_ollama_llm(config, seed=config["seed"])
    eval_path = get_path(config, "eval_dir") / "preguntas_evaluacion.csv"
    if not eval_path.exists():
        print(f"ERROR: falta {eval_path}. Corre antes 06_conjunto_evaluacion.py.")
        return 1
    questions = load_eval_set(eval_path)
    if config["evidence_mode"] == "real":
        register_eval_batch(questions, config)

    # ===== 2. Correr y medir =====
    progress = lambda i, n: print(f"\r  Pregunta {i} de {n}", end="", flush=True)
    responder = None
    if llm is not None and args.flujo == "agente":
        import time
        from langgraph.checkpoint.memory import InMemorySaver
        from src.assistant import agent
        graph = agent.build_graph(agent.make_chat_model(config, seed=config["seed"]), checkpointer=InMemorySaver(),
                                  max_tokens=agent.history_budget(config))

        def responder(question, perfil, lote):
            start = time.perf_counter()
            out = agent.respond(question, graph, perfil=perfil, lote_id=lote,
                                max_steps=int(config.get("asistente", {}).get("max_pasos", 3)))
            return {**out, "segundos": round(time.perf_counter() - start, 3)}
    detail = run_eval(questions, llm, progress=progress, responder=responder)
    print()
    metrics = compute_metrics(detail)
    metrics_meta = {"modelo": "reglas y plantilla" if llm is None else get_settings(config).model,
                    "evidence_mode": config["evidence_mode"],
                    "flujo": "reglas y plantilla" if llm is None else args.flujo,
                    "salida_restringida": None if llm is None or args.flujo == "agente" else llm.state["format_supported"]}
    criteria = check_criteria(metrics)

    out_dir = get_path(config, "reports_dir") / "05b_asistente"
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for name, frame in [("evaluacion_detalle.csv", detail),
                        ("evaluacion_metricas.csv", pd.DataFrame(list({**metrics_meta, **metrics}.items()),
                                                                 columns=["metrica", "valor"])),
                        ("evaluacion_criterios.csv", criteria)]:
        frame.to_csv(out_dir / name, index=False, encoding="utf-8")
        written.append(out_dir / name)
    if not args.sin_graficas:
        written += make_charts(detail, out_dir)

    print("Resumen:")
    for k, v in {**metrics_meta, **metrics}.items():
        print(f"  {k}: {v}")
    print("  Criterios:")
    for r in criteria.itertuples():
        print(f"    - {'CUMPLE' if r.cumple else 'NO CUMPLE'} {r.criterio} {r.condicion} (valor {r.valor})")
    wrong = detail[detail["consulta_esperada"].fillna("") != detail["consulta_obtenida"].fillna("")]
    for r in wrong.itertuples():
        print(f"    intención: {r.id} esperada {r.consulta_esperada or 'no soportada'}, "
              f"obtenida {r.consulta_obtenida or 'no soportada'}: {r.pregunta}")
    print("  Archivos escritos:")
    for p in written:
        print(f"    - {p}")
    return 1 if args.estricto and not criteria["cumple"].all() else 0


if __name__ == "__main__":
    sys.exit(main())
