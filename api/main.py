"""API local (FastAPI) del sistema de inteligencia crediticia (tareas 4.2 y 4.3).

Qué expone (contratos en api/schemas.py):
    validar, predecir, explicar, comparar estrategias, histórico observado contra predicho,
    chat, estado del sistema y la plantilla de CSV.

Seguridad y privacidad (tarea 4.6):
    - Se levanta solo en 127.0.0.1 (scripts/04_app_api/run_api.py rechaza otro host). La API
      no tiene autenticación porque no sale de la máquina: la única interfaz para el usuario es
      la app de Streamlit, también en localhost.
    - Archivos de hasta api.max_upload_mb (50 MB) en UTF-8; las columnas no declaradas se descartan.
    - Los registros solo guardan conteos y tiempos, nunca el contenido de los lotes.
    - Un archivo con fallas bloqueantes nunca llega al predictor.

Cómo correrla (desde la raíz del repo):
    python scripts/04_app_api/run_api.py
"""

import logging
from pathlib import Path
import math
import time
from typing import Any, Dict, List, Optional

import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse, Response

from api import schemas
from api.backend import ModelsNotPublished, make_predictor, observed_vs_predicted, published_models
from src.assistant import agent
from src.assistant.chat import answer
from src.assistant.llm import get_settings, make_ollama_llm, model_is_available, LLMUnavailable
from src.data import profiles, upload
from src.evidence import get_evidence
from src.evidence.batches import get_batch, register_batch
from src.export.report import TITLE, executive_report, test_batch
from src.history.store import HistoryStore
from src.utils import get_path, load_config

logger = logging.getLogger("banamex.api")

PLANTILLA_COLUMNAS = ["id_perfil"] + profiles.PERFIL_CLAVES + ["vintage", "cuentas_planeadas"]


def _clean_records(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """Filas como dicts con tipos de Python (pd.NA y NaN -> None; enteros de NumPy -> int)."""
    records = []
    for row in df.astype(object).to_dict("records"):
        clean = {}
        for k, v in row.items():
            if v is None or v is pd.NA or (isinstance(v, float) and math.isnan(v)):
                clean[k] = None
            elif hasattr(v, "item"):
                clean[k] = v.item()
            else:
                clean[k] = v
        records.append(clean)
    return records


def _summary(results: pd.DataFrame) -> Dict[str, Any]:
    evaluated = results["estado"] == "ok"
    totals = results["monto_total"].dropna()
    return {"perfiles_totales": int(len(results)), "perfiles_evaluados": int(evaluated.sum()),
            "perfiles_no_evaluables": int((~evaluated).sum()),
            "perfiles_riesgo_critico": int((results["nivel_riesgo"] == "Crítico").sum()),
            "monto_total_esperado": float(totals.sum()) if len(totals) else None}


def create_app(config: Optional[Dict[str, Any]] = None, predictor=None, llm=None, history=None,
               chat_model=None, checkpointer=None) -> FastAPI:
    """Crea la aplicación. Parámetros opcionales para pruebas (config, predictor, llm, chat_model, checkpointer).

    El chat usa el agente de LangGraph (src/assistant/agent.py) si asistente.modo = "agente"; una prueba
    que pasa solo `llm` (sin `chat_model`) usa el flujo fijo de src/assistant/chat.py.
    """
    config = config or load_config()
    predictor = predictor or make_predictor(config)
    history = history or HistoryStore.from_config(config)
    api_cfg = config.get("api", {})
    max_mb = int(api_cfg.get("max_upload_mb", 50))
    max_profiles = int(api_cfg.get("max_perfiles_por_lote", 50000))
    state: Dict[str, Any] = {"llm": llm}
    aviso_simulado = ("Resultados SIMULADOS con cifras de ejemplo: todavía no hay modelos publicados."
                      if predictor.simulado else None)

    app = FastAPI(title="Inteligencia crediticia — API local",
                  description="Servicios locales de validación, predicción, explicación, estrategias y chat. "
                              "Apoyo al análisis: nunca aprueba ni rechaza créditos.")

    @app.exception_handler(ModelsNotPublished)
    async def _models_missing(_, exc: ModelsNotPublished):
        return JSONResponse(status_code=503, content={"detalle": str(exc),
                                                      "que_hacer": "Usa prediction_mode = \"mock\" o publica los modelos."})

    async def read_limited_body(request: Request) -> bytes:
        """Lee el cuerpo sin pasar de max_mb (rechaza con 413 en cuanto se excede)."""
        limit = max_mb * 1024 * 1024
        length = request.headers.get("content-length")
        if length and length.isdigit() and int(length) > limit:
            raise HTTPException(413, detail=f"El archivo pesa más de {max_mb} MB. Divide el archivo o usa agregados.")
        chunks, size = [], 0
        async for chunk in request.stream():
            size += len(chunk)
            if size > limit:
                raise HTTPException(413, detail=f"El archivo pesa más de {max_mb} MB. Divide el archivo o usa agregados.")
            chunks.append(chunk)
        return b"".join(chunks)

    def validate_bytes(data: bytes, tipo: str):
        """Lee y valida un CSV; devuelve (tabla limpia o None, ValidacionRespuesta)."""
        df, findings = upload.read_csv_bytes(data, max_mb=max_mb)
        clean, dropped, rows = None, [], 0
        if df is not None:
            rows = len(df)
            fn = upload.validate_profiles if tipo == "perfiles" else upload.validate_history
            clean, more, dropped = fn(df)
            findings += more
        blocking = upload.has_blocking(findings)
        if not blocking and tipo == "perfiles" and clean is not None and len(clean) > max_profiles:
            findings.append({"regla": "demasiados_perfiles", "severidad": "bloqueante", "fila": None, "columna": None,
                             "que_fallo": f"El archivo trae {len(clean):,} perfiles; el máximo por lote es {max_profiles:,}.",
                             "que_hacer": "Divide el archivo en lotes más pequeños."})
            blocking = True
        n_block = sum(f["severidad"] == "bloqueante" for f in findings)
        n_warn = len(findings) - n_block
        resumen = (f"Archivo válido: {rows:,} filas" + (f", {n_warn} avisos." if n_warn else ".")) if not blocking else \
                  f"Archivo rechazado: {n_block} problemas bloqueantes y {n_warn} avisos. Corrígelos y vuelve a cargarlo."
        logger.info("validar tipo=%s filas=%d bloqueantes=%d avisos=%d", tipo, rows, n_block, n_warn)
        result = schemas.ValidacionRespuesta(valido=not blocking, tipo=tipo, filas=rows, columnas_descartadas=dropped,
                                             hallazgos=findings, resumen=resumen)
        return (None if blocking else clean), result

    def run_prediction(perfiles: pd.DataFrame) -> schemas.PrediccionRespuesta:
        start = time.perf_counter()
        results = predictor.predict(perfiles)
        lote_id = register_batch(results)
        if getattr(predictor, "last_ruled", None) is not None:
            ruled_by_batch[lote_id] = predictor.last_ruled
        logger.info("predecir perfiles=%d segundos=%.2f", len(results), time.perf_counter() - start)
        return schemas.PrediccionRespuesta(lote_id=lote_id, resultados=_clean_records(results),
                                           resumen=_summary(results), simulado=predictor.simulado,
                                           aviso=aviso_simulado)

    def check_profile(perfil: schemas.PerfilEntrada, required=profiles.PERFIL_CLAVES) -> Dict[str, Any]:
        data = {k: profiles.normalize_value(v) for k, v in perfil.model_dump().items()}
        errors = profiles.validate_profile(data, required=required)
        if errors:
            raise HTTPException(422, detail=" ".join(errors))
        return data

    # ===== Servicios =====
    def _health() -> Dict[str, Any]:
        try:
            return predictor.model_health() if hasattr(predictor, "model_health") else {"disponible": False}
        except ModelsNotPublished:
            return {"disponible": False}

    def _thresholds() -> Dict[str, float]:
        try:
            return predictor.risk_thresholds()
        except ModelsNotPublished:
            return {}

    @app.get("/estado", response_model=schemas.EstadoSistema)
    def estado():
        settings = get_settings(config)
        try:
            ollama = {"servidor": "responde", "modelo": settings.model, "modelo_descargado": model_is_available(settings)}
        except LLMUnavailable:
            ollama = {"servidor": "no responde", "modelo": settings.model, "modelo_descargado": False}
        return {"prediction_mode": config.get("prediction_mode", "mock"), "evidence_mode": config["evidence_mode"],
                "modelos_publicados": published_models(config), "ollama": ollama,
                "limites": {"max_upload_mb": max_mb, "max_perfiles_por_lote": max_profiles, "codificacion": "UTF-8"},
                "umbrales_riesgo": _thresholds(),
                "salud_modelo": _health(),
                "simulado": predictor.simulado or config["evidence_mode"] == "mock"}

    @app.get("/plantilla/perfiles.csv")
    def plantilla():
        ejemplo = {"id_perfil": "P0001", "estrategia": "r.Reca champ", "segmento_estrategia": "Costco",
                   "producto": "Costco", "canal": "Costco", "rango_edad": "02| Young 25-30",
                   "rango_score": "141-150", "vintage": "202512", "cuentas_planeadas": "100"}
        csv = ",".join(PLANTILLA_COLUMNAS) + "\n" + ",".join(f'"{ejemplo[c]}"' for c in PLANTILLA_COLUMNAS) + "\n"
        return Response(csv.encode("utf-8"), media_type="text/csv; charset=utf-8",
                        headers={"Content-Disposition": "attachment; filename=plantilla_perfiles.csv"})

    @app.get("/ejemplo/lote.csv")
    def ejemplo_lote():
        """Lote de ejemplo sintético (data/mock/lote_ejemplo_sintetico.csv; lo genera
        scripts/04_app_api/02_generar_lote_ejemplo.py). Solo perfiles inventados, sin resultados."""
        path = Path(get_path(config, "mock_dir")) / "lote_ejemplo_sintetico.csv"
        if not path.exists():
            raise HTTPException(404, detail="Falta el lote de ejemplo: corre scripts/04_app_api/02_generar_lote_ejemplo.py.")
        return Response(path.read_bytes(), media_type="text/csv; charset=utf-8",
                        headers={"Content-Disposition": "attachment; filename=lote_ejemplo_sintetico.csv"})

    @app.post("/validar", response_model=schemas.ValidacionRespuesta)
    async def validar(request: Request, tipo: str = Query("perfiles", pattern="^(perfiles|historico)$")):
        _, result = validate_bytes(await read_limited_body(request), tipo)
        return result

    @app.post("/predecir", response_model=schemas.PrediccionRespuesta)
    def predecir(entrada: schemas.PrediccionEntrada):
        rows = []
        for i, p in enumerate(entrada.perfiles, start=1):
            data = check_profile(p)
            data["id_perfil"] = data["id_perfil"] or f"P{i:04d}"
            rows.append(data)
        if len(rows) > max_profiles:
            raise HTTPException(422, detail=f"Máximo {max_profiles:,} perfiles por lote.")
        return run_prediction(pd.DataFrame(rows))

    @app.post("/predecir/csv", response_model=schemas.PrediccionRespuesta,
              responses={422: {"model": schemas.ValidacionRespuesta}})
    async def predecir_csv(request: Request):
        clean, result = validate_bytes(await read_limited_body(request), "perfiles")
        if clean is None:  # los archivos inválidos nunca llegan al predictor
            return JSONResponse(status_code=422, content=result.model_dump())
        return run_prediction(pd.DataFrame(_clean_records(clean)))

    @app.post("/explicar", response_model=schemas.ExplicacionRespuesta)
    def explicar(perfil: schemas.PerfilEntrada):
        return predictor.explain(check_profile(perfil))

    # ===== Fases 4B y 4C: gráficas, exportaciones, planeador y monitoreo (solo modo real) =====
    ruled_by_batch: Dict[str, pd.DataFrame] = {}
    SOLO_REAL = {"disponible": False, "motivo": "Disponible solo con los modelos reales (prediction_mode = \"real\")."}

    def figures():
        return predictor.figures() if hasattr(predictor, "figures") else None

    def ruled_batch(lote_id: str) -> pd.DataFrame:
        if lote_id not in ruled_by_batch:
            raise HTTPException(404, detail=f"No hay un lote '{lote_id}' calculado en esta sesión. Carga el CSV otra vez.")
        return ruled_by_batch[lote_id]

    @app.post("/ficha")
    def ficha(perfil: schemas.PerfilEntrada):
        f = figures()
        if f is None:
            return SOLO_REAL
        predictor.predict(pd.DataFrame([check_profile(perfil)]))
        return {"disponible": True, **f.profile(predictor.last_ruled)}

    @app.get("/lote/{lote_id}/graficas")
    def lote_graficas(lote_id: str):
        f = figures()
        return SOLO_REAL if f is None else {"disponible": True, "figuras": f.batch(ruled_batch(lote_id))}

    @app.get("/lote/{lote_id}/exportar/{tipo}")
    def lote_exportar(lote_id: str, tipo: str):
        f = figures()
        if f is None:
            raise HTTPException(503, detail=SOLO_REAL["motivo"])
        try:
            table = f.batch_export(ruled_batch(lote_id), tipo)
        except ValueError as exc:
            raise HTTPException(404, detail=str(exc))
        return Response(table.to_csv(index=False).encode("utf-8"), media_type="text/csv; charset=utf-8",
                        headers={"Content-Disposition": f"attachment; filename={tipo}_{lote_id}.csv"})

    @app.get("/lote/{lote_id}/planeador")
    def lote_planeador(lote_id: str):
        f = figures()
        return SOLO_REAL if f is None else {"disponible": True, **f.planner(ruled_batch(lote_id))}

    @app.get("/contexto")
    def contexto():
        f = figures()
        return SOLO_REAL if f is None else {"disponible": True, "figuras": f.context()}

    @app.get("/monitoreo")
    def monitoreo():
        f = figures()
        if f is None:
            return SOLO_REAL
        return {"disponible": True, "salud_modelo": predictor.model_health(), **f.monitoring()}

    @app.get("/monitoreo/reporte")
    def monitoreo_reporte():
        """Reporte ejecutivo del lote de prueba, generado al momento."""
        try:
            return report_response(test_batch(config), "Lote de prueba del proyecto.")
        except FileNotFoundError:
            raise HTTPException(404, detail="Falta el lote de prueba evaluado: lo genera la Fase 3 "
                                            "(scripts/03_estrategia_y_explicabilidad/05_reglas_consistencia.py).")

    def report_response(batch: pd.DataFrame, name: str, titulo: str = TITLE) -> Response:
        if figures() is None:
            raise HTTPException(503, detail=SOLO_REAL["motivo"])
        html = executive_report(config, batch, name, titulo.strip() or TITLE)
        return Response(html.encode("utf-8"), media_type="text/html; charset=utf-8")

    @app.get("/lote/{lote_id}/reporte")
    def lote_reporte(lote_id: str, titulo: str = Query(TITLE, max_length=120)):
        """Reporte ejecutivo de un lote de la sesión, generado al momento."""
        if figures() is None:
            raise HTTPException(503, detail=SOLO_REAL["motivo"])
        batch = ruled_batch(lote_id)
        return report_response(batch, f"Lote cargado en la interfaz ({len(batch):,} {'perfil' if len(batch) == 1 else 'perfiles'}).", titulo)

    @app.get("/dominio", response_model=schemas.DominioRespuesta)
    def dominio():
        return {"combinaciones": predictor.domain(), "simulado": predictor.simulado}

    @app.get("/comparar/perfiles", response_model=schemas.PerfilesEstrategiaRespuesta)
    def comparar_perfiles():
        rows = predictor.strategy_profiles()
        n = sum(r["disponible"] for r in rows)
        return {"perfiles": rows, "disponibles": n, "bloqueados": len(rows) - n, "simulado": predictor.simulado}

    @app.post("/comparar", response_model=schemas.ComparacionRespuesta)
    def comparar(perfil: schemas.PerfilEntrada):
        return predictor.compare(check_profile(perfil))

    @app.post("/historico/comparar", response_model=schemas.HistoricoRespuesta)
    async def historico(request: Request):
        clean, result = validate_bytes(await read_limited_body(request), "historico")
        if clean is None:
            return {"validacion": result, "filas": [], "simulado": predictor.simulado,
                    "aviso": "El archivo histórico no pasó la validación."}
        comparison = observed_vs_predicted(clean, predictor)
        return {"validacion": result, **comparison, "simulado": predictor.simulado,
                "aviso": comparison["aviso"] or aviso_simulado}

    def evidence_for_chat(consulta_id: str, **params):
        """Evidencia del chat. C6 resume el lote real de la sesión si existe (aunque la evidencia
        esté en modo simulado), para que el chat cuadre con el tablero; el resto usa get_evidence."""
        if consulta_id == "C6" and get_batch(params.get("lote_id", "")) is not None:
            try:
                from src.evidence import summarize_batch
            except ImportError:
                return get_evidence(consulta_id, **params)
            paquete = summarize_batch(params["lote_id"])
            batch = get_batch(params["lote_id"])
            paquete["simulado"] = bool(batch["simulado"].any())
            return paquete
        return get_evidence(consulta_id, **params)

    @app.post("/chat", response_model=schemas.ChatRespuesta)
    def chat(entrada: schemas.ChatEntrada):
        if state["llm"] is None:
            state["llm"] = make_ollama_llm(config, seed=config["seed"])
        settings = config.get("asistente", {})
        use_agent = settings.get("modo", "agente") == "agente" and (chat_model is not None or llm is None)
        if use_agent and state.get("graph") is None:
            state["graph"] = agent.build_graph(chat_model or agent.make_chat_model(config, seed=config["seed"]),
                                               checkpointer=checkpointer or agent.make_checkpointer(config),
                                               max_tokens=agent.history_budget(config),
                                               evidence_fn=evidence_for_chat, domain_fn=predictor.domain)
        start = time.perf_counter()
        if entrada.conversacion_id and not history.exists(entrada.conversacion_id):
            raise HTTPException(404, detail="La conversación no existe (pudo haberse borrado). Empieza una nueva.")
        conversation_id = entrada.conversacion_id or (history.create()["id"] if entrada.guardar else None)

        def fixed_flow():
            # Flujo fijo: el turno anterior resuelve seguimientos («¿puedes darme más detalle?»).
            previous = history.last_turn(conversation_id) if conversation_id else None
            return answer(entrada.pregunta, perfil=entrada.perfil, lote_id=entrada.lote_id, llm=state["llm"],
                          evidence_fn=evidence_for_chat, previous=previous)

        if use_agent:
            # Agente (LangGraph): memoria por conversación (thread_id) y herramientas de evidencia.
            result = agent.respond(entrada.pregunta, state["graph"], thread_id=conversation_id,
                                   perfil=entrada.perfil, lote_id=entrada.lote_id, perfiles=entrada.perfiles,
                                   perfil_activo=entrada.perfil_activo,
                                   max_steps=int(settings.get("max_pasos", 3)), fallback=fixed_flow)
        else:
            result = fixed_flow()
        if entrada.guardar:
            # Historial: se guarda el turno completo y el lote_id, nunca las filas del lote (PLAN.md 4.6).
            history.add_turn(conversation_id, entrada.pregunta, result, perfil=entrada.perfil, lote_id=entrada.lote_id)
            result["conversacion_id"] = conversation_id
        logger.info("chat estado=%s consulta=%s segundos=%.2f", result["estado"], result["consulta_id"],
                    time.perf_counter() - start)
        return result

    # ===== Historial de conversaciones (src/history/store.py) =====
    @app.get("/conversaciones", response_model=List[schemas.ConversacionResumen])
    def conversaciones(limite: int = Query(50, ge=1, le=200), desde: int = Query(0, ge=0)):
        return history.list(limit=limite, offset=desde)

    @app.post("/conversaciones", response_model=schemas.ConversacionResumen)
    def nueva_conversacion():
        return history.create()

    @app.get("/conversaciones/{conversacion_id}", response_model=schemas.ConversacionDetalle)
    def conversacion(conversacion_id: str):
        found = history.get(conversacion_id)
        if found is None:
            raise HTTPException(404, detail="La conversación no existe.")
        return found

    @app.patch("/conversaciones/{conversacion_id}", response_model=schemas.ConversacionResumen)
    def renombrar(conversacion_id: str, cuerpo: schemas.Renombrar):
        if not history.rename(conversacion_id, cuerpo.titulo):
            raise HTTPException(404, detail="La conversación no existe.")
        return next(c for c in history.list(limit=200) if c["id"] == conversacion_id)

    @app.delete("/conversaciones/{conversacion_id}")
    def borrar_conversacion(conversacion_id: str):
        if not history.delete(conversacion_id):
            raise HTTPException(404, detail="La conversación no existe.")
        if state.get("graph") is not None and state["graph"].checkpointer is not None:
            state["graph"].checkpointer.delete_thread(conversacion_id)  # también la memoria del agente
        return {"borrada": conversacion_id}

    return app


app = create_app()
