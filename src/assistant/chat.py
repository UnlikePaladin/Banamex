"""Flujo completo del chat (contrato: docs/contratos/chat.md).

pregunta -> clasificador (intent.py) -> parámetros validados -> get_evidence() ->
validación del paquete -> redactor (writer.py) -> barrera numérica (guard.py) ->
respuesta con estado, función, parámetros y versiones.

Decisiones sobre los puntos pendientes del contrato (§5), para acordar con Luis:
    - Si Ollama no responde al redactar, se muestra la respuesta de plantilla con los datos
      verificados (estado "respondida", barrera.uso_plantilla = true, aprobada = false).
    - Si Ollama no responde al clasificar, se usa el clasificador por reglas.
    - El chat no guarda historial ni registra el contenido de los lotes (el historial lo guarda la API).
    - Seguimientos: con el turno anterior (`previous`), «¿puedes darme más detalle?» repite la consulta
      anterior y redacta con toda la evidencia; «¿y para Liverpool?» la repite con el valor nuevo.
      Pasan por las mismas barreras (filtro de inyección, evidencia, barrera numérica).

Se puede correr desde la terminal:
    python -m src.assistant.chat "¿Qué significa GCL?"
"""

import json
import re
import sys
import time
from typing import Any, Callable, Dict, Optional

from src.assistant import guard, templates, writer
from src.assistant.charts import chart_for, wants_chart
from src.assistant.intent import Intent, classify
from src.assistant.llm import LLM, LLMUnavailable, make_ollama_llm
from src.evidence import CONSULTAS, get_evidence, validate_evidence

EvidenceFn = Callable[..., Dict[str, Any]]


def _base_response() -> Dict[str, Any]:
    """Respuesta vacía con todos los campos del contrato."""
    return {
        "respuesta": "", "estado": "no_soportada", "consulta_id": None, "funcion": None,
        "parametros": {}, "versiones": {}, "estado_evidencia": None, "motivo": None,
        "barrera": {"aprobada": True, "cifras_sin_respaldo": [], "uso_plantilla": False},
        "consultas_disponibles": [], "simulado": False, "grafica": None,
    }


def _clean_llm_text(text: str) -> str:
    """Quita bloques de razonamiento (<think>…</think>) que algunos modelos agregan."""
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()


def answer(question: str, perfil: Optional[Dict[str, Any]] = None, lote_id: Optional[str] = None,
           llm: Optional[LLM] = None, evidence_fn: EvidenceFn = get_evidence,
           use_llm_writer: bool = True, previous: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Responde una pregunta con el formato de docs/contratos/chat.md.

    Parámetros:
        question: pregunta en lenguaje natural.
        perfil: perfil en sesión (C1 y C4), o None.
        lote_id: lote en sesión (C6), o None.
        llm: modelo de lenguaje (make_ollama_llm). Si es None, clasifica por reglas y
            responde con plantilla.
        evidence_fn: función de evidencia (por defecto src.evidence.get_evidence).
        use_llm_writer: si es False, no redacta con el modelo (responde con plantilla).
        previous: turno anterior {"pregunta", "consulta_id", "parametros"} para resolver seguimientos.

    Devuelve:
        Diccionario con los campos del contrato de chat.
    """
    out = _base_response()
    intent: Intent = classify(question, llm=llm, session_profile=perfil, session_batch=lote_id, previous=previous)
    previous_question = (previous or {}).get("pregunta") if intent.detalle else None

    # ===== No soportada =====
    if intent.consulta_id is None:
        out.update(respuesta=templates.unsupported_answer(), estado="no_soportada", motivo=intent.motivo,
                   consultas_disponibles=templates.available_queries())
        return out

    out.update(consulta_id=intent.consulta_id, funcion=f"evidence.{CONSULTAS[intent.consulta_id]}",
               parametros=intent.parametros)

    # ===== Parámetros inválidos: abstenerse =====
    if intent.errores:
        motivo = " ".join(intent.errores)
        out.update(respuesta=templates.abstention_answer(motivo), estado="abstenida", motivo=motivo)
        return out

    # ===== Evidencia =====
    try:
        paquete = evidence_fn(intent.consulta_id, **intent.parametros)
    except NotImplementedError as exc:  # evidencia real sin sus insumos (Fases 1–3)
        motivo = f"La evidencia para esta consulta todavía no está disponible: {exc}"
        out.update(respuesta=templates.abstention_answer(motivo), estado="abstenida", motivo=motivo)
        return out
    errors = validate_evidence(paquete)
    if errors:
        motivo = "El paquete de evidencia no cumple el contrato, así que no redacto sobre él: " + " ".join(errors)
        out.update(respuesta=templates.abstention_answer(motivo), estado="abstenida", motivo=motivo)
        return out
    out.update(versiones=paquete["versiones"], estado_evidencia=paquete["estado"], simulado=paquete["simulado"])
    if paquete["estado"] != "ok":
        out.update(respuesta=templates.abstention_answer(paquete["motivo"]), estado="abstenida",
                   motivo=paquete["motivo"])
        return out

    # ===== Redacción y barrera =====
    out["estado"] = "respondida"
    draft = None
    # La lista del glosario se muestra completa con la plantilla: el redactor podría omitir términos.
    listing = paquete["consulta_id"] == "C7" and bool(paquete["parametros"].get("listar"))
    if llm is not None and use_llm_writer and not listing:
        try:
            draft = _clean_llm_text(writer.write(question, paquete, llm, previous_question))
        except LLMUnavailable:
            out["motivo"] = "El modelo de lenguaje no respondió a tiempo; se muestra la respuesta de plantilla."
    if draft:
        result = guard.check(draft, paquete)
        out["barrera"] = {"aprobada": result.aprobada, "cifras_sin_respaldo": result.cifras_sin_respaldo,
                          "uso_plantilla": not result.aprobada}
        out["respuesta"] = draft if result.aprobada else templates.verified_answer(paquete, intent.detalle)
    else:
        out["barrera"] = {"aprobada": False, "cifras_sin_respaldo": [], "uso_plantilla": True}
        out["respuesta"] = templates.verified_answer(paquete, intent.detalle)

    # ===== Herramienta de gráficas (cifras solo del paquete) =====
    out["grafica"] = chart_for(paquete)
    if out["grafica"] is None and wants_chart(question):
        out["respuesta"] += " (Esta consulta no tiene gráfica: es una definición.)"
    return out


def answer_timed(question: str, **kwargs: Any) -> Dict[str, Any]:
    """Como answer(), y agrega 'segundos' (latencia) fuera del contrato, para la evaluación."""
    start = time.perf_counter()
    result = answer(question, **kwargs)
    return {**result, "segundos": round(time.perf_counter() - start, 3)}


def main(argv: Optional[list] = None) -> int:
    """Responde desde la terminal una pregunta con Ollama y evidencia según configs/config.json."""
    import argparse

    from src.utils import load_config

    parser = argparse.ArgumentParser(description="Hace una pregunta al asistente y muestra la respuesta JSON.")
    parser.add_argument("pregunta")
    parser.add_argument("--perfil", help="Perfil en sesión como JSON.")
    parser.add_argument("--lote", help="Identificador del lote en sesión.")
    parser.add_argument("--sin-modelo", action="store_true", help="No usa Ollama (reglas y plantilla).")
    args = parser.parse_args(argv)
    llm = None if args.sin_modelo else make_ollama_llm(load_config())
    perfil = json.loads(args.perfil) if args.perfil else None
    print(json.dumps(answer_timed(args.pregunta, perfil=perfil, lote_id=args.lote, llm=llm),
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
