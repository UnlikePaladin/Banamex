"""Respuestas de plantilla del chat (sin modelo de lenguaje).

Se usan cuando:
    - la barrera rechaza el texto redactado o el modelo no responde: respuesta con los
      datos verificados del paquete (sus frases_base, o los fragmentos en C7);
    - el chat se abstiene (evidencia no_evaluable o sin_evidencia, parámetros inválidos);
    - la pregunta no está soportada.
"""

from typing import Any, Dict, List

from src.assistant.intent import EJEMPLOS

NOTA_SIMULADO = "Aviso: esta respuesta usa datos simulados de ejemplo, no resultados reales."


def verified_answer(paquete: Dict[str, Any], detalle: bool = False) -> str:
    """Respuesta con los datos verificados del paquete.

    Qué usa: frases_base (generadas por plantilla en la evidencia); en C7, los fragmentos
    de la base documental con su fuente. Si el paquete no trae frases, lista las cifras.
    """
    if paquete.get("consulta_id") == "C7" and (paquete.get("parametros") or {}).get("listar") and paquete.get("fragmentos"):
        items = "\n".join(f"- **{f['titulo']}**: {f['texto']}" for f in paquete["fragmentos"])
        return (f"El glosario tiene {len(paquete['fragmentos'])} temas. Pregunta por cualquiera para ver su "
                f"definición completa:\n\n{items}")
    if paquete.get("consulta_id") == "C7" and paquete.get("fragmentos") and detalle:
        # Más detalle: todos los fragmentos recuperados, cada uno con su título y su fuente.
        return "\n\n".join((f"**{f['titulo']}.** " if f.get("titulo") else "") + f["texto"] + f" (Fuente: {f['fuente']}.)"
                           for f in paquete["fragmentos"])
    if paquete.get("consulta_id") == "C7" and paquete.get("fragmentos"):
        first = paquete["fragmentos"][0]
        title = first.get("titulo")
        return (f"{title}: " if title else "") + first["texto"] + f" (Fuente: {first['fuente']}.)"
    if paquete.get("frases_base"):
        return " ".join(paquete["frases_base"])
    cifras = paquete.get("cifras", {})
    return "Datos verificados: " + "; ".join(f"{k.replace('_', ' ')}: {v}" for k, v in cifras.items()) + "."


def abstention_answer(motivo: str) -> str:
    """Texto cuando el chat se abstiene: explica el motivo, sin cifras propias."""
    return f"No puedo responder esta pregunta con datos verificados. {motivo.strip()}"


def unsupported_answer() -> str:
    """Texto cuando la pregunta no está soportada (va acompañado de consultas_disponibles)."""
    return "Esa pregunta está fuera de lo que puedo responder. Puedes preguntarme, por ejemplo:"


def available_queries() -> List[str]:
    """Una pregunta de ejemplo por cada consulta del catálogo."""
    return list(EJEMPLOS.values())
