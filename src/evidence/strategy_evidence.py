"""Evidencia C4 (suggest_strategy): estrategia sugerida para un perfil, con la salida de S4.

Función de empaquetado: recibe los resultados de S4 del perfil (método observado con
intervalo y método de predicción con S3) y aplica la regla de src/strategy/decision.py.

Convención de signo (la de src.strategy.decision y data/mock/evidencia_c4.json):
    diferencia = tasa de Over30 de DARIA 1.6 − tasa de Over30 de r.Reca champ.
"""

from typing import Any, Dict, Optional

from src.data import catalog
from src.evidence.packaging import as_count, build_package, level_text, pp_text, round_rate, table
from src.strategy.decision import (
    ESTRATEGIA_BASE,
    ESTRATEGIA_RETADORA,
    MOTIVO_DARIA_20,
    SIN_DIFERENCIA,
    decide,
)

MOTIVO_FUERA_DOMINIO = "El perfil está fuera del dominio de los datos de la ventana de asignación aleatoria."
CIERRE = "Es una sugerencia basada en la ventana de asignación aleatoria, no una decisión."
S4_KEYS = ("diferencia_observada", "intervalo_inferior", "intervalo_superior", "nivel_intervalo",
           "diferencia_predicha", "tasa_observada_champ", "tasa_observada_daria", "tasa_predicha_champ",
           "tasa_predicha_daria", "cuentas_ventana")


def suggest_strategy(perfil: Dict[str, Any], s4: Optional[Dict[str, Any]], versiones: Dict[str, Any]) -> Dict[str, Any]:
    """C4: qué estrategia se sugiere para un perfil.

    Parámetros:
        perfil: al menos producto, canal y rango_edad (las dimensiones compartidas entre
            estrategias); si trae estrategia y es DARIA 2.0, el resultado es no evaluable.
        s4: resultados de S4 del perfil, o None si no hay. Claves: diferencia_observada,
            intervalo_inferior, intervalo_superior, nivel_intervalo (0.95), diferencia_predicha
            (todas DARIA 1.6 − r.Reca champ, fracción), tasa_observada_champ,
            tasa_observada_daria, tasa_predicha_champ, tasa_predicha_daria, cuentas_ventana
            (cuentas del perfil en la ventana aleatoria) y, opcionales, estado ("no_evaluable"
            si el perfil está fuera de dominio), motivo y estrategia_retadora ("DARIA 1.6").
        versiones: {"modelo_s1", "modelo_s3", "datos_sha256", "horizonte_mob"}.

    Devuelve:
        Paquete C4 (ok, con estrategia_sugerida = r.Reca champ, DARIA 1.6 o "Sin diferencia
        concluyente"); no_evaluable con DARIA 2.0 o perfil fuera de dominio; sin_evidencia si el
        perfil no es válido o no hay resultados de S4.
    """
    parametros = {"perfil": perfil}
    versiones = dict(versiones)

    def other(estado: str, motivo: str) -> Dict[str, Any]:
        return build_package("C4", estado, parametros, versiones=versiones, motivo=motivo)

    errors = catalog.validate_profile(perfil, required=catalog.PERFIL_CLAVES_COMPARTIDAS)
    if errors:
        return other("sin_evidencia", "El perfil no es válido: " + " ".join(errors))
    if catalog.normalize_value(perfil.get("estrategia")) in catalog.ESTRATEGIAS_NO_EVALUABLES_RIESGO:
        return other("no_evaluable", MOTIVO_DARIA_20)
    if s4 is None:
        return other("sin_evidencia", "No hay resultados de S4 para este perfil en la ventana de asignación aleatoria.")
    if s4.get("estado") == "no_evaluable":
        return other("no_evaluable", s4.get("motivo") or MOTIVO_FUERA_DOMINIO)

    challenger = s4.get("estrategia_retadora") or ESTRATEGIA_RETADORA
    if challenger in catalog.ESTRATEGIAS_NO_EVALUABLES_RIESGO:
        return other("no_evaluable", MOTIVO_DARIA_20)
    missing = [k for k in S4_KEYS if s4.get(k) is None]
    if missing:
        raise ValueError(f"A los resultados de S4 del perfil les faltan: {', '.join(missing)}.")
    decision = decide(s4["diferencia_observada"], s4["intervalo_inferior"], s4["intervalo_superior"],
                      s4["diferencia_predicha"], challenger)

    diff = round_rate(s4["diferencia_observada"])
    low, high = round_rate(s4["intervalo_inferior"]), round_rate(s4["intervalo_superior"])
    level = round(float(s4["nivel_intervalo"]), 3)
    cifras = {
        "estrategia_sugerida": decision["estrategia_sugerida"],
        "diferencia_tasa": diff,
        "intervalo_inferior": low,
        "intervalo_superior": high,
        "nivel_intervalo": level,
        "metodos_coinciden": bool(decision["metodos_coinciden"]),
        "cuentas_ventana": as_count(s4["cuentas_ventana"]),
    }
    filas = [
        [ESTRATEGIA_BASE, "observado", round_rate(s4["tasa_observada_champ"])],
        [ESTRATEGIA_RETADORA, "observado", round_rate(s4["tasa_observada_daria"])],
        [ESTRATEGIA_BASE, "prediccion", round_rate(s4["tasa_predicha_champ"])],
        [ESTRATEGIA_RETADORA, "prediccion", round_rate(s4["tasa_predicha_daria"])],
    ]
    tablas = [table("tasa_por_estrategia", ["estrategia", "metodo", "tasa_over30"], filas)]

    interval = f"intervalo de {level_text(level)}%: de {pp_text(low)} a {pp_text(high)}"
    if decision["concluyente"]:
        comparison = "mayor" if diff > 0 else "menor"
        frases = [
            f"Estrategia sugerida para este perfil: {decision['estrategia_sugerida']}.",
            f"La tasa de Over30 de {ESTRATEGIA_RETADORA} es {pp_text(abs(diff))} puntos porcentuales {comparison} "
            f"({interval}).",
            f"Los dos métodos coinciden en el signo. {CIERRE}",
        ]
    else:
        frases = [
            f"{SIN_DIFERENCIA} entre {ESTRATEGIA_BASE} y {ESTRATEGIA_RETADORA} para este perfil.",
            f"La diferencia observada de la tasa de Over30 ({ESTRATEGIA_RETADORA} menos {ESTRATEGIA_BASE}) es de "
            f"{pp_text(diff)} puntos porcentuales ({interval}).",
            f"{decision['motivo']} {CIERRE}",
        ]
    return build_package("C4", "ok", parametros, cifras, tablas, frases, versiones)
