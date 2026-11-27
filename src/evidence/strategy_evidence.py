"""Evidencia C4 (suggest_strategy): estrategia sugerida para un perfil, con la salida de S4.

Función de empaquetado: recibe los resultados de S4 del perfil ya decididos por la Fase 3
(reports/03_estrategia_y_explicabilidad/s4_sugerencia.csv, regla de src/strategy/s4.decide) y
arma el paquete del contrato. No vuelve a aplicar la regla.

Convención de signo (la de src/strategy/s4.py y data/mock/evidencia_c4.json):
    diferencia = tasa de Over30 de DARIA 1.6 − tasa de Over30 de r.Reca champ.
"""

from typing import Any, Dict, Optional

import pandas as pd

from src.data import profiles
from src.evidence.packaging import as_count, build_package, level_text, pp_text, round_rate, table
# Mismos textos que src/strategy/s4.py (CHAMPION, CHALLENGER, NO_CONCLUSIVE, NO_EVIDENCE); se copian para
# no importar xgboost en modo simulado. tests/test_evidence_real.py comprueba que coinciden.
ESTRATEGIA_BASE = "r.Reca champ"
ESTRATEGIA_RETADORA = "DARIA 1.6"
SIN_DIFERENCIA = "Sin diferencia concluyente"
SIN_EVIDENCIA = "Sin evidencia"

MOTIVO_DARIA_20 = ("DARIA 2.0 solo tiene MOB 0 y 1: tiene línea asignada pero todavía no hay desempeño de "
                   "riesgo a 6 meses.")

MOTIVO_FUERA_DOMINIO = "El perfil está fuera del dominio de los datos de la ventana de asignación aleatoria."
CIERRE = "Es una sugerencia basada en la ventana de asignación aleatoria, no una decisión."
S4_KEYS = ("sugerencia", "motivo", "diferencia_observada", "intervalo_inferior", "intervalo_superior",
           "nivel_intervalo", "tasa_observada_champ", "tasa_observada_daria", "tasa_predicha_champ",
           "tasa_predicha_daria", "cuentas_ventana")
# Pueden faltar: intervalo no estimable (menos de 2 cohortes por lado) o sin predicción del método 2.
OPTIONAL_KEYS = ("intervalo_inferior", "intervalo_superior", "tasa_predicha_champ", "tasa_predicha_daria")


def _missing(value: Any) -> bool:
    return value is None or (isinstance(value, float) and pd.isna(value))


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

    errors = profiles.validate_profile(perfil, required=profiles.PERFIL_CLAVES_COMPARTIDAS)
    if errors:
        return other("sin_evidencia", "El perfil no es válido: " + " ".join(errors))
    if profiles.normalize_value(perfil.get("estrategia")) in profiles.ESTRATEGIAS_NO_EVALUABLES_RIESGO:
        return other("no_evaluable", MOTIVO_DARIA_20)
    if s4 is None:
        return other("sin_evidencia", "No hay resultados de S4 para este perfil en la ventana de asignación aleatoria.")
    if s4.get("estado") == "no_evaluable":
        return other("no_evaluable", s4.get("motivo") or MOTIVO_FUERA_DOMINIO)

    challenger = s4.get("estrategia_retadora") or ESTRATEGIA_RETADORA
    if challenger in profiles.ESTRATEGIAS_NO_EVALUABLES_RIESGO:
        return other("no_evaluable", MOTIVO_DARIA_20)
    if s4.get("sugerencia") == SIN_EVIDENCIA:
        return other("sin_evidencia", f"Sin evidencia en S4: {s4.get('motivo')}.")
    missing = [k for k in S4_KEYS if s4.get(k) is None or (isinstance(s4.get(k), float) and pd.isna(s4[k]))
               and k not in OPTIONAL_KEYS]
    if missing:
        raise ValueError(f"A los resultados de S4 del perfil les faltan: {', '.join(missing)}.")
    concluyente = s4["sugerencia"] in (ESTRATEGIA_BASE, ESTRATEGIA_RETADORA)
    motivo = str(s4["motivo"])
    motivo = motivo[:1].upper() + motivo[1:] + ("" if motivo.endswith(".") else ".")

    diff = round_rate(s4["diferencia_observada"])
    level = round(float(s4["nivel_intervalo"]), 3)
    estimable = not any(_missing(s4.get(k)) for k in ("intervalo_inferior", "intervalo_superior"))
    cifras = {"estrategia_sugerida": s4["sugerencia"], "diferencia_tasa": diff}
    if estimable:
        low, high = round_rate(s4["intervalo_inferior"]), round_rate(s4["intervalo_superior"])
        cifras.update(intervalo_inferior=low, intervalo_superior=high)
    cifras.update(nivel_intervalo=level, metodos_coinciden=bool(s4.get("mismo_signo", concluyente)),
                  cuentas_ventana=as_count(s4["cuentas_ventana"]))
    if not concluyente:
        # Motivo de la regla de S4 (texto de la Fase 3; puede nombrar "método 1" o "2 cohortes").
        cifras["motivo_regla"] = motivo
    filas = [[ESTRATEGIA_BASE, "observado", round_rate(s4["tasa_observada_champ"])],
             [ESTRATEGIA_RETADORA, "observado", round_rate(s4["tasa_observada_daria"])]]
    if not _missing(s4.get("tasa_predicha_champ")):
        filas += [[ESTRATEGIA_BASE, "prediccion", round_rate(s4["tasa_predicha_champ"])],
                  [ESTRATEGIA_RETADORA, "prediccion", round_rate(s4["tasa_predicha_daria"])]]
    tablas = [table("tasa_por_estrategia", ["estrategia", "metodo", "tasa_over30"], filas)]

    interval = (f"intervalo de {level_text(level)}%: de {pp_text(low)} a {pp_text(high)}" if estimable
                else "intervalo no estimable")
    if concluyente:
        comparison = "mayor" if diff > 0 else "menor"
        frases = [
            f"Estrategia sugerida para este perfil: {s4['sugerencia']}.",
            f"La tasa de Over30 de {ESTRATEGIA_RETADORA} es {pp_text(abs(diff))} puntos porcentuales {comparison} "
            f"({interval}).",
            f"Los dos métodos coinciden en el signo. {CIERRE}",
        ]
    else:
        frases = [
            f"{SIN_DIFERENCIA} entre {ESTRATEGIA_BASE} y {ESTRATEGIA_RETADORA} para este perfil.",
            f"La diferencia observada de la tasa de Over30 ({ESTRATEGIA_RETADORA} menos {ESTRATEGIA_BASE}) es de "
            f"{pp_text(diff)} puntos porcentuales ({interval}).",
            f"{motivo} {CIERRE}",
        ]
    return build_package("C4", "ok", parametros, cifras, tablas, frases, versiones)
