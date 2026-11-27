"""Regla de decisión de S4 (Fase 3, tarea 04): estrategia sugerida para un perfil.

Convención de signo (la misma de data/mock/evidencia_c4.json):
    diferencia = tasa de Over30 de DARIA 1.6 − tasa de Over30 de r.Reca champ
    (como fracción entre −1 y 1). Diferencia > 0: DARIA 1.6 tiene más impago, así que la de
    menor tasa es r.Reca champ. Diferencia < 0: la de menor tasa es DARIA 1.6.

Regla (CLAUDE.md §6 y PLAN.md 3A):
    Se sugiere la estrategia con menor tasa SOLO si
      1. el intervalo del método observado (bootstrap) excluye el cero: ic_inf > 0 o ic_sup < 0, y
      2. los dos métodos coinciden en el signo: signo(diff_observada) = signo(diff_predicha),
         y ese signo es también el del intervalo.
    Si no, la salida es "Sin diferencia concluyente". Se llama sugerida, no óptima.

DARIA 2.0 solo tiene MOB 0 y 1 (no hay desempeño a 6 meses): se devuelve no evaluable en riesgo.
"""

import math
from typing import Any, Dict, Optional

from src.data import catalog

ESTRATEGIA_BASE = "r.Reca champ"      # término que se resta en la diferencia
ESTRATEGIA_RETADORA = "DARIA 1.6"     # término del que se resta (ventana aleatoria 202511–202607)
SIN_DIFERENCIA = "Sin diferencia concluyente"
MOTIVO_DARIA_20 = ("DARIA 2.0 solo tiene MOB 0 y 1: tiene línea asignada pero todavía no hay desempeño "
                   "de riesgo a 6 meses, así que no es evaluable en riesgo.")


def sign(x: float) -> int:
    """Signo de x: 1, −1 o 0."""
    return (x > 0) - (x < 0)


def _check_number(name: str, value: Any) -> float:
    """Convierte a float y exige un número finito (no None, no NaN, no infinito)."""
    if value is None or isinstance(value, bool):
        raise ValueError(f"'{name}' debe ser un número; se recibió {value!r}.")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"'{name}' debe ser un número finito; se recibió {value!r}.")
    return value


def decide(diff_observada: Optional[float], ic_inf: Optional[float], ic_sup: Optional[float],
           diff_predicha: Optional[float], estrategia_retadora: str = ESTRATEGIA_RETADORA) -> Dict[str, Any]:
    """Aplica la regla de decisión de S4 a un perfil.

    Parámetros:
        diff_observada: método 1, diferencia observada (DARIA 1.6 − r.Reca champ).
        ic_inf, ic_sup: intervalo del método 1 (bootstrap sobre cohortes), ic_inf <= ic_sup.
        diff_predicha: método 2, diferencia predicha con S3 bajo cada estrategia (mismo signo).
        estrategia_retadora: estrategia que se compara contra r.Reca champ; "DARIA 1.6" en la
            ventana aleatoria. Con "DARIA 2.0" se devuelve no evaluable (los números se ignoran).

    Devuelve:
        {"estado": "ok" | "no_evaluable",
         "estrategia_sugerida": "r.Reca champ" | "DARIA 1.6" | "Sin diferencia concluyente" | None,
         "concluyente": bool, "intervalo_excluye_cero": bool, "metodos_coinciden": bool,
         "motivo": None o texto (por qué no es evaluable o por qué no es concluyente)}

    Lanza:
        ValueError si algún número falta o no es finito, si ic_inf > ic_sup o si la estrategia
        retadora no es DARIA 1.6 ni una no evaluable.
    """
    if estrategia_retadora in catalog.ESTRATEGIAS_NO_EVALUABLES_RIESGO:
        return {"estado": "no_evaluable", "estrategia_sugerida": None, "concluyente": False,
                "intervalo_excluye_cero": False, "metodos_coinciden": False, "motivo": MOTIVO_DARIA_20}
    if estrategia_retadora != ESTRATEGIA_RETADORA:
        raise ValueError(f"S4 solo compara {ESTRATEGIA_RETADORA} contra {ESTRATEGIA_BASE} (ventana de asignación "
                         f"aleatoria); se recibió '{estrategia_retadora}'.")

    obs = _check_number("diff_observada", diff_observada)
    low = _check_number("ic_inf", ic_inf)
    high = _check_number("ic_sup", ic_sup)
    pred = _check_number("diff_predicha", diff_predicha)
    if low > high:
        raise ValueError(f"El intervalo está invertido: ic_inf = {low} es mayor que ic_sup = {high}.")

    # signo_intervalo: +1 si todo el intervalo es positivo, −1 si es negativo, 0 si contiene el cero.
    interval_sign = 1 if low > 0 else (-1 if high < 0 else 0)
    excludes_zero = interval_sign != 0
    methods_agree = sign(obs) != 0 and sign(obs) == sign(pred)
    conclusive = excludes_zero and methods_agree and sign(obs) == interval_sign

    if conclusive:
        # Diferencia > 0: DARIA 1.6 tiene más impago -> se sugiere r.Reca champ, y al revés.
        suggested = ESTRATEGIA_BASE if interval_sign > 0 else ESTRATEGIA_RETADORA
        motivo = None
    else:
        suggested = SIN_DIFERENCIA
        if not excludes_zero:
            motivo = "El intervalo de la diferencia observada incluye el cero."
        elif not methods_agree:
            motivo = "Los dos métodos no coinciden en el signo de la diferencia."
        else:
            motivo = "La diferencia observada no tiene el mismo signo que su intervalo."
    return {"estado": "ok", "estrategia_sugerida": suggested, "concluyente": conclusive,
            "intervalo_excluye_cero": excludes_zero, "metodos_coinciden": methods_agree, "motivo": motivo}
