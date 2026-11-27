"""Piezas comunes para armar paquetes de evidencia reales (contrato: docs/contratos/evidencia.md).

Qué contiene:
    - build_package(): arma el diccionario con exactamente los campos del contrato.
    - Redondeo de cifras y formato de texto según "Convenciones de las cifras":
      tasas como fracción redondeada a 3 decimales; en el texto, ×100 con 1 decimal;
      conteos y montos con separador de miles.

Por qué el texto se arma desde la cifra ya redondeada:
    La barrera numérica (src/assistant/guard.py) acepta v, |v|, v × 100 y round(v × 100, 1).
    Si la frase se formatea a partir del valor guardado en `cifras` (y no del valor sin
    redondear), cada número del texto tiene respaldo exacto en el paquete.
"""

from typing import Any, Dict, List, Optional

from src.evidence.contract import CONSULTAS

RATE_DECIMALS = 3      # tasas y diferencias como fracción: 0.087
AMOUNT_DECIMALS = 2    # montos en pesos


def build_package(consulta_id: str, estado: str, parametros: Dict[str, Any],
                  cifras: Optional[Dict[str, Any]] = None, tablas: Optional[List[Dict[str, Any]]] = None,
                  frases_base: Optional[List[str]] = None, versiones: Optional[Dict[str, Any]] = None,
                  motivo: Optional[str] = None, simulado: bool = False) -> Dict[str, Any]:
    """Arma un paquete de evidencia con los campos del contrato.

    Con estado distinto de "ok", cifras, tablas y frases_base van vacías (el agente se
    abstiene) y motivo debe explicar por qué.
    """
    ok = estado == "ok"
    return {
        "consulta_id": consulta_id,
        "estado": estado,
        "funcion": f"evidence.{CONSULTAS[consulta_id]}",
        "parametros": parametros,
        "cifras": dict(cifras or {}) if ok else {},
        "tablas": list(tablas or []) if ok else [],
        "frases_base": list(frases_base or []) if ok else [],
        "fragmentos": [],
        "versiones": dict(versiones or {}),
        "motivo": None if ok else motivo,
        "simulado": bool(simulado),
    }


def table(nombre: str, columnas: List[str], filas: List[list]) -> Dict[str, Any]:
    """Tabla del paquete: {"nombre", "columnas", "filas"}."""
    return {"nombre": nombre, "columnas": list(columnas), "filas": [list(f) for f in filas]}


def round_rate(x: float) -> float:
    """Tasa o diferencia de tasas como fracción redondeada a 3 decimales (sin −0.0)."""
    return round(float(x), RATE_DECIMALS) + 0.0


def round_amount(x: float) -> float:
    """Monto en pesos redondeado a centavos."""
    return round(float(x), AMOUNT_DECIMALS) + 0.0


def as_count(x: Any) -> Any:
    """Conteo como entero si es entero; si los datos traen decimales, float con 2 decimales."""
    value = float(x)
    return int(round(value)) if value.is_integer() else round(value, 2)


def pct_text(rate: float) -> str:
    """Tasa (fracción) como porcentaje con 1 decimal: 0.087 -> '8.7%'."""
    return f"{rate * 100:.1f}%"


def pp_text(diff: float) -> str:
    """Diferencia de tasas (fracción) en puntos porcentuales con 1 decimal: −0.015 -> '-1.5'."""
    return f"{diff * 100:.1f}"


def level_text(level: float) -> str:
    """Nivel del intervalo como porcentaje: 0.95 -> '95'; 0.975 -> '97.5'."""
    value = round(level * 100, 1)
    return f"{value:.0f}" if value.is_integer() else f"{value:.1f}"


def count_text(n: Any) -> str:
    """Conteo con separador de miles: 41250 -> '41,250'."""
    return f"{n:,}" if isinstance(n, int) else f"{n:,.2f}"


def amount_text(x: float) -> str:
    """Monto con separador de miles: 41250000.0 -> '41,250,000'; 1234.5 -> '1,234.50'."""
    return f"{x:,.0f}" if float(x).is_integer() else f"{x:,.2f}"


def plural(n: Any, singular: str, plural_form: str) -> str:
    """Singular si n == 1; plural en otro caso."""
    return singular if n == 1 else plural_form
