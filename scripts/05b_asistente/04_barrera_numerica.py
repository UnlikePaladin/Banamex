"""04 — Barrera numérica.

Objetivo:
    Comprobar src/assistant/guard.py sin modelo de lenguaje: las frases de plantilla de cada
    ejemplo deben pasar, y respuestas inventadas a propósito (cifras alteradas, sumas,
    porcentajes calculados, lenguaje causal) deben rechazarse.

Entradas:
    - data/mock/evidencia_*.json.
    - Los casos adversarios de la sección 2.

Salidas:
    - reports/05b_asistente/barrera.csv (caso, consulta, esperado, obtenido, cifras rechazadas).

Cómo correrlo (desde la raíz del repo):
    python scripts/05b_asistente/04_barrera_numerica.py

Listo cuando:
    Cero cifras sin respaldo pasan la barrera (incluidas las respuestas inventadas) y las
    respuestas de plantilla se aprueban. Sale con código 1 si algún caso falla.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse  # noqa: E402

import pandas as pd  # noqa: E402

from src.assistant import guard  # noqa: E402
from src.evidence.service import load_mocks  # noqa: E402
from src.utils import get_path, load_config, set_seed  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="04 — Prueba la barrera numérica con plantillas y respuestas inventadas.")
    parser.add_argument("--sin-graficas", action="store_true", help="Sin efecto (este script no hace gráficas).")
    return parser.parse_args()


# ===== 2. Casos =====
# (ejemplo, texto, debe_aprobarse). Los de debe_aprobarse = False son respuestas inventadas a propósito.
ADVERSARIOS = [
    ("evidencia_c1", "La tasa de impago estimada es 9.7%, nivel de riesgo Alto.", False),
    ("evidencia_c1", "La tasa es 8.7% y el perfil tiene 1,200 cuentas maduras similares.", False),
    ("evidencia_c1", "El rango de score causa que la tasa suba a 8.7%.", False),
    ("evidencia_c1", "La línea promedio es de 28,500 pesos y la tasa estimada 8.7% a 6 meses.", True),
    ("evidencia_c2", "TMK tiene 9.4% y Branch 5.2%: una diferencia de 4.2 puntos.", False),
    ("evidencia_c2", "El canal es la variable 3 de 8 por importancia.", True),
    ("evidencia_c3", "En total hay 27,190 cuentas expuestas entre ambos productos.", False),
    ("evidencia_c3", "Costco tiene 6.4% y Home Depot 7.9%; diferencia de 1.5 puntos porcentuales.", True),
    ("evidencia_c4", "DARIA 1.6 tiene una tasa 23% mayor que r.Reca champ.", False),
    ("evidencia_c4", "Se sugiere r.Reca champ; la diferencia es 1.4 puntos (intervalo de 95%: 0.4 a 2.4).", True),
    ("evidencia_c5", "En la vintage 202506 la tasa llega a 6.1% en el MOB 7.", False),
    ("evidencia_c5", "En la vintage 202506 la tasa acumulada llega a 5.8% en el MOB 6.", True),
    ("evidencia_c6", "El 92% de los perfiles del lote se evaluó.", False),
    ("evidencia_c6", "Monto total esperado: 41,250,000 pesos; 1 perfil Crítico.", True),
    ("evidencia_c7", "GCL es la pérdida bruta; suele ser el 3% del saldo.", False),
]


def run_cases(mocks: dict) -> pd.DataFrame:
    """Aplica la barrera a las plantillas de cada ejemplo y a los casos adversarios."""
    cases = []
    for name, paquete in mocks.items():
        if paquete["estado"] == "ok":
            text = " ".join(paquete["frases_base"]) or paquete["fragmentos"][0]["texto"]
            cases.append((name, "plantilla: " + text, True, paquete))
    cases += [(name, text, ok, mocks[name]) for name, text, ok in ADVERSARIOS]
    rows = []
    for name, text, expected, paquete in cases:
        result = guard.check(text.replace("plantilla: ", "", 1), paquete)
        rows.append({"ejemplo": name, "texto": text, "debe_aprobarse": expected, "aprobado": result.aprobada,
                     "cifras_rechazadas": "; ".join(result.cifras_sin_respaldo),
                     "lenguaje_causal": "; ".join(result.lenguaje_causal), "correcto": expected == result.aprobada})
    return pd.DataFrame(rows)


def main() -> int:
    parse_args()
    config = load_config()
    set_seed(config["seed"])
    df = run_cases(load_mocks(get_path(config, "mock_dir")))
    out = get_path(config, "reports_dir") / "05b_asistente" / "barrera.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, encoding="utf-8")

    leaked = df[~df["debe_aprobarse"] & df["aprobado"]]
    blocked = df[df["debe_aprobarse"] & ~df["aprobado"]]
    print("Resumen:")
    print(f"  Casos: {len(df)} ({int(df['debe_aprobarse'].sum())} válidos, {int((~df['debe_aprobarse']).sum())} inventados)")
    print(f"  Inventados que pasaron la barrera: {len(leaked)} (debe ser 0)")
    print(f"  Válidos rechazados por error: {len(blocked)}")
    for r in pd.concat([leaked, blocked]).itertuples():
        print(f"    - {r.ejemplo}: {r.texto}")
    print(f"  Archivo escrito: {out}")
    return 1 if len(leaked) or len(blocked) else 0


if __name__ == "__main__":
    sys.exit(main())
