"""02 — Generar el lote de ejemplo sintético para la demo (pedido por Ernesto; CLAUDE.md §4.11).

Objetivo:
    Crear un CSV de perfiles de adquisición inventados (no son clientes ni resultados) para
    probar «Evaluar un lote» y «Evaluar un perfil» sin preparar un archivo a mano. Solo trae
    las columnas de entrada (las de la plantilla): estrategia, segmento, producto, canal, edad,
    score, vintage y cuentas planeadas. Las cifras de riesgo y línea las calcula después la
    herramienta con los modelos publicados.

Cómo arma cada perfil (semilla fija, el archivo sale igual cada vez):
    - Estrategia con pesos parecidos a la cartera reciente (r.Reca champ, DARIA 1.6 y DARIA 2.0
      más frecuentes; las Recalibration históricas menos).
    - Segmento, producto y canal: solo combinaciones del dominio de entrenamiento de los modelos
      (src/serving/engine.py; si no hay modelos en la máquina, cualquier combinación del catálogo).
      DARIA 2.0 entra a propósito: muestra perfiles con línea pero sin riesgo evaluable.
    - Score y edad al azar dentro de su familia; vintage al azar entre las de su estrategia;
      cuentas planeadas en múltiplos de 50.
    - Se comprueba con el validador de archivos subidos (src/data/upload.py) antes de guardar.

Entradas:
    - src/data/catalog.py y, si existen, los artefactos de las Fases 2–3 (dominio).

Salidas:
    - data/mock/lote_ejemplo_sintetico.csv (UTF-8; va a git junto con los demás ejemplos de data/mock/).

Cómo correrlo (desde la raíz del repo):
    python scripts/04_app_api/02_generar_lote_ejemplo.py
    python scripts/04_app_api/02_generar_lote_ejemplo.py --perfiles 60

Listo cuando:
    El CSV pasa la validación sin errores bloqueantes y cada estrategia aparece al menos una vez.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.data import catalog as cat  # noqa: E402
from src.data import profiles, upload  # noqa: E402
from src.utils import get_path, load_config, set_seed  # noqa: E402

# Pesos de cada estrategia en el lote (suman 1).
PESOS_ESTRATEGIA = {"r.Reca champ": 0.35, "DARIA 1.6": 0.25, "DARIA 2.0": 0.15,
                    "15.Recalibration 2.0": 0.15, "14.Recalibration 1.0": 0.10}
PESOS_EDAD = [0.25, 0.30, 0.45]  # menores de 25, 25 a 30, mayores de 30
COLUMNAS = ["id_perfil", "estrategia", "segmento_estrategia", "producto", "canal", "rango_edad", "rango_score",
            "vintage", "cuentas_planeadas"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="02 — Genera data/mock/lote_ejemplo_sintetico.csv con perfiles inventados.")
    parser.add_argument("--perfiles", type=int, default=40, help="Cuántos perfiles generar (por defecto 40).")
    parser.add_argument("--sin-graficas", action="store_true", help="Sin efecto (este script no hace gráficas).")
    return parser.parse_args()


# ===== 1. Combinaciones válidas =====
def valid_combinations(config: dict) -> dict:
    """familia -> {"riesgo": [(segmento, producto, canal)], "linea": [...]} del dominio de los modelos.

    Usa el dominio de entrenamiento si los artefactos de las Fases 2–3 están en la máquina; si no,
    todas las combinaciones del catálogo (el lote sigue sirviendo para el modo simulado).
    """
    try:
        from src.serving.engine import get_engine, list_missing_inputs
        if list_missing_inputs(config):
            raise FileNotFoundError
        ctx = get_engine(config).context
        out = {}
        for fam in (cat.RECALIBRATION, cat.DARIA):
            line = sorted(k[1:] for k in ctx["domain_s1"] if k[0] == fam)
            risk = sorted(k[1:] for k in set(ctx["domain_s1"]) & set(ctx["domain_s3"]) if k[0] == fam)
            out[fam] = {"riesgo": risk, "linea": line}
        return {"fuente": "dominio de entrenamiento de los modelos publicados", **out}
    except Exception:
        out = {}
        for fam in (cat.RECALIBRATION, cat.DARIA):
            combos = [(s, p, c) for s in cat.SEGMENTS_BY_FAMILY[fam] for p in cat.PRODUCTS for c in cat.CHANNELS]
            out[fam] = {"riesgo": combos, "linea": combos}
        return {"fuente": "catálogo completo (no hay modelos en esta máquina)", **out}


# ===== 2. Perfiles =====
def build_batch(n: int, combos: dict, seed: int) -> pd.DataFrame:
    """n perfiles inventados, con semilla fija; cada estrategia aparece al menos una vez."""
    rng = np.random.default_rng(seed)
    names = list(PESOS_ESTRATEGIA)
    strategies = names + list(rng.choice(names, size=max(n - len(names), 0), p=list(PESOS_ESTRATEGIA.values())))
    rng.shuffle(strategies)
    rows = []
    for i, strategy in enumerate(strategies[:n], start=1):
        family = cat.STRATEGY_FAMILY[strategy]
        pool = combos[family]["linea" if strategy in cat.NOT_RISK_EVALUABLE else "riesgo"]
        segment, product, channel = pool[int(rng.integers(len(pool)))]
        vintages = [v for v in profiles.vintages() if strategy in profiles.strategies_for_vintage(v)]
        # Cuentas planeadas: lognormal alrededor de 300, redondeada a múltiplos de 50 (mínimo 50).
        accounts = int(max(50, round(float(rng.lognormal(np.log(300), 0.8)) / 50) * 50))
        rows.append({
            "id_perfil": f"P{i:03d}", "estrategia": strategy, "segmento_estrategia": segment, "producto": product,
            "canal": channel, "rango_edad": cat.AGE_TAGS[int(rng.choice(3, p=PESOS_EDAD))],
            "rango_score": cat.SCORES_BY_FAMILY[family][int(rng.integers(len(cat.SCORES_BY_FAMILY[family])))],
            "vintage": int(vintages[int(rng.integers(len(vintages)))]), "cuentas_planeadas": accounts,
        })
    return pd.DataFrame(rows, columns=COLUMNAS)


def main() -> int:
    args = parse_args()
    config = load_config()
    seed = set_seed(config["seed"])
    combos = valid_combinations(config)
    batch = build_batch(args.perfiles, combos, seed)

    # ===== 3. Validación con el mismo validador que la API =====
    data = batch.to_csv(index=False).encode("utf-8")
    df, findings = upload.read_csv_bytes(data)
    _, more, _ = upload.validate_profiles(df)
    findings += more
    if upload.has_blocking(findings):
        print("ERROR: el lote generado no pasa la validación:")
        print(upload.findings_to_frame(findings).to_string(index=False))
        return 1

    out = get_path(config, "mock_dir") / "lote_ejemplo_sintetico.csv"
    out.write_bytes(data)
    print("Resumen:")
    print(f"  Perfiles: {len(batch)} | combinaciones tomadas de: {combos['fuente']}")
    for strategy, n in batch["estrategia"].value_counts().items():
        print(f"    - {strategy}: {n}")
    print(f"  Cuentas planeadas: {batch['cuentas_planeadas'].sum():,} en total "
          f"({batch['cuentas_planeadas'].min()} a {batch['cuentas_planeadas'].max()} por perfil)")
    print(f"  Archivo escrito: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
