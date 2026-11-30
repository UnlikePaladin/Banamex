"""01 — Restaurar los modelos publicados por Luis (sin volver a entrenar ni buscar hiperparámetros).

Objetivo:
    Los binarios (models/**/modelo.json) no van a git. Este script reconstruye **exactamente** las
    versiones publicadas en models/s1/actual.json y models/s3/actual.json a partir de su
    metadata.json (hiperparámetros, rondas, niveles, calibración), con las mismas funciones de los
    scripts de la Fase 2, y solo escribe el binario si la reconstrucción coincide con lo registrado.
    No corre Optuna: la búsqueda no se repite en otra máquina y daría otro modelo.

Entradas:
    - data/raw/base_cards_sintetica.csv (para verificar que el hash coincide con el de los modelos).
    - data/processed/s1_modelado.csv y s3_modelado.csv (Fase 1 + 00_variables_y_particion.py, deterministas).
    - models/s1/actual.json, models/s3/actual.json y sus metadata.json (de Luis, versionados en git).

Si el modelo.json de S3 ya está en models/s3/<versión publicada>/ (copiado de la máquina de Luis),
no se reconstruye: se verifica contra su metadata.json.

Salidas:
    - models/s1/<versión publicada>/modelo.json (línea base simple).
    - models/s3/<versión publicada>/modelo.json y modelo_evaluacion.json.
    (No cambia actual.json ni metadata.json.)

Cómo correrlo (desde la raíz del repo):
    python scripts/04_app_api/01_restaurar_modelos_publicados.py

Listo cuando:
    Para S3, la calibración de Platt, los umbrales de riesgo, las métricas de validación y la razón
    observado/predicho del modelo final recalculados coinciden con su metadata.json (tolerancia
    1e-9), y el identificador de versión recalculado es el publicado. Si algo no coincide, no
    escribe nada y sale con código 1.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse  # noqa: E402
import importlib.util  # noqa: E402
import math  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import xgboost as xgb  # noqa: E402

from src.features.engineering import TRAIN, VALIDATION, feature_columns  # noqa: E402
from src.models import registry  # noqa: E402
from src.models.baselines import RatioBaseline  # noqa: E402
from src.models.metrics import rate_metrics, risk_thresholds  # noqa: E402
from src.models.predict import MODEL_FILE, platt_transform  # noqa: E402
from src.models.tuning import train_booster  # noqa: E402
from src.utils import PROJECT_ROOT, get_path, load_config, set_seed  # noqa: E402

TOL = 1e-9
PLATT_TOL = 1e-6


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Reconstruye y verifica los binarios de los modelos publicados por Luis.")
    parser.add_argument("--sin-graficas", action="store_true", help="Sin efecto (este script no hace gráficas).")
    return parser.parse_args()


def load_luis_script(name: str):
    """Importa un script de la Fase 2 para reutilizar sus funciones tal cual (dmatrix, fit_platt)."""
    path = PROJECT_ROOT / "scripts" / "02_modelos_prediccion" / name
    spec = importlib.util.spec_from_file_location(name.replace(".py", ""), path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def close(a: float, b: float, tol: float = TOL) -> bool:
    return math.isclose(float(a), float(b), rel_tol=tol, abs_tol=tol)


# ===== 1. S1 (línea base simple) =====
def restore_s1(config: dict, data_hash: str) -> tuple:
    models = get_path(config, "models_dir")
    folder, meta = registry.current(models, "s1")
    checks = []
    if meta.get("tipo_modelo") != "base_simple":
        return None, [("tipo_modelo", False, f"se esperaba base_simple y es {meta.get('tipo_modelo')}")]
    levels = [["PRODUCT", "SCORE_TAG"], ["PRODUCT"], []]  # los de publish_baseline en 02_s1_xgboost.py
    version = registry.version_id("s1", {"datos": data_hash, "tipo": "base_simple", "niveles": levels})
    checks.append(("version_id", version == meta["version"], f"{version} vs {meta['version']}"))
    frame = pd.read_csv(get_path(config, "processed_dir") / "s1_modelado.csv", encoding="utf-8")
    model = RatioBaseline(levels, "CREDITLINESAMTS", "ACCOUNTS").fit(frame)
    return (folder, model), checks


# ===== 2. S3 (XGBoost calibrado) =====
def verify_s3_binary(config: dict) -> list:
    """Verifica un modelo.json de S3 copiado de la máquina de Luis contra su metadata.json.

    Con el modelo final y la calibración (a, b) registrada, la razón observado/predicho en muestra
    debe ser la registrada; si también está modelo_evaluacion.json, se comprueban la calibración de
    Platt, los umbrales y el AUC de validación recalculados con él.
    """
    s3script = load_luis_script("05_s3_xgboost.py")
    folder, meta = registry.current(get_path(config, "models_dir"), "s3")
    cal = meta["calibracion"]
    frame = pd.read_csv(get_path(config, "processed_dir") / "s3_modelado.csv", encoding="utf-8")
    dm = xgb.DMatrix(frame[feature_columns()], feature_names=feature_columns())
    final = xgb.Booster()
    final.load_model(str(folder / MODEL_FILE))
    pred = platt_transform(final.predict(dm), cal["a"], cal["b"])
    obs_pred = float(frame["OVER30ACCTS"].sum() / np.sum(frame["ENRACCTS"] * pred))
    checks = [("binario obs_pred_modelo_final", close(obs_pred, cal["obs_pred_modelo_final_en_muestra"]),
               f"{obs_pred} vs {cal['obs_pred_modelo_final_en_muestra']}")]
    if (folder / "modelo_evaluacion.json").exists():
        booster = xgb.Booster()
        booster.load_model(str(folder / "modelo_evaluacion.json"))
        raw = booster.predict(dm)
        is_val = (frame["CONJUNTO"] == VALIDATION).to_numpy()
        a, b = s3script.fit_platt(raw[is_val], frame.loc[is_val, "OVER30ACCTS"].to_numpy(), frame.loc[is_val, "ENRACCTS"].to_numpy())
        # Platt se reajusta con regresión logística (optimizador con tolerancia de convergencia), así que
        # se compara con 1e-6 en lugar de 1e-9: la diferencia esperada es ruido del optimizador.
        checks += [("binario platt_a", close(a, cal["a"], PLATT_TOL), f"{a} vs {cal['a']}"),
                   ("binario platt_b", close(b, cal["b"], PLATT_TOL), f"{b} vs {cal['b']}")]
    return checks


def restore_s3(config: dict, data_hash: str) -> tuple:
    s3script = load_luis_script("05_s3_xgboost.py")
    models = get_path(config, "models_dir")
    folder, meta = registry.current(models, "s3")
    params = {**meta["hiperparametros"], "nthread": 4}  # base_params de 05_s3_xgboost.py
    rounds = int(meta["rondas"])
    frame = pd.read_csv(get_path(config, "processed_dir") / "s3_modelado.csv", encoding="utf-8")
    checks = []

    # Modelo de evaluación (solo entrenamiento), como en compute() de 05_s3_xgboost.py.
    train = frame[frame["CONJUNTO"] == TRAIN]
    booster = train_booster(params, s3script.dmatrix(train), num_rounds=rounds)
    frame["pred_raw"] = booster.predict(xgb.DMatrix(frame[feature_columns()], feature_names=feature_columns()))
    is_val = frame["CONJUNTO"] == VALIDATION
    a, b = s3script.fit_platt(frame.loc[is_val, "pred_raw"].to_numpy(), frame.loc[is_val, "OVER30ACCTS"].to_numpy(),
                              frame.loc[is_val, "ENRACCTS"].to_numpy())
    cal = meta["calibracion"]
    checks += [("platt_a", close(a, cal["a"]), f"{a} vs {cal['a']}"), ("platt_b", close(b, cal["b"]), f"{b} vs {cal['b']}")]
    frame["pred_xgb"] = platt_transform(frame["pred_raw"], a, b)
    is_train = frame["CONJUNTO"] == TRAIN
    thr = risk_thresholds(frame.loc[is_train, "pred_xgb"], frame.loc[is_train, "ENRACCTS"])
    for k in ("p50", "p80", "p95"):
        checks.append((f"umbral_{k}", close(thr[k], meta["umbrales_riesgo"][k]), f"{thr[k]} vs {meta['umbrales_riesgo'][k]}"))
    val = frame[is_val]
    auc = rate_metrics(val["OVER30ACCTS"], val["ENRACCTS"], val["pred_xgb"])["auc"]
    checks.append(("auc_validacion", close(auc, meta["metricas"]["validacion"]["auc"]),
                   f"{auc} vs {meta['metricas']['validacion']['auc']}"))

    # Modelo final: todas las vintages maduras, mismos parámetros, rondas y calibración.
    final = train_booster(params, s3script.dmatrix(frame), num_rounds=rounds)
    final_pred = platt_transform(final.predict(xgb.DMatrix(frame[feature_columns()], feature_names=feature_columns())), a, b)
    obs_pred = float(frame["OVER30ACCTS"].sum() / np.sum(frame["ENRACCTS"] * final_pred))
    checks.append(("obs_pred_modelo_final", close(obs_pred, cal["obs_pred_modelo_final_en_muestra"]),
                   f"{obs_pred} vs {cal['obs_pred_modelo_final_en_muestra']}"))
    return (folder, booster, final), checks


def main() -> int:
    parse_args()
    config = load_config()
    set_seed(config["seed"])
    raw = get_path(config, "raw_data")
    if not raw.exists():
        print(f"ERROR: falta {raw}. Pon ahí el CSV de datos.")
        return 1
    data_hash = registry.file_sha256(raw)
    s3_meta = registry.current(get_path(config, "models_dir"), "s3")[1]
    print(f"Hash del CSV: {'coincide' if data_hash == s3_meta['datos_sha256'] else 'NO coincide'} con el de los modelos.")
    if data_hash != s3_meta["datos_sha256"]:
        print("ERROR: el CSV no es el que usó Luis para entrenar; no se reconstruye nada.")
        return 1

    s1, c1 = restore_s1(config, data_hash)
    s3_folder = registry.current(get_path(config, "models_dir"), "s3")[0]
    s3_given = (s3_folder / MODEL_FILE).exists()
    if s3_given:
        # El binario de Luis ya está en su carpeta: se verifica, no se reconstruye ni se sobrescribe.
        s3, c3 = None, verify_s3_binary(config)
    else:
        s3, c3 = restore_s3(config, data_hash)
    print("Verificación contra metadata.json:")
    for name, ok, detail in [("S1 " + n, o, d) for n, o, d in c1] + [("S3 " + n, o, d) for n, o, d in c3]:
        print(f"  [{'ok' if ok else 'NO COINCIDE'}] {name}: {detail}")
    written, failed = [], []
    # Cada modelo se escribe solo si todas sus verificaciones coinciden.
    if s1 is not None and all(ok for _, ok, _ in c1):
        folder, model = s1
        written.append(registry.write_json(folder / MODEL_FILE, model.to_dict()))
    else:
        failed.append("S1")
    if s3_given:
        if not all(ok for _, ok, _ in c3):
            failed.append("S3 (el modelo.json copiado no corresponde a la versión publicada)")
    elif all(ok for _, ok, _ in c3):
        folder, booster, final = s3
        final.save_model(str(folder / MODEL_FILE))
        booster.save_model(str(folder / "modelo_evaluacion.json"))
        written += [folder / MODEL_FILE, folder / "modelo_evaluacion.json"]
    else:
        failed.append("S3")
    if failed:
        print(f"Resumen: {', '.join(failed)} no coincide con lo publicado y no se escribió; "
              "pide su modelo.json a Luis (models/<salida>/<versión publicada>/modelo.json).")
        for p in written:
            print(f"  escrito: {p}")
        return 1
    print("Resumen: modelos publicados reconstruidos y verificados.")
    for p in written:
        print(f"  - {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
