"""03 — Probar la recuperación de definiciones (C7) en la base documental.

Objetivo:
    Lanzar preguntas de definición contra el índice y comprobar que el fragmento esperado
    queda entre los primeros 3 resultados; además, que preguntas ajenas al tema no reciban
    definición (define_term devuelve "sin_evidencia") y que todos los paquetes C7 cumplan
    el contrato. Muestra en terminal los fragmentos recuperados con su fuente.

Entradas:
    - Índice de Chroma en data/chroma/ (lo crea 02_indexar_chroma.py).
    - Ollama corriendo con el modelo de embeddings de configs/config.json.
    - src/rag/retrieve.py (retrieve) y src/evidence/terms.py (define_term).

Salidas:
    - reports/05a_evidencia_rag/recuperacion.csv: una fila por pregunta, con el título
      esperado, su posición, los 3 primeros fragmentos (título, fuente, puntaje) y el
      estado del paquete C7.

Cómo correrlo (desde la raíz del repo):
    python scripts/05a_evidencia_rag/03_probar_recuperacion.py
    python scripts/05a_evidencia_rag/03_probar_recuperacion.py --sin-graficas

Listo cuando:
    Termina con código 0: en todas las preguntas de definición el título esperado está
    entre los primeros 3, las preguntas fuera de tema dan "sin_evidencia" y todos los
    paquetes C7 cumplen validate_evidence. Las paráfrasis exploratorias solo se reportan.
"""

# Encabezado estándar: agrega la raíz del repo a sys.path para poder importar src.
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse  # noqa: E402
import csv  # noqa: E402
from typing import List, Optional, Tuple  # noqa: E402

from src.evidence.contract import validate_evidence  # noqa: E402
from src.evidence.terms import define_term  # noqa: E402
from src.rag.chunking import knowledge_hash  # noqa: E402
from src.rag.index import check_ollama, open_collection  # noqa: E402
from src.rag.retrieve import retrieve  # noqa: E402
from src.utils import get_path, load_config, set_seed  # noqa: E402

TOP_K = 3

# Preguntas de definición (bloqueantes): (pregunta, título esperado entre los primeros 3).
DEFINITION_QUESTIONS: List[Tuple[str, str]] = [
    ("¿Qué significa GCL?", "GCL (pérdida bruta)"),
    ("¿Qué es NCL?", "NCL (pérdida neta)"),
    ("¿Qué es una pérdida bruta?", "GCL (pérdida bruta)"),
    ("¿Qué es Over30?", "Over30 (mora de más de 30 días)"),
    ("¿Qué es la mora de más de 30 días?", "Over30 (mora de más de 30 días)"),
    ("¿Qué quiere decir MOB?", "MOB (month on books)"),
    ("¿Qué es una vintage?", "Vintage"),
    ("¿Qué es el booking?", "Booking"),
    ("¿Qué es una cohorte?", "Cohorte / perfil"),
    ("¿Qué son las cuentas expuestas?", "Cuentas expuestas (ENRACCTS)"),
    ("¿Qué es la recuperación?", "Recuperación"),
    ("¿Qué es la línea de crédito promedio?", "Línea promedio esperada (S1)"),
    ("¿Cómo se calcula el monto total esperado?", "Monto total esperado (S2)"),
    ("¿Qué es la tasa de impago esperada?", "Tasa de impago esperada (S3)"),
    ("¿Qué significa estrategia sugerida?", "Estrategia sugerida (S4)"),
    ("¿Qué quiere decir \"Sin diferencia concluyente\"?", "Sin diferencia concluyente"),
    ("¿Qué es SHAP?", "SHAP"),
    ("¿SHAP indica causalidad?", "SHAP no es causal"),
    ("¿Por qué SHAP está en escala logit?", "SHAP en la tasa de impago (escala logit)"),
    ("¿Cuáles son los niveles de riesgo?", "Niveles de riesgo"),
    ("¿Qué pasa si un perfil tiene riesgo crítico?", "Riesgo crítico y alerta de revisión"),
    ("¿Qué significa confianza baja?", "Confianza"),
    ("¿Qué es la estrategia r.Reca champ?", "r.Reca champ"),
    ("¿Qué es DARIA 1.6?", "DARIA 1.6"),
    ("¿Por qué DARIA 2.0 no es evaluable en riesgo?", "DARIA 2.0 (no evaluable en riesgo)"),
    ("¿Qué rangos de score tiene DARIA?", "Rangos de score de DARIA"),
    ("¿Qué segmentos tiene Recalibration?", "Segmentos de Recalibration"),
    ("¿Qué es un paquete de evidencia?", "Paquete de evidencia"),
]

# Preguntas ajenas al tema (bloqueantes): define_term debe devolver "sin_evidencia".
OFF_TOPIC_QUESTIONS: List[str] = [
    "receta de pozole con chile",
    "¿Quién ganó el mundial de futbol?",
    "capital de Francia",
]

# Paráfrasis sin el nombre del término (exploratorias, no bloquean): miden solo la parte
# vectorial de la búsqueda.
EXPLORATORY_QUESTIONS: List[Tuple[str, str]] = [
    ("¿Qué pasa con las cuentas que no pagan más de un mes?", "Over30 (mora de más de 30 días)"),
    ("¿Cuánto se pierde antes de descontar lo recuperado?", "GCL (pérdida bruta)"),
    ("¿Cuál es el límite de crédito que se da en promedio?", "Línea promedio esperada (S1)"),
    ("¿Cuánto crédito implica abrir muchas tarjetas de un perfil?", "Monto total esperado (S2)"),
    ("¿Qué tan probable es que las cuentas caigan en atraso en seis meses?", "Tasa de impago esperada (S3)"),
    ("¿La herramienta rechaza solicitudes?", "Riesgo crítico y alerta de revisión"),
    ("¿Cuándo tiene una cohorte suficiente historia?", "Horizonte de 6 meses y cohorte madura"),
    ("¿La explicación del modelo demuestra causas?", "SHAP no es causal"),
    ("Mes y año en que se abrieron las tarjetas", "Vintage"),
    ("¿Qué tan respaldada está la estimación?", "Confianza"),
]


# ===== 1. Argumentos =====
def parse_args() -> argparse.Namespace:
    """Lee los argumentos de la línea de comandos."""
    parser = argparse.ArgumentParser(
        description=(
            "03 — Prueba la recuperación de definiciones (C7): el fragmento esperado debe quedar entre "
            "los primeros 3. Escribe reports/05a_evidencia_rag/recuperacion.csv."
        )
    )
    parser.add_argument(
        "--sin-graficas",
        action="store_true",
        help="Se acepta por convención; este paso no genera gráficas.",
    )
    parser.add_argument(
        "--detalle",
        action="store_true",
        help="Muestra en terminal el texto completo de cada fragmento recuperado (por defecto, solo título y fuente).",
    )
    return parser.parse_args()


# ===== 2. Cálculo =====
def check_prerequisites(config: dict) -> Optional[str]:
    """Devuelve un mensaje con los pasos a seguir si falta Ollama o el índice; None si todo está listo."""
    status = check_ollama(config)
    if not status["ok"]:
        steps = "\n".join(f"  {i}. {s}" for i, s in enumerate(status["pasos"], start=1))
        return f"{status['problema']}\nPasos para resolverlo:\n{steps}"
    try:
        indexed = (open_collection(config).metadata or {}).get("base_documental")
    except LookupError as exc:
        return str(exc)
    current = knowledge_hash(get_path(config, "knowledge_dir"))
    if indexed != current:
        return (f"El índice ({indexed}) no corresponde a la base documental actual ({current}). "
                "Reconstrúyelo con: python scripts/05a_evidencia_rag/02_indexar_chroma.py")
    return None


def evaluate_question(question: str, expected: Optional[str], kind: str, config: dict) -> dict:
    """Recupera los primeros TOP_K fragmentos y arma el renglón del reporte."""
    top = retrieve(question, k=TOP_K, config=config)
    package = define_term(question, config=config, k=TOP_K)
    titles = [r["titulo"] for r in top]
    position = titles.index(expected) + 1 if expected in titles else None
    row = {
        "tipo": kind,
        "pregunta": question,
        "titulo_esperado": expected or "",
        "posicion_esperada": position if position is not None else "",
        "en_top3": position is not None if expected else "",
        "estado_c7": package["estado"],
        "fragmentos_c7": len(package["fragmentos"]),
        "errores_contrato": "; ".join(validate_evidence(package)),
    }
    for i in range(TOP_K):
        hit = top[i] if i < len(top) else {"titulo": "", "fuente": "", "puntaje": ""}
        row[f"titulo_{i + 1}"] = hit["titulo"]
        row[f"fuente_{i + 1}"] = hit["fuente"]
        row[f"puntaje_{i + 1}"] = hit["puntaje"]
    row["_top"] = top
    return row


def compute(config: dict) -> dict:
    """Evalúa las tres listas de preguntas. Devuelve {"filas": [...]}."""
    rows = [evaluate_question(q, t, "definicion", config) for q, t in DEFINITION_QUESTIONS]
    rows += [evaluate_question(q, None, "fuera_de_tema", config) for q in OFF_TOPIC_QUESTIONS]
    rows += [evaluate_question(q, t, "exploratoria", config) for q, t in EXPLORATORY_QUESTIONS]
    return {"filas": rows}


# ===== 3. Guardado =====
def save_results(results: dict, config: dict) -> list:
    """Escribe recuperacion.csv (UTF-8) y devuelve la lista de archivos escritos."""
    out = get_path(config, "reports_dir") / "05a_evidencia_rag" / "recuperacion.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    columns = [c for c in results["filas"][0] if not c.startswith("_")]
    with open(out, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results["filas"])
    return [out]


# ===== 4. Gráficas =====
def make_charts(results: dict, config: dict) -> list:
    """Este paso no tiene gráficas; la función existe por la estructura estándar."""
    return []


# ===== 5. Programa principal =====
def print_row(row: dict, detail: bool) -> None:
    """Imprime una pregunta con sus fragmentos recuperados y su fuente."""
    if row["tipo"] == "fuera_de_tema":
        mark = "OK " if row["estado_c7"] == "sin_evidencia" else "MAL"
    else:
        mark = "OK " if row["en_top3"] else ("MAL" if row["tipo"] == "definicion" else " - ")
    print(f"[{mark}] ({row['tipo']}) {row['pregunta']}  ->  C7: {row['estado_c7']}")
    for i, hit in enumerate(row["_top"], start=1):
        print(f"      {i}. {hit['titulo']}  [{hit['fuente']}]  puntaje {hit['puntaje']:.2f}")
        if detail:
            print(f"         {hit['texto']}")


def main() -> int:
    """Corre el paso completo. Devuelve 0 si todo salió bien y 1 si hubo una falla bloqueante."""
    args = parse_args()
    config = load_config()
    set_seed(config["seed"])

    problem = check_prerequisites(config)
    if problem:
        print(f"FALLA: {problem}")
        return 1

    results = compute(config)
    written = save_results(results, config)
    if not args.sin_graficas:
        written += make_charts(results, config)

    rows = results["filas"]
    for row in rows:
        print_row(row, args.detalle)

    definition = [r for r in rows if r["tipo"] == "definicion"]
    off_topic = [r for r in rows if r["tipo"] == "fuera_de_tema"]
    exploratory = [r for r in rows if r["tipo"] == "exploratoria"]
    miss = [r for r in definition if not r["en_top3"]]
    first = [r for r in definition if r["posicion_esperada"] == 1]
    leaked = [r for r in off_topic if r["estado_c7"] != "sin_evidencia"]
    contract = [r for r in rows if r["errores_contrato"]]
    ok_definitions = [r for r in definition if r["estado_c7"] != "ok"]

    print("\nResumen de la recuperación:")
    print(f"  Definiciones: {len(definition) - len(miss)}/{len(definition)} con el esperado entre los primeros "
          f"{TOP_K} ({len(first)} en primer lugar)")
    print(f"  Fuera de tema con 'sin_evidencia': {len(off_topic) - len(leaked)}/{len(off_topic)}")
    print(f"  Paráfrasis exploratorias (no bloquean): "
          f"{sum(1 for r in exploratory if r['en_top3'])}/{len(exploratory)} entre los primeros {TOP_K}")
    print(f"  Paquetes C7 que no cumplen el contrato: {len(contract)}")
    print("  Archivos escritos:")
    for path in written:
        print(f"    - {path}")

    failed = False
    for label, bad in (
        ("definiciones fuera de los primeros 3", miss),
        ("definiciones cuyo paquete C7 no quedó en estado 'ok'", ok_definitions),
        ("preguntas fuera de tema que recibieron definición", leaked),
        ("paquetes C7 que no cumplen el contrato", contract),
    ):
        if bad:
            failed = True
            print(f"\nFALLA: {label}:")
            for row in bad:
                print(f"  - {row['pregunta']} {row['errores_contrato']}".rstrip())
    if failed:
        return 1
    print("\nListo: todas las definiciones esperadas aparecen entre los primeros resultados.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
