"""01 — Base documental: valida y divide en fragmentos los documentos del RAG.

Objetivo:
    Revisar que los documentos de data/knowledge/*.md estén listos para el índice: que
    cada término del glosario de CLAUDE.md (§13) y cada tema de la Fase 5A tenga su
    documento, y que ningún fragmento esté vacío, sea demasiado largo, repita id o nombre
    de búsqueda, ni afirme causalidad.

Entradas:
    - data/knowledge/*.md (ruta "knowledge_dir" de configs/config.json).
    - CLAUDE.md, sección "## 13. Glosario mínimo" (términos obligatorios).
    - src/rag/chunking.py: load_fragments, validate_fragments, term_aliases, parse_glossary_terms.

Salidas:
    - reports/05a_evidencia_rag/fragmentos.csv: un renglón por fragmento (id, fuente,
      título, caracteres, nombres de búsqueda y texto).

Cómo correrlo (desde la raíz del repo):
    python scripts/05a_evidencia_rag/01_base_documental.py
    python scripts/05a_evidencia_rag/01_base_documental.py --sin-graficas

Listo cuando:
    Termina con código 0: todos los términos del glosario y temas de la fase tienen
    documento, y validate_fragments no reporta errores (ninguno afirma causalidad).
"""

# Encabezado estándar: agrega la raíz del repo a sys.path para poder importar src.
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse  # noqa: E402
import csv  # noqa: E402
from typing import Dict, List  # noqa: E402

from src.rag.chunking import (  # noqa: E402
    knowledge_hash,
    lexical_key,
    load_documents,
    load_fragments,
    parse_glossary_terms,
    term_aliases,
    validate_fragments,
)
from src.utils import PROJECT_ROOT, get_path, load_config, set_seed  # noqa: E402

# Temas que pide la Fase 5A (PLAN.md) además del glosario de CLAUDE.md. Cada uno debe ser
# el nombre de búsqueda de algún fragmento.
REQUIRED_TOPICS = [
    "Over30", "MOB", "vintage", "booking", "cohorte", "perfil", "GCL", "NCL", "recuperación",
    "cuentas expuestas", "ENRACCTS", "S1", "S2", "S3", "S4", "estrategia sugerida",
    "sin diferencia concluyente", "SHAP", "escala logit", "niveles de riesgo", "riesgo crítico",
    "confianza", "estrategias", "Recalibration 1.0", "Recalibration 2.0", "r.Reca champ",
    "DARIA 1.6", "DARIA 2.0", "segmento de estrategia", "rango de score",
]


# ===== 1. Argumentos =====
def parse_args() -> argparse.Namespace:
    """Lee los argumentos de la línea de comandos."""
    parser = argparse.ArgumentParser(
        description=(
            "01 — Valida y divide en fragmentos data/knowledge/*.md; comprueba que cada término "
            "del glosario de CLAUDE.md tenga documento y que no haya lenguaje causal. "
            "Escribe reports/05a_evidencia_rag/fragmentos.csv."
        )
    )
    parser.add_argument(
        "--sin-graficas",
        action="store_true",
        help="Se acepta por convención; este paso no genera gráficas.",
    )
    return parser.parse_args()


# ===== 2. Cálculo =====
def find_missing_terms(terms: List[str], fragments: List[Dict[str, str]]) -> List[str]:
    """Términos que no son nombre de búsqueda de ningún fragmento (comparados con lexical_key)."""
    known = {lexical_key(a) for frag in fragments for a in term_aliases(frag)}
    return [t for t in terms if lexical_key(t) not in known]


def compute(config: dict) -> dict:
    """Lee los documentos, los fragmenta y valida.

    Devuelve:
        {"documentos", "fragmentos", "errores", "glosario", "faltan_glosario", "faltan_temas", "hash"}.
    """
    knowledge_dir = get_path(config, "knowledge_dir")
    documents = load_documents(knowledge_dir)
    fragments = load_fragments(knowledge_dir)
    errors = validate_fragments(fragments)
    if not documents:
        errors.append(f"No hay documentos .md en {knowledge_dir}.")

    # Qué hace: lee los términos del glosario mínimo directamente de CLAUDE.md, así la regla
    # sigue al glosario si se agrega un término. Por qué: es la condición de "listo" de la fase.
    claude_md = (PROJECT_ROOT / "CLAUDE.md").read_text(encoding="utf-8")
    glossary = parse_glossary_terms(claude_md)
    if not glossary:
        errors.append("No se encontraron términos en la sección 13 (glosario) de CLAUDE.md.")

    return {
        "documentos": documents,
        "fragmentos": fragments,
        "errores": errors,
        "glosario": glossary,
        "faltan_glosario": find_missing_terms(glossary, fragments),
        "faltan_temas": find_missing_terms(REQUIRED_TOPICS, fragments),
        "hash": knowledge_hash(knowledge_dir),
    }


# ===== 3. Guardado =====
def save_results(results: dict, config: dict) -> list:
    """Escribe fragmentos.csv (UTF-8) y devuelve la lista de archivos escritos."""
    out = get_path(config, "reports_dir") / "05a_evidencia_rag" / "fragmentos.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "fuente", "titulo", "caracteres", "nombres_busqueda", "texto"])
        for frag in results["fragmentos"]:
            writer.writerow([
                frag["id"], frag["fuente"], frag["titulo"], len(frag["texto"]),
                "; ".join(term_aliases(frag)), frag["texto"],
            ])
    return [out]


# ===== 4. Gráficas =====
def make_charts(results: dict, config: dict) -> list:
    """Este paso no tiene gráficas; la función existe por la estructura estándar."""
    return []


# ===== 5. Programa principal =====
def main() -> int:
    """Corre el paso completo. Devuelve 0 si todo salió bien y 1 si hubo una falla bloqueante."""
    args = parse_args()
    config = load_config()
    set_seed(config["seed"])

    results = compute(config)
    written = save_results(results, config)
    if not args.sin_graficas:
        written += make_charts(results, config)

    print("Resumen de la base documental:")
    print(f"  Documentos: {len(results['documentos'])}   Fragmentos: {len(results['fragmentos'])}")
    print(f"  Hash de la base documental: {results['hash']}")
    print(f"  Términos del glosario de CLAUDE.md: {len(results['glosario'])} "
          f"({len(results['glosario']) - len(results['faltan_glosario'])} con documento)")
    print(f"  Temas de la Fase 5A: {len(REQUIRED_TOPICS)} "
          f"({len(REQUIRED_TOPICS) - len(results['faltan_temas'])} con documento)")
    print(f"  Errores de validación: {len(results['errores'])}")
    print("  Archivos escritos:")
    for path in written:
        print(f"    - {path}")

    failed = False
    if results["faltan_glosario"]:
        failed = True
        print("\nFALLA: términos del glosario sin documento (agrega una sección '## Término' o el "
              "término en 'Otros nombres:'):")
        for term in results["faltan_glosario"]:
            print(f"  - {term}")
    if results["faltan_temas"]:
        failed = True
        print("\nFALLA: temas de la Fase 5A sin documento:")
        for term in results["faltan_temas"]:
            print(f"  - {term}")
    if results["errores"]:
        failed = True
        print("\nFALLA: errores en los fragmentos:")
        for error in results["errores"]:
            print(f"  - {error}")
    if failed:
        return 1
    print("\nListo: cada término tiene documento y ningún fragmento afirma causalidad.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
