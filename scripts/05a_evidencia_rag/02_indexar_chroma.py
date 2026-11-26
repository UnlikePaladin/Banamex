"""02 — Indexar la base documental en Chroma con embeddings locales de Ollama.

Objetivo:
    Reconstruir desde cero, con un solo comando, el índice vectorial persistente de los
    fragmentos de data/knowledge/. Los embeddings se calculan en la máquina con Ollama y el
    modelo nomic-embed-text (decisión del proyecto); no se usa la función de embeddings por
    defecto de Chroma (descarga de internet) y la telemetría de Chroma está desactivada.

Entradas:
    - data/knowledge/*.md (ruta "knowledge_dir").
    - configs/config.json: ollama.host (o la variable de entorno OLLAMA_HOST),
      ollama.embedding_model y ollama.chroma_collection.
    - src/rag/index.py: check_ollama, build_index.

Salidas:
    - data/chroma/ (ruta "chroma_dir"): colección "base_documental" reconstruida. Solo se
      borra y recrea la colección, no la carpeta.

Cómo correrlo (desde la raíz del repo):
    python scripts/05a_evidencia_rag/02_indexar_chroma.py
    python scripts/05a_evidencia_rag/02_indexar_chroma.py --sin-graficas

    Requisitos: Ollama corriendo (ollama serve) y el modelo descargado (ollama pull nomic-embed-text).
    Si falta algo, el script lo dice e imprime los pasos exactos.

Listo cuando:
    Termina con código 0 y la colección tiene tantos fragmentos como la base documental.
"""

# Encabezado estándar: agrega la raíz del repo a sys.path para poder importar src.
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse  # noqa: E402
from urllib.parse import urlparse  # noqa: E402

from src.rag.chunking import load_fragments  # noqa: E402
from src.rag.index import build_index, check_ollama  # noqa: E402
from src.utils import get_path, load_config, set_seed  # noqa: E402

LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1", "0.0.0.0"}


# ===== 1. Argumentos =====
def parse_args() -> argparse.Namespace:
    """Lee los argumentos de la línea de comandos."""
    parser = argparse.ArgumentParser(
        description=(
            "02 — Reconstruye el índice Chroma de la base documental (data/chroma/) con embeddings "
            "locales de Ollama (nomic-embed-text). Verifica antes que Ollama responda y que el modelo exista."
        )
    )
    parser.add_argument(
        "--sin-graficas",
        action="store_true",
        help="Se acepta por convención; este paso no genera gráficas.",
    )
    return parser.parse_args()


# ===== 2. Cálculo =====
def is_local_host(host: str) -> bool:
    """True si la dirección de Ollama apunta a esta máquina."""
    parsed = urlparse(host if "://" in host else f"http://{host}")
    return (parsed.hostname or "") in LOCAL_HOSTS


def compute(config: dict) -> dict:
    """Verifica Ollama y reconstruye el índice.

    Devuelve:
        {"ollama": resultado de check_ollama, "indice": resumen de build_index o None,
         "esperados": fragmentos de la base documental, "error": texto o None}.
    """
    status = check_ollama(config)
    results = {"ollama": status, "indice": None, "esperados": None, "error": None}
    if not status["ok"]:
        return results
    results["esperados"] = len(load_fragments(get_path(config, "knowledge_dir")))
    try:
        results["indice"] = build_index(config)
    except ValueError as exc:
        results["error"] = f"{exc}\n  Corrige los documentos y revisa con: python scripts/05a_evidencia_rag/01_base_documental.py"
    return results


# ===== 3. Guardado =====
def save_results(results: dict, config: dict) -> list:
    """El índice lo escribe build_index() en data/chroma/; aquí solo se reporta la ruta."""
    return [results["indice"]["ruta"]] if results["indice"] else []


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
    status = results["ollama"]
    print("Resumen del índice:")
    print(f"  Ollama: {status['host']}   Modelo de embeddings: {status['modelo']}")
    if not is_local_host(status["host"]):
        print("  Aviso: el host de Ollama no es local; la regla del proyecto es que todo corra en esta máquina.")

    if not status["ok"]:
        print(f"\nFALLA: {status['problema']}")
        print("Pasos para resolverlo:")
        for i, step in enumerate(status["pasos"], start=1):
            print(f"  {i}. {step}")
        print("Después vuelve a correr: python scripts/05a_evidencia_rag/02_indexar_chroma.py")
        return 1
    if results["error"]:
        print(f"\nFALLA: {results['error']}")
        return 1

    written = save_results(results, config)
    if not args.sin_graficas:
        written += make_charts(results, config)
    index = results["indice"]
    print(f"  Colección: {index['coleccion']}   Documentos: {index['documentos']}   "
          f"Fragmentos indexados: {index['fragmentos']} (esperados: {results['esperados']})")
    print(f"  Hash de la base documental: {index['base_documental']}")
    print("  Escrito:")
    for path in written:
        print(f"    - {path}")
    if index["fragmentos"] != results["esperados"]:
        print("\nFALLA: el índice no tiene todos los fragmentos de la base documental.")
        return 1
    print("\nListo: índice reconstruido con embeddings locales.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
