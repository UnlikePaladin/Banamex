"""01 — Verificar Ollama.

Objetivo:
    Comprobar que el servidor local de Ollama responde, que el modelo configurado está
    descargado y medir la latencia de una pregunta corta. Si falta algo, imprime los pasos
    exactos para resolverlo.

Entradas:
    - configs/config.json (clave "ollama": host, model, timeout_seconds).
    - Variables de entorno opcionales OLLAMA_HOST y OLLAMA_MODEL (sobrescriben la config).

Salidas:
    - Informe en la terminal (no escribe archivos).

Cómo correrlo (desde la raíz del repo):
    python scripts/05b_asistente/01_verificar_ollama.py
    OLLAMA_MODEL=qwen3.5:9b python scripts/05b_asistente/01_verificar_ollama.py

Listo cuando:
    Detecta con mensajes claros un Ollama apagado o un modelo faltante (código de salida 1)
    y, si todo está bien, muestra la latencia (código 0).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse  # noqa: E402
import time  # noqa: E402

from src.assistant.llm import LLMUnavailable, get_settings, make_ollama_llm, model_is_available  # noqa: E402
from src.utils import load_config, set_seed  # noqa: E402


# ===== 1. Argumentos =====
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="01 — Comprueba el servidor de Ollama, el modelo y la latencia.")
    parser.add_argument("--sin-graficas", action="store_true", help="Sin efecto (este script no hace gráficas).")
    return parser.parse_args()


# ===== 2. Comprobaciones =====
def main() -> int:
    parse_args()
    config = load_config()
    set_seed(config["seed"])
    settings = get_settings(config)
    print(f"Servidor: {settings.host} | Modelo: {settings.model} | Espera máxima: {settings.timeout_seconds:.0f} s")

    # 2.1 Servidor: list_models lanza LLMUnavailable si no hay conexión.
    try:
        available = model_is_available(settings)
    except LLMUnavailable as exc:
        print(f"ERROR: {exc}")
        print("Qué hacer:\n  1. Instala Ollama desde https://ollama.com/download (programa aparte del entorno de Python).\n"
              "  2. Ábrelo o corre en otra terminal: ollama serve\n  3. Vuelve a correr este script.")
        return 1
    print("  Servidor: responde.")

    # 2.2 Modelo descargado.
    if not available:
        print(f"ERROR: el modelo '{settings.model}' no está descargado.")
        print(f"Qué hacer:\n  ollama pull {settings.model}\n  (pesa varios GB; revisa el espacio libre en disco antes).")
        return 1
    print("  Modelo: descargado.")

    # 2.3 Latencia de una pregunta corta (temperatura 0, semilla fija).
    llm = make_ollama_llm(config, seed=config["seed"])
    start = time.perf_counter()
    try:
        reply = llm([{"role": "user", "content": "Responde solo con la palabra: listo"}], None)
    except LLMUnavailable as exc:
        print(f"ERROR: {exc}\nQué hacer: aumenta ollama.timeout_seconds en configs/config.json o revisa la memoria libre.")
        return 1
    seconds = time.perf_counter() - start
    print(f"  Pregunta corta: {seconds:.1f} s (respuesta: {reply.strip()[:40]!r})")

    # 2.4 Salida restringida (parámetro format): se informa, el clasificador funciona con o sin ella.
    llm([{"role": "user", "content": "Devuelve {\"ok\": true}"}],
        {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]})
    supported = llm.state["format_supported"]
    print(f"  Salida restringida (format con esquema JSON): {'soportada' if supported else 'NO soportada; se usa JSON por prompt + validación'}")
    print("Resumen: Ollama listo.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
