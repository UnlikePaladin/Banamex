"""Cliente mínimo del modelo de lenguaje local (Ollama).

Qué hace:
    Lee la configuración de Ollama (servidor, modelo, tiempo máximo de espera), comprueba
    que el servidor y el modelo están disponibles y ofrece dos llamadas: una que devuelve
    JSON (clasificador) y otra que devuelve texto (redactor).

Por qué existe:
    El clasificador y el redactor no dependen directamente de Ollama, sino de un "llm"
    (una función que recibe mensajes y devuelve texto). Así las pruebas pasan un llm falso
    y no necesitan el servidor.

Variables de entorno opcionales (no cambian configs/config.json):
    OLLAMA_HOST  -> sobrescribe config["ollama"]["host"].
    OLLAMA_MODEL -> sobrescribe config["ollama"]["model"] (útil para probar con otro modelo
                    local si llama3.1:8b no está descargado).
"""

import json
import os
import re
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

Messages = List[Dict[str, str]]
# Un llm recibe los mensajes y, opcionalmente, un esquema JSON; devuelve el texto de la respuesta.
LLM = Callable[[Messages, Optional[Dict[str, Any]]], str]


class LLMUnavailable(RuntimeError):
    """El servidor de Ollama no responde, el modelo no está o se agotó el tiempo de espera."""


@dataclass
class OllamaSettings:
    """Configuración efectiva de Ollama (config.json + variables de entorno)."""

    host: str
    model: str
    timeout_seconds: float


def get_settings(config: Dict[str, Any]) -> OllamaSettings:
    """Devuelve la configuración de Ollama, aplicando OLLAMA_HOST y OLLAMA_MODEL si existen."""
    cfg = config.get("ollama", {})
    return OllamaSettings(
        host=os.environ.get("OLLAMA_HOST") or cfg.get("host", "http://localhost:11434"),
        model=os.environ.get("OLLAMA_MODEL") or cfg.get("model", "llama3.1:8b"),
        timeout_seconds=float(cfg.get("timeout_seconds", 60)),
    )


def _client(settings: OllamaSettings):
    """Crea el cliente de Ollama (import diferido: las pruebas sin Ollama no lo necesitan)."""
    import ollama

    return ollama.Client(host=settings.host, timeout=settings.timeout_seconds)


def list_models(settings: OllamaSettings) -> List[str]:
    """Nombres de los modelos descargados en el servidor. Lanza LLMUnavailable si no responde."""
    try:
        response = _client(settings).list()
    except Exception as exc:  # el cliente lanza errores de conexión de httpx
        raise LLMUnavailable(f"El servidor de Ollama en {settings.host} no responde ({exc}).") from exc
    return [m.model for m in response.models]


def model_is_available(settings: OllamaSettings) -> bool:
    """True si el modelo configurado está descargado (acepta 'nombre' o 'nombre:latest')."""
    names = list_models(settings)
    wanted = settings.model if ":" in settings.model else settings.model + ":latest"
    return wanted in names or settings.model in names


def make_ollama_llm(config: Dict[str, Any], seed: int = 42) -> LLM:
    """Crea un llm que llama a Ollama con temperatura 0 y semilla fija.

    Si se pasa un esquema, primero pide salida restringida (parámetro `format`); si la
    versión de Ollama o el modelo no la soportan (error 501 o 400), repite la llamada sin
    `format`: el prompt ya pide JSON y el clasificador valida la respuesta en Python.
    """
    settings = get_settings(config)
    client = _client(settings)
    # Recuerda si la salida restringida falló una vez, para no repetir la llamada fallida.
    state = {"format_supported": True}

    def call(messages: Messages, schema: Optional[Dict[str, Any]] = None) -> str:
        kwargs: Dict[str, Any] = {"options": {"temperature": 0, "seed": seed}}
        try:
            if schema is not None and state["format_supported"]:
                try:
                    return client.chat(model=settings.model, messages=messages, format=schema, **kwargs).message.content
                except Exception as exc:
                    if getattr(exc, "status_code", None) not in (400, 501):
                        raise
                    state["format_supported"] = False
            return client.chat(model=settings.model, messages=messages, **kwargs).message.content
        except Exception as exc:
            raise LLMUnavailable(f"Ollama no respondió con el modelo {settings.model} ({exc}).") from exc

    call.settings = settings  # type: ignore[attr-defined]
    call.state = state  # type: ignore[attr-defined]
    return call


def parse_json_object(text: str) -> Optional[Dict[str, Any]]:
    """Extrae el primer objeto JSON de un texto (tolera texto o ``` alrededor); None si no hay."""
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    start = text.find("{")
    while start != -1:
        depth = 0
        for end in range(start, len(text)):
            if text[end] == "{":
                depth += 1
            elif text[end] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        value = json.loads(text[start:end + 1])
                        return value if isinstance(value, dict) else None
                    except json.JSONDecodeError:
                        break
        start = text.find("{", start + 1)
    return None
