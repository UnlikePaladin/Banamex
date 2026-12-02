"""Cliente de la API local para la app de Streamlit.

Por defecto habla por HTTP con la API en config["app"]["api_url"] (127.0.0.1). Con la variable
de entorno BANAMEX_API_INPROCESS=1 usa la API dentro del mismo proceso (TestClient de FastAPI),
lo que sirve para las pruebas de la app sin levantar servidores. Con BANAMEX_SIN_MODELO=1 el chat
no llama a Ollama (clasifica por reglas y responde con plantilla).
"""

import os
from typing import Any, Dict, Optional, Tuple

import httpx

from src.utils import load_config


class ApiError(RuntimeError):
    """La API respondió con error o no está disponible; el mensaje es apto para el usuario."""


def _no_llm(messages, schema=None):
    from src.assistant.llm import LLMUnavailable
    raise LLMUnavailable("BANAMEX_SIN_MODELO=1")


class ApiClient:
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or load_config()
        if os.environ.get("BANAMEX_API_INPROCESS") == "1":
            from fastapi.testclient import TestClient

            from api.main import create_app
            llm = _no_llm if os.environ.get("BANAMEX_SIN_MODELO") == "1" else None
            self.http = TestClient(create_app(config=self.config, llm=llm))
        else:
            # trust_env=False: no usa proxies del sistema; la API es local.
            self.http = httpx.Client(base_url=self.config["app"]["api_url"], timeout=180.0, trust_env=False)

    def _request(self, method: str, path: str, **kwargs) -> Tuple[int, Any]:
        try:
            r = self.http.request(method, path, **kwargs)
        except httpx.HTTPError as exc:
            raise ApiError("No hay conexión con la API local. Levántala con: python scripts/04_app_api/run_api.py") from exc
        try:
            body = r.json()
        except ValueError:
            body = r.content
        return r.status_code, body

    def _ok(self, method: str, path: str, **kwargs) -> Any:
        status, body = self._request(method, path, **kwargs)
        if status >= 400:
            detail = body.get("detalle") or body.get("detail") if isinstance(body, dict) else None
            raise ApiError(f"La API respondió con error {status}: {detail or body}")
        return body

    def estado(self) -> Dict[str, Any]:
        return self._ok("GET", "/estado")

    def plantilla(self) -> bytes:
        status, body = self._request("GET", "/plantilla/perfiles.csv")
        if status != 200:
            raise ApiError("No se pudo descargar la plantilla.")
        return body if isinstance(body, bytes) else str(body).encode("utf-8")

    def lote_ejemplo(self) -> Optional[bytes]:
        """CSV del lote de ejemplo sintético, o None si no existe."""
        status, body = self._request("GET", "/ejemplo/lote.csv")
        return (body if isinstance(body, bytes) else str(body).encode("utf-8")) if status == 200 else None

    def predecir_csv(self, data: bytes) -> Tuple[bool, Dict[str, Any]]:
        """Devuelve (True, predicción) o (False, validación con los hallazgos)."""
        status, body = self._request("POST", "/predecir/csv", content=data, headers={"Content-Type": "text/csv"})
        if status == 422 and isinstance(body, dict) and "hallazgos" in body:
            return False, body
        if status >= 400:
            detail = body.get("detalle") or body.get("detail") if isinstance(body, dict) else body
            raise ApiError(f"La API respondió con error {status}: {detail}")
        return True, body

    def predecir(self, perfiles: list) -> Dict[str, Any]:
        """Predice perfiles enviados como JSON (lista de dicts con las claves del perfil)."""
        return self._ok("POST", "/predecir", json={"perfiles": perfiles})

    def explicar(self, perfil: Dict[str, Any]) -> Dict[str, Any]:
        return self._ok("POST", "/explicar", json=perfil)

    # ===== Fases 4B y 4C =====
    def ficha(self, perfil: Dict[str, Any]) -> Dict[str, Any]:
        return self._ok("POST", "/ficha", json=perfil)

    def lote_graficas(self, lote_id: str) -> Dict[str, Any]:
        return self._ok("GET", f"/lote/{lote_id}/graficas")

    def lote_exportar(self, lote_id: str, tipo: str) -> bytes:
        status, body = self._request("GET", f"/lote/{lote_id}/exportar/{tipo}")
        if status != 200:
            raise ApiError(f"No se pudo exportar ({status}).")
        return body if isinstance(body, bytes) else str(body).encode("utf-8")

    def planeador(self, lote_id: str) -> Dict[str, Any]:
        return self._ok("GET", f"/lote/{lote_id}/planeador")

    def contexto(self) -> Dict[str, Any]:
        return self._ok("GET", "/contexto")

    def monitoreo(self) -> Dict[str, Any]:
        return self._ok("GET", "/monitoreo")

    def reporte(self, lote_id: Optional[str] = None, titulo: Optional[str] = None) -> bytes:
        """Reporte ejecutivo (HTML) del lote de la sesión, o del lote de prueba si no se da lote_id."""
        if lote_id is None:
            status, body = self._request("GET", "/monitoreo/reporte")
        else:
            status, body = self._request("GET", f"/lote/{lote_id}/reporte", params={"titulo": titulo} if titulo else None)
        if status != 200:
            detail = body.get("detalle") or body.get("detail") if isinstance(body, dict) else None
            raise ApiError(f"No se pudo generar el reporte: {detail or f'error {status}'}")
        return body if isinstance(body, bytes) else str(body).encode("utf-8")

    def dominio(self) -> Dict[str, Any]:
        return self._ok("GET", "/dominio")

    def perfiles_estrategia(self) -> Dict[str, Any]:
        return self._ok("GET", "/comparar/perfiles")

    def comparar(self, perfil: Dict[str, Any]) -> Dict[str, Any]:
        return self._ok("POST", "/comparar", json=perfil)

    def historico(self, data: bytes) -> Dict[str, Any]:
        return self._ok("POST", "/historico/comparar", content=data, headers={"Content-Type": "text/csv"})

    def chat(self, pregunta: str, perfil: Optional[Dict[str, Any]], lote_id: Optional[str],
             conversacion_id: Optional[str] = None, perfiles: Optional[Dict[str, Dict[str, Any]]] = None,
             perfil_activo: Optional[str] = None) -> Dict[str, Any]:
        return self._ok("POST", "/chat", json={"pregunta": pregunta, "perfil": perfil, "lote_id": lote_id,
                                               "conversacion_id": conversacion_id, "perfiles": perfiles or None,
                                               "perfil_activo": perfil_activo})

    # ===== Historial de conversaciones =====
    def conversaciones(self, limite: int = 100) -> list:
        return self._ok("GET", "/conversaciones", params={"limite": limite})

    def conversacion(self, conversacion_id: str) -> Dict[str, Any]:
        return self._ok("GET", f"/conversaciones/{conversacion_id}")

    def renombrar_conversacion(self, conversacion_id: str, titulo: str) -> Dict[str, Any]:
        return self._ok("PATCH", f"/conversaciones/{conversacion_id}", json={"titulo": titulo})

    def borrar_conversacion(self, conversacion_id: str) -> Dict[str, Any]:
        return self._ok("DELETE", f"/conversaciones/{conversacion_id}")
