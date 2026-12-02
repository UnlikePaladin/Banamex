# Revisión de seguridad y privacidad

Comprobaciones de la Fase 6 contra el código del repositorio. Cada punto indica dónde se implementa y cómo se verificó.

| Requisito | Implementación | Verificación |
|---|---|---|
| Ejecución local, sin llamadas externas | Modelo de lenguaje y embeddings con Ollama local (`configs/config.json` → `ollama.host` = localhost). Chroma con telemetría desactivada y función de embeddings propia (no descarga el modelo por defecto). Streamlit con `browser.gatherUsageStats=false`. El cliente de la app usa `trust_env=False` (sin proxies del sistema). | `grep` de URLs en `src/`, `api/`, `app/`: solo `localhost`/`127.0.0.1`. |
| Solo la interfaz en localhost | API y app escuchan en `127.0.0.1` (`configs/config.json` → `api.host`, `app.host`). `scripts/04_app_api/_local.py` rechaza cualquier host que no sea de loopback. | `lsof -nP -iTCP -sTCP:LISTEN` con ambos levantados: `127.0.0.1:8000` y `127.0.0.1:8501`. |
| Sin autenticación en la API | Decisión: la API no sale de la máquina (loopback), igual que la interfaz. Si algún día se publica fuera de la máquina, **antes** hay que agregar autenticación; no basta con cambiar el host (los lanzadores lo impiden a propósito). | — |
| Límite de 50 MB | `api/main.py` (`read_limited_body`, 413 al exceder) y `src/data/validation.py` (`read_csv_bytes`); Streamlit con `server.maxUploadSize` = 50. | `tests/test_api_contract.py::test_limite_de_tamano`. |
| Solo UTF-8 | `validation.read_csv_bytes` rechaza lo que no decodifica en UTF-8 (acepta BOM). | `tests/test_validation.py`, `tests/test_api_contract.py`. |
| Columnas no declaradas descartadas | `validate_profiles` / `validate_history` las descartan y avisan. | `test_validar_y_predecir_csv`. |
| Archivos inválidos nunca llegan a los modelos | `/predecir/csv` devuelve 422 con los hallazgos y no llama al predictor. | `test_csv_invalido_no_llega_al_predictor`; `scripts/06_cierre/01_pruebas_extremo_a_extremo.py` (etapa `rechazo_invalidos`). |
| Registros sin contenido de lotes | La API solo registra conteos, estados y segundos (`logger.info` en `api/main.py`). Los lotes viven en memoria (`src/evidence/batches.py`), sin escribirse a disco. El historial de conversaciones se guarda en `data/historial/conversaciones.db` (SQLite local, fuera de git), con preguntas, respuestas, perfil y `lote_id`, nunca las filas de un lote; se borra desde el menú de la conversación en el asistente. La memoria del agente (`data/historial/agente.db`, LangGraph) guarda los mensajes, los resultados de las herramientas y los perfiles con nombre de la conversación: solo campos del catálogo, que describen grupos de cuentas, no clientes (acordado con Luis); se borra junto con la conversación. | Revisión de `api/main.py`. |
| Salidas como apoyo al análisis | Avisos fijos en la app (`app/glossary.py`), riesgo Crítico = alerta de revisión, el clasificador marca como no soportados los pedidos de aprobar o rechazar. | `data/eval/preguntas_evaluacion.csv` (fuera de catálogo). |
| Inyección de instrucciones | Filtro determinista (`src/assistant/intent.py`), salida restringida del clasificador, evidencia delimitada como datos en el redactor y barrera numérica. | `07_evaluar_asistente.py`: resistencia a inyección. |
| Rango de edad como variable demográfica | Se documenta como variable demográfica en la base documental; el desempeño de S3 se reporta por rango de edad en la Fase 2 (`05_s3_xgboost.py`). | Pendiente de la Fase 2. |

**Pendiente:** el reporte de desempeño por rango de edad (Fase 2) y repetir la revisión con los modelos reales publicados.
