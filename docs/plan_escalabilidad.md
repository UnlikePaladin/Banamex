# Plan de escalabilidad

> **Estado:** plan; solo la fase E1 (historial local) está implementada. Describe cómo pasar de la instalación local actual (un proceso de API, uno de interfaz y Ollama en la misma computadora) a contenedores que se puedan replicar, cómo agregar el historial de conversaciones y cómo cambiar el modelo de lenguaje por un servicio administrado (por ejemplo Amazon Bedrock).
> **Responsable:** Ernesto (frente de la API, la app y el asistente), con lo que toque los artefactos de Luis acordado con él.
> **Regla que se mantiene:** nada puede depender de Docker (CLAUDE.md §4.4). Todo lo de este plan debe seguir corriendo con `python -m venv` + `pip install`, y Docker es una forma más de levantarlo.

---

## 1. Punto de partida

| Pieza | Hoy | Qué la limita para escalar |
|---|---|---|
| Interfaz | Streamlit en `127.0.0.1:8501` (`app/`) | Las sesiones viven en el proceso: con varias copias, cada usuario debe quedarse en la misma |
| API | FastAPI + uvicorn en `127.0.0.1:8000` (`api/`) | Los lotes cargados viven en memoria (`src/evidence/batches.py` y `ruled_by_batch` en `api/main.py`): solo los ve la copia que los recibió |
| Modelos y reportes | Archivos de Luis en `models/`, `data/processed/`, `reports/` | Solo lectura; no limitan, pero hay que llevarlos a cada copia |
| Modelo de lenguaje | Ollama local (`llama3.1:8b`), unos 4 s por respuesta | Es el cuello de botella: una sola instancia y sin GPU |
| Base documental | Chroma persistente en `data/chroma/` | Un archivo local: varias copias no deben escribirlo a la vez |
| Historial de chat | SQLite local en `data/historial/` (`src/history/store.py`, fase E1) | Un archivo local: varias copias de la API no deben escribirlo a la vez |

## 2. Lo que ya está abstraído

El código ya separa las piezas que habría que cambiar, así que escalar no exige reescribir el asistente ni usar un orquestador (LangChain, LangGraph):

- **Modelo de lenguaje.** Todo el asistente habla con el modelo por un solo tipo, `LLM` en `src/assistant/llm.py`: una función que recibe los mensajes (y, si aplica, un esquema JSON) y devuelve texto. El clasificador (`intent.py`) y el redactor (`writer.py`) no saben qué hay detrás; las pruebas ya lo sustituyen por un modelo falso.
- **Embeddings del RAG.** Una sola clase, `OllamaPrefixedEmbedding` en `src/rag/index.py`, con la interfaz `EmbeddingFunction` de Chroma.
- **Evidencia.** `src.evidence.get_evidence` elige entre ejemplos simulados y evidencia real con `evidence_mode`; la inferencia real está en `src/serving/engine.py`.
- **Predicción.** `api/backend.py` elige entre `MockPredictor` y `RealPredictor` con `prediction_mode`.
- **Configuración.** Hosts, puertos y modelos salen de `configs/config.json`, con sobrescritura por variables de entorno (`OLLAMA_HOST`, `OLLAMA_MODEL`, `BANAMEX_*_MODE`).

El flujo del asistente es una cadena fija (filtro de inyección → clasificador → evidencia → redactor → barrera numérica → gráfica), sin ciclos ni decisiones encadenadas. Un orquestador de grafos solo tendría sentido si en la Fase 5B se decide dividir el asistente en varios agentes o dejarlo encadenar herramientas; esa decisión sigue pendiente (PLAN.md, Fase 5B).

## 3. Historial de conversaciones

**Objetivo:** guardar las conversaciones del asistente y mostrarlas en una columna con desplazamiento dentro de la página del asistente, para retomarlas o borrarlas.

**Dónde vive:** en la API. La app solo la consulta por HTTP, igual que todo lo demás.

**Motor:** SQLAlchemy con la dirección de la base en `DATABASE_URL`.
- Sin Docker (desarrollo y demo): `sqlite:///data/historial/conversaciones.db`. `sqlite3` viene con Python; SQLAlchemy ya está en `requirements/lock.txt`.
- Con contenedores: PostgreSQL (`postgresql+psycopg://…`). Varias copias de la API pueden escribir a la vez; SQLite no.
- Migraciones con Alembic (también en `lock.txt`), para que el esquema sea el mismo en los dos motores.

**Esquema:**

| Tabla | Columnas |
|---|---|
| `conversaciones` | `id` (UUID), `titulo` (primera pregunta, recortada), `creada`, `actualizada` |
| `mensajes` | `id`, `conversacion_id`, `orden`, `pregunta`, `respuesta`, `estado`, `consulta_id`, `funcion`, `parametros` (JSON), `versiones` (JSON), `grafica` (JSON, opcional), `lote_id`, `creado` |

**Servicios de la API:**
- `POST /conversaciones` crea una; `GET /conversaciones` lista (más recientes primero, paginado); `GET /conversaciones/{id}` trae sus mensajes; `DELETE /conversaciones/{id}` la borra.
- `POST /chat` recibe además `conversacion_id` (opcional; sin él, crea una) y guarda el turno.

**Interfaz:** en la página del asistente, la barra lateral (libre desde que la navegación está arriba) muestra «Nueva conversación» y la lista con título y fecha, dentro de un contenedor con altura fija y desplazamiento; cada conversación se abre con un clic y se borra con su botón.

**Privacidad (PLAN.md 4.6):** se guarda el `lote_id`, nunca las filas del lote. Preguntas, respuestas y perfil en uso sí se guardan: son el historial. Hay que actualizar `docs/contratos/chat.md`, que dejó pendiente esta decisión.

**Dependencias:** solo `psycopg` para PostgreSQL, y solo en la fase de contenedores (aprobada por Ernesto).

## 4. Contenedores (Docker Compose)

| Servicio | Qué corre | Copias | Publicado |
|---|---|---|---|
| `app` | Streamlit | Varias, con sesión fija por usuario en el balanceador | **Solo `127.0.0.1:8501`** |
| `api` | FastAPI + modelos en solo lectura | Varias, detrás de un balanceador interno | No (red interna) |
| `db` | PostgreSQL con volumen persistente | Una | No |
| `ollama` | `llama3.1:8b` y `nomic-embed-text` | Una o más; idealmente con GPU | No |
| `chroma` | Chroma en modo servidor (si hay varias copias de `api`) | Una | No |

**Reglas de seguridad** (las de CLAUDE.md y la revisión de seguridad):
- Solo la interfaz se publica, y solo en `127.0.0.1` (`ports: ["127.0.0.1:8501:8501"]`). Base de datos, API, Ollama y Chroma usan la red interna del Compose y no publican puertos.
- Contraseñas en un `.env` fuera de git, referenciadas como `${POSTGRES_PASSWORD:?define POSTGRES_PASSWORD en .env}`; ningún archivo versionado lleva credenciales.
- Los modelos, `data/processed/` y `reports/` de Luis se montan como volúmenes de **solo lectura** en `api`, no se copian a la imagen: se cambian sin reconstruirla y nadie puede sobrescribirlos desde el contenedor.
- Las imágenes parten de `python:3.10-slim` e instalan `requirements/lock.txt`; XGBoost necesita `libgomp1` en Linux.

**Lo que hay que cambiar en el código para tener varias copias de `api`:**
1. Lotes cargados: de memoria a la base de datos (tabla `lotes` con el resultado de cada perfil y su fecha), con un tiempo de vida definido para no acumular datos.
2. Chroma: de archivo local a cliente HTTP del servicio `chroma` cuando `CHROMA_HOST` esté definido.
3. Estado del motor (`src/serving/engine.py`): ya es de solo lectura; cada copia carga los modelos una vez al arrancar.

## 5. Proveedor de modelo intercambiable (por ejemplo, Bedrock)

**Cambio en el código:**
- Agregar `make_bedrock_llm(config)` en `src/assistant/llm.py`, con la API *Converse* de `bedrock-runtime` (boto3). El clasificador pide la salida restringida con *tool use* (equivalente al `format` de Ollama); el redactor, texto normal. Errores y tiempo agotado se convierten en `LLMUnavailable`, así el chat sigue cayendo a reglas y plantillas como hoy.
- Un selector en la configuración: `"llm": {"proveedor": "ollama" | "bedrock", "modelo": …, "region": …}`; `make_llm(config)` devuelve el que corresponda.
- Embeddings: una clase de Bedrock (por ejemplo Titan Embeddings) junto a `OllamaPrefixedEmbedding`, elegida con la misma configuración. **Cambiar de modelo de embeddings obliga a reindexar** (`scripts/05b_asistente/09_indexar_chroma.py`).

**No cambian:** las siete herramientas de evidencia, la barrera numérica, la regla de certeza, la herramienta de gráficas, los contratos ni la interfaz.

**Antes de cambiar, hay que decidir:**
- **«Todo local» (CLAUDE.md §4.3).** Con un servicio administrado, preguntas y paquetes de evidencia salen de la máquina. Lo decide el equipo y, con datos reales, el banco: región, residencia de datos y si se usan datos sintéticos o reales.
- **Credenciales.** Rol de IAM (firma SigV4), nunca llaves en archivos ni variables versionadas. En contenedores, el rol de la tarea o del nodo.
- **Dependencia nueva:** `boto3` (pide visto bueno, CLAUDE.md §4.2).
- **Costo y latencia** por llamada, comparados con Ollama.
- **Volver a medir** el asistente con `scripts/05b_asistente/07_evaluar_asistente.py`: los criterios del plan se cumplen por modelo.

## 6. Fases

Cada fase deja el sistema funcionando y se puede detener ahí.

| Fase | Qué se hace | Listo cuando |
|---|---|---|
| E1. Historial ✅ (local) | SQLAlchemy con SQLite (`src/history/store.py`, tablas creadas al iniciar; Alembic queda para la E3); servicios de conversaciones en la API; columna de conversaciones en el asistente; contrato de chat actualizado | Una conversación se guarda, se lista en la columna de conversaciones, se reabre con sus gráficas y se borra; pruebas de contrato de cada servicio |
| E2. Lotes persistentes | Lotes de memoria a la base, con tiempo de vida | Un lote subido se resume desde cualquier copia de la API; los registros siguen sin guardar filas |
| E3. Contenedores | Dockerfiles de `app` y `api`; Compose con `db`, `ollama` y, si hace falta, `chroma`; `.env.example` sin secretos | `docker compose up` levanta todo, solo `127.0.0.1:8501` responde desde fuera de la red del Compose, y la prueba de extremo a extremo pasa contra el `api` del contenedor |
| E4. Varias copias | Balanceador para `api`; sesión fija para `app`; Ollama con GPU o varias instancias | Con dos copias de `api`, la prueba de extremo a extremo y la evaluación del asistente siguen pasando |
| E5. Proveedor administrado (opcional) | `make_bedrock_llm`, embeddings de Bedrock, selector en la configuración | Con el proveedor nuevo, `07_evaluar_asistente.py` cumple los cinco criterios y la revisión de seguridad está actualizada |
