# Guía de instalación

Instala y levanta el sistema en una máquina sin nada previo. Todo corre **local**: ningún dato sale de la máquina y solo la interfaz queda abierta, en `127.0.0.1`. No hace falta Docker.

## 1. Requisitos

| Programa | Versión | Para qué |
|---|---|---|
| Python | 3.10 (el código no usa nada de 3.11 o superior) | API, interfaz, scripts |
| Git | cualquiera reciente | descargar el repositorio |
| Ollama | la actual de <https://ollama.com/download> | asistente (modelo de lenguaje local) |

Espacio en disco: unos 6 GB libres para los modelos de Ollama (`llama3.1:8b` pesa unos 4.9 GB y `nomic-embed-text` unos 0.3 GB).

## 2. Entorno de Python

macOS / Linux:

```bash
git clone <url-del-repo> && cd Banamex
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements/base.txt -r requirements/app.txt -r requirements/assistant.txt
```

Windows (PowerShell):

```powershell
git clone <url-del-repo>; cd Banamex
py -3.10 -m venv .venv
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned   # solo la primera vez
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements/base.txt -r requirements/app.txt -r requirements/assistant.txt
```

Para el **modo real** (y para correr las Fases 2 y 3) agrega `-r requirements/ml.txt` (XGBoost, SHAP, Optuna). En macOS, XGBoost necesita OpenMP: `brew install libomp`.

Comprueba la instalación:

```bash
python -m pytest -q
```

## 3. Ollama (asistente)

```bash
ollama pull llama3.1:8b
ollama pull nomic-embed-text
python scripts/05b_asistente/01_verificar_ollama.py
```

Si el script dice que el servidor no responde, abre la aplicación de Ollama o corre `ollama serve` en otra terminal. Sin Ollama, el sistema funciona igual, pero el asistente responde con plantillas (sin redacción libre) y la búsqueda de definiciones (C7) no está disponible.

Para probar con otro modelo local ya descargado, sin cambiar la configuración: `OLLAMA_MODEL=<modelo> python ...` (en PowerShell: `$env:OLLAMA_MODEL="<modelo>"`).

## 4. Base documental del asistente

```bash
python scripts/run_fase.py 5a      # valida los documentos, indexa Chroma y prueba la recuperación
```

Los scripts 04–07 de la 5A necesitan los datos y modelos de las Fases 1–3; mientras no existan, avisan qué falta y terminan con error.

## 5. Levantar la API y la interfaz

En dos terminales, con el entorno activado y desde la raíz del repo:

```bash
python scripts/04_app_api/run_api.py     # API en http://127.0.0.1:8000 (documentación en /docs)
python scripts/04_app_api/run_app.py     # interfaz en http://127.0.0.1:8501
```

Abre <http://127.0.0.1:8501> en el navegador. Los lanzadores **rechazan** cualquier host que no sea de loopback (`127.0.0.1`, `::1` o `localhost`).

## 6. Modos simulado y real

En `configs/config.json`:

- `prediction_mode`: `"mock"` usa resultados de ejemplo (la interfaz lo avisa en un recuadro amarillo); `"real"` usa los modelos publicados en `models/` y las salidas de las Fases 2 y 3 (`src/serving/engine.py`).
- `evidence_mode`: `"mock"` usa los paquetes de `data/mock/`; `"real"` usa las funciones de evidencia de `src/evidence/` (Fase 5A).

**Antes de pasar a `"real"`:** los binarios de los modelos (`models/**/modelo.json`), `data/processed/` y `reports/` no van a git. **No vuelvas a entrenar** (`run_fase.py 2`): Optuna no da los mismos hiperparámetros en otra máquina y se publicaría otro modelo distinto del que aprobó Luis. Copia de la máquina de Luis los `modelo.json` de las versiones publicadas (`models/s1/actual.json` y `models/s3/actual.json`) y las salidas de las Fases 2 y 3 (`data/processed/` y `reports/03_estrategia_y_explicabilidad/`). La Fase 1 (limpieza, determinista) sí se puede correr con el CSV en `data/raw/`. Si falta algo, la API responde 503 con la lista exacta de archivos.

## 7. Comprobación final

```bash
python scripts/06_cierre/01_pruebas_extremo_a_extremo.py                        # sin servidores
python scripts/06_cierre/01_pruebas_extremo_a_extremo.py --url http://127.0.0.1:8000   # con la API levantada
python scripts/06_cierre/02_verificar_criterios.py
```
