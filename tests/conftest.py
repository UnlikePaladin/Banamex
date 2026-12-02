"""Configuración común de pytest.

- Las pruebas corren en modo simulado salvo que armen su propia config: configs/config.json puede
  estar en modo "real" (con los artefactos de las Fases 1–3 en la máquina) y las pruebas no deben
  depender de eso ni de los datos locales.
- El historial de conversaciones va a una base SQLite temporal, nunca a data/historial/.
"""

import os
import tempfile

os.environ.setdefault("BANAMEX_EVIDENCE_MODE", "mock")
os.environ.setdefault("BANAMEX_PREDICTION_MODE", "mock")
os.environ.setdefault("DATABASE_URL", "sqlite:///" + os.path.join(tempfile.mkdtemp(prefix="banamex_hist_"), "pruebas.db"))
