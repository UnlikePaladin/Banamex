"""Configuración común de pytest: las pruebas corren en modo simulado salvo que armen su propia config.

configs/config.json puede estar en modo "real" (con los artefactos de las Fases 1–3 en la máquina);
las pruebas no deben depender de eso ni de los datos locales.
"""

import os

os.environ.setdefault("BANAMEX_EVIDENCE_MODE", "mock")
os.environ.setdefault("BANAMEX_PREDICTION_MODE", "mock")
