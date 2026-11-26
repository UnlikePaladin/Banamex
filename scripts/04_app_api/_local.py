"""Utilidades compartidas por los lanzadores de la Fase 4 (run_fase.py ignora este archivo)."""

import ipaddress
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def require_loopback(host: str) -> str:
    """Devuelve el host si es de loopback (127.0.0.0/8, ::1 o 'localhost'); si no, termina con error.

    Por qué: la regla del proyecto es que todo corre local y solo la interfaz queda expuesta en
    localhost (PLAN.md 4.6). Escuchar en 0.0.0.0 o en una IP de red haría la API alcanzable desde
    otras máquinas, y la API no tiene autenticación.
    """
    if host == "localhost":
        return host
    try:
        if ipaddress.ip_address(host).is_loopback:
            return host
    except ValueError:
        pass
    sys.exit(f"ERROR: host '{host}' no es de loopback. Usa 127.0.0.1 (configs/config.json); "
             "este sistema solo corre en la máquina local.")
