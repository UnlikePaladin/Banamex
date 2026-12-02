"""Perfiles de una conversación: varios perfiles con nombre para que el agente los use y los compare.

Qué guarda (en el estado del agente, por conversación; lo persiste el checkpointer de LangGraph):
    perfiles = {nombre: {estrategia, segmento_estrategia, producto, canal, rango_edad, rango_score}}
    perfil_activo = nombre del perfil que usan las herramientas cuando no se indica otro.
    Solo campos del catálogo: describen un grupo de cuentas, no a un cliente. Nunca resultados (se
    recalculan con la evidencia en cada pregunta, porque los modelos tienen versión) ni filas de lotes.

Qué hace este módulo:
    - Buscar un perfil por nombre (sin distinguir mayúsculas ni acentos) o por id_perfil del lote en uso.
    - Armar un perfil nuevo (o uno «igual que A pero …») validado contra el catálogo.
    - Comparar varios perfiles: pide la evidencia C1 de cada uno y calcula aquí las diferencias, para
      que el modelo de lenguaje no haga cuentas (CLAUDE.md §4.13).
"""

import difflib
import re
from typing import Any, Callable, Dict, List, Optional, Tuple

from src.assistant.intent import resolve_parameters
from src.assistant.text import normalize_text
from src.data import profiles
from src.evidence import validate_evidence
from src.evidence.batches import get_batch

MAX_PERFILES = 8        # perfiles por conversación
MAX_COMPARAR = 5        # perfiles por comparación (la gráfica y el texto siguen legibles)
CIFRAS_C1 = ["tasa_s3", "nivel_riesgo", "confianza", "linea_promedio_s1"]


def merge_profiles(old: Optional[Dict[str, Any]], new: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Reductor del estado: agrega o reemplaza perfiles por nombre; un valor None borra ese perfil."""
    out = dict(old or {})
    for name, perfil in (new or {}).items():
        if perfil is None:
            out.pop(name, None)
        else:
            out[name] = perfil
    return out


def _key(name: Any) -> str:
    """Nombre comparable: sin mayúsculas, acentos, comillas ni la palabra «perfil» al inicio.

    Así «C», «perfil C» y «Perfil C» son el mismo perfil (la interfaz y el usuario los nombran distinto).
    """
    text = normalize_text(str(name or "")).strip(" \"'«»")
    return re.sub(r"^(el |la )?perfil(es)? ", "", text).strip()


def find(name: Any, perfiles: Dict[str, Dict[str, Any]], lote_id: Optional[str] = None
         ) -> Tuple[Optional[str], Optional[Dict[str, Any]]]:
    """(nombre exacto, perfil) de un perfil de la conversación o del lote en uso; (None, None) si no existe.

    Coincide sin distinguir mayúsculas, acentos ni el prefijo «perfil»; si no, acepta un error de dedo
    solo cuando hay un único nombre muy parecido (no adivina entre varios).
    """
    wanted = _key(name)
    if not wanted:
        return None, None
    for key, perfil in perfiles.items():
        if _key(key) == wanted:
            return key, perfil
    close = difflib.get_close_matches(wanted, [_key(k) for k in perfiles], n=2, cutoff=0.85)
    if len(close) == 1 and len(wanted) > 2:
        key = next(k for k in perfiles if _key(k) == close[0])
        return key, perfiles[key]
    if lote_id:
        batch = get_batch(lote_id)
        if batch is not None:
            rows = batch[batch["id_perfil"].astype(str).map(normalize_text) == wanted]
            if len(rows):
                row = rows.iloc[0]
                return str(row["id_perfil"]), {k: row[k] for k in profiles.PERFIL_CLAVES}
    return None, None


def domain_errors(perfil: Dict[str, Any], domain: Optional[List[Dict[str, Any]]]) -> List[str]:
    """Problemas del perfil frente al dominio de los modelos (las combinaciones que vieron al entrenar).

    Es la misma regla que usa la página «Evaluar un perfil»: familia, segmento, producto y canal deben
    aparecer en el entrenamiento de S1 (línea) y, salvo las estrategias sin riesgo evaluable (DARIA 2.0),
    también en el de S3 (riesgo). Sin dominio (None), no se revisa.
    """
    if domain is None:
        return []
    key = (profiles.family_of(perfil["estrategia"]), perfil["segmento_estrategia"], perfil["producto"], perfil["canal"])
    match = next((c for c in domain if (c["familia"], c["segmento_estrategia"], c["producto"], c["canal"]) == key), None)
    solo_linea = perfil["estrategia"] in profiles.ESTRATEGIAS_NO_EVALUABLES_RIESGO
    if match is None or not match["linea"] or (not solo_linea and not match["riesgo"]):
        return [f"La combinación {perfil['segmento_estrategia']} / {perfil['producto']} / {perfil['canal']} no tiene "
                "historia suficiente para los modelos (fuera de dominio). Prueba con otro producto o canal."]
    return []


def build(name: str, fields: Dict[str, Any], perfiles: Dict[str, Dict[str, Any]],
          base_name: Optional[str] = None, lote_id: Optional[str] = None,
          domain: Optional[List[Dict[str, Any]]] = None) -> Tuple[Optional[Dict[str, Any]], List[str]]:
    """Perfil validado a partir de un perfil base (o del mismo nombre si ya existe) y los campos nuevos.

    Devuelve (perfil, errores). Los valores escritos a mano («aeropuerto», «mayores de 30») se llevan al
    catálogo con el mismo emparejador del clasificador; después se revisa el dominio de los modelos.
    """
    errors: List[str] = []
    base: Dict[str, Any] = {}
    if base_name:
        _, found = find(base_name, perfiles, lote_id)
        if found is None:
            return None, [f"No hay un perfil llamado «{base_name}» en esta conversación. Si el usuario lo describió en "
                          f"la misma pregunta, créalo primero con fijar_perfil(nombre=\"{base_name}\", …) y luego "
                          f"vuelve a crear este. {available(perfiles)}"]
        base = found
    else:
        _, found = find(name, perfiles, lote_id)
        base = found or {}
    if len(perfiles) >= MAX_PERFILES and find(name, perfiles)[0] is None:
        return None, [f"La conversación ya tiene {MAX_PERFILES} perfiles; borra o reemplaza alguno."]
    hint = {"consulta_id": "C1", **{k: v for k, v in fields.items() if k in profiles.PERFIL_CLAVES and v}}
    params, errors = resolve_parameters("C1", "", hint, base or None, None)
    perfil = params.get("perfil") or {}
    if not errors:
        errors = profiles.validate_profile(perfil) or domain_errors(perfil, domain)
    return (None, errors) if errors else (perfil, [])


def next_name(perfiles: Dict[str, Dict[str, Any]]) -> str:
    """Primera letra libre (A, B, C…) para un perfil nuevo; «Perfil N» si ya se usaron todas."""
    used = {_key(k) for k in perfiles}
    return next((chr(c) for c in range(65, 91) if chr(c).lower() not in used), f"Perfil {len(perfiles) + 1}")


def same_as(perfil: Dict[str, Any], perfiles: Dict[str, Dict[str, Any]]) -> Optional[str]:
    """Nombre de un perfil de la conversación con los mismos campos, o None."""
    keys = profiles.PERFIL_CLAVES
    return next((k for k, p in perfiles.items() if all(p.get(c) == perfil.get(c) for c in keys)), None)


def available(perfiles: Dict[str, Dict[str, Any]]) -> str:
    """Frase con los nombres que sí existen, para que el modelo corrija la llamada."""
    return ("Perfiles disponibles: " + ", ".join(f"«{k}»" for k in perfiles) + ".") if perfiles else \
        "La conversación todavía no tiene perfiles."


def describe(perfiles: Dict[str, Dict[str, Any]], activo: Optional[str]) -> str:
    """Texto corto de los perfiles de la conversación, para el mensaje de sistema (sin cifras)."""
    if not perfiles:
        return ""
    lines = [f"- {name}{' (activo)' if name == activo else ''}: " +
             ", ".join(f"{k} = {v}" for k, v in perfil.items() if v not in (None, ""))
             for name, perfil in perfiles.items()]
    return "Perfiles de esta conversación:\n" + "\n".join(lines)


def compare(names: List[str], perfiles: Dict[str, Dict[str, Any]], lote_id: Optional[str],
            evidence_fn: Callable[..., Dict[str, Any]]) -> Tuple[Optional[Dict[str, Any]], List[str]]:
    """Paquete con la comparación de varios perfiles (una fila por perfil, con su evidencia C1).

    Cifras (todas calculadas aquí o en la evidencia, nunca por el modelo):
        <nombre>_tasa_s3, _nivel_riesgo, _confianza, _linea_promedio_s1 de cada perfil evaluable;
        diferencia_tasa_<nombre> y diferencia_linea_<nombre>: contra el primer perfil evaluable.
    Tablas: «perfiles» (campos y resultados) y «diferencias_campos» (qué campos cambian entre ellos).
    Si un perfil no se puede evaluar, su fila trae el estado y el motivo, sin cifras.
    """
    unique = list(dict.fromkeys(n for n in names if str(n).strip()))
    if len(unique) < 2:
        return None, ["Para comparar necesito al menos dos perfiles."]
    if len(unique) > MAX_COMPARAR:
        return None, [f"Puedo comparar hasta {MAX_COMPARAR} perfiles a la vez."]
    found, errors = [], []
    for name in unique:
        key, perfil = find(name, perfiles, lote_id)
        if perfil is None:
            errors.append(f"No hay un perfil llamado «{name}» en esta conversación ni en el lote. {available(perfiles)}")
        else:
            found.append((key, perfil))
    if errors:
        return None, errors
    found = list({key: (key, perfil) for key, perfil in found}.values())  # «C» y «perfil c» son el mismo
    if len(found) < 2:
        return None, [f"«{found[0][0]}» es un solo perfil; para comparar necesito al menos dos distintos. "
                      f"{available(perfiles)}"]

    rows, cifras, versiones, simulado, frases = [], {}, {}, False, []
    for key, perfil in found:
        paquete = evidence_fn("C1", perfil=perfil)
        bad = validate_evidence(paquete)
        estado = "error" if bad else paquete["estado"]
        row = {"nombre": key, **{k: perfil.get(k) for k in profiles.PERFIL_CLAVES}, "estado": estado,
               "motivo": " ".join(bad) if bad else paquete.get("motivo")}
        if estado == "ok":
            for c in CIFRAS_C1:
                row[c] = paquete["cifras"].get(c)
                if row[c] is not None:
                    cifras[f"{key}_{c}"] = row[c]
            versiones = versiones or paquete.get("versiones", {})
            cifras.setdefault("horizonte_meses", paquete["cifras"].get("horizonte_meses", 6))
            simulado = simulado or bool(paquete.get("simulado"))
        rows.append(row)

    ok = [r for r in rows if r["estado"] == "ok"]
    if not ok:
        motivo = " ".join(f"{r['nombre']}: {r['motivo']}" for r in rows)
        return _package(found, rows, {}, [], versiones, simulado, "no_evaluable", motivo), []
    ref = ok[0]
    for r in ok[1:]:
        if r.get("tasa_s3") is not None and ref.get("tasa_s3") is not None:
            cifras[f"diferencia_tasa_{r['nombre']}"] = round(r["tasa_s3"] - ref["tasa_s3"], 6)
        if r.get("linea_promedio_s1") is not None and ref.get("linea_promedio_s1") is not None:
            cifras[f"diferencia_linea_{r['nombre']}"] = round(r["linea_promedio_s1"] - ref["linea_promedio_s1"], 2)
    for r in rows:
        if r["estado"] != "ok":
            frases.append(f"El perfil {r['nombre']} no se puede evaluar: {r['motivo']}")
            continue
        frase = f"{r['nombre']}: tasa de impago estimada a 6 meses de {_pct(r['tasa_s3'])}, riesgo {r['nivel_riesgo']}"
        frase += f", confianza {r['confianza']}" if r.get("confianza") else ""
        frase += f", línea promedio de ${r['linea_promedio_s1']:,.0f}" if r.get("linea_promedio_s1") is not None else ""
        frases.append(frase + ".")
    for r in ok[1:]:
        d = cifras.get(f"diferencia_tasa_{r['nombre']}")
        if d is not None:
            frases.append(f"{r['nombre']} tiene {abs(d) * 100:.1f} puntos porcentuales {'más' if d > 0 else 'menos'} "
                          f"de tasa estimada que {ref['nombre']}." if round(d * 100, 1) else
                          f"{r['nombre']} y {ref['nombre']} tienen la misma tasa estimada con un decimal.")
    return _package(found, rows, cifras, frases, versiones, simulado, "ok", None), []


def _pct(rate: float) -> str:
    return f"{rate * 100:.1f}%"


def _package(found, rows, cifras, frases, versiones, simulado, estado, motivo) -> Dict[str, Any]:
    differing = [k for k in profiles.PERFIL_CLAVES if len({str(p.get(k)) for _, p in found}) > 1]
    columns = ["nombre"] + profiles.PERFIL_CLAVES + ["estado"] + CIFRAS_C1
    return {
        "consulta_id": "C1", "estado": estado, "funcion": "assistant.compare_profiles",
        "parametros": {"perfiles": {k: p for k, p in found}},
        "cifras": cifras if estado == "ok" else {},
        "tablas": [{"nombre": "perfiles", "columnas": columns, "filas": [[r.get(c) for c in columns] for r in rows]},
                   {"nombre": "diferencias_campos", "columnas": ["campo"], "filas": [[k] for k in differing]}]
        if estado == "ok" else [],
        "frases_base": frases, "fragmentos": [], "versiones": versiones, "motivo": motivo, "simulado": simulado,
        "comparacion": [{"nombre": r["nombre"], "tasa": r.get("tasa_s3"), "nivel": r.get("nivel_riesgo"),
                         "estado": r["estado"]} for r in rows],
    }
