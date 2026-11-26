"""Lectura, división en fragmentos y validación de la base documental (data/knowledge/*.md).

Formato que se espera de cada documento:
    - Una sola línea "# Título" con el tema del documento.
    - Secciones "## Término" cortas; cada sección es un fragmento.
    - Opcionalmente, al final de una sección, una línea "Otros nombres: a; b; c." con
      sinónimos que sirven para la búsqueda por título (ver term_aliases()).

Un fragmento es un diccionario con las claves:
    fuente  ruta relativa a la raíz del repo (por ejemplo "data/knowledge/gcl_ncl.md"),
    titulo  texto del encabezado "## ...",
    texto   contenido de la sección, sin el encabezado,
    id      identificador estable "<archivo sin .md>#<título en minúsculas sin acentos>".
"""

import hashlib
import re
import unicodedata
from pathlib import Path
from typing import Dict, List, Union

from src.utils import PROJECT_ROOT

# Largo máximo de un fragmento, en caracteres. Por qué: los fragmentos se muestran al
# asistente tal cual y se convierten en un solo vector; uno muy largo mezcla temas y
# diluye la búsqueda. 1,200 caracteres son unas 200 palabras.
MAX_FRAGMENT_CHARS = 1200

# Prefijo de la línea de sinónimos dentro de una sección.
ALIAS_PREFIX = "otros nombres:"

# Patrones de lenguaje causal (se buscan sobre el texto en minúsculas y sin acentos).
# Qué detectan: verbos y conectores que afirman que una cosa produce otra. No detectan
# "causal" ni "causalidad", que aparecen en las aclaraciones de que algo NO es causal.
CAUSAL_PATTERNS = [
    r"\bcaus(a|an|o|aron|ar|ara|aria|ado|ada|ados|adas|ando)\b",
    r"\ba causa de\b",
    r"\bprovoc\w*",
    r"\bocasion(a|an|o|aron|ar|ado|ada)\b",
    r"\bhace(n)? que\b",
    r"\bhizo que\b",
    r"\bgenera(n)? que\b",
    r"\bdebido a\b",
    r"\bse debe(n)? a\b",
    r"\bpor culpa de\b",
    r"\bes responsable de\b",
    r"\bproduce(n)? que\b",
    r"\bconduce(n)? a\b",
]


def normalize_text(text: str) -> str:
    """Pasa a minúsculas, quita acentos y deja solo letras, dígitos y puntos separados por un espacio.

    Ejemplo: "¿Qué es DARIA 2.0?" -> "que es daria 2.0". Se usa para comparar términos
    sin que importen mayúsculas, acentos ni signos de puntuación.
    """
    decomposed = unicodedata.normalize("NFKD", text.lower())
    no_accents = "".join(c for c in decomposed if not unicodedata.combining(c))
    cleaned = re.sub(r"[^a-z0-9.]+", " ", no_accents)
    # Un punto al final de una palabra es puntuación ("ncl." -> "ncl"); dentro de un nombre
    # se conserva ("daria 2.0", "r.reca").
    cleaned = re.sub(r"\.+(?=\s|$)", "", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def lexical_key(text: str) -> str:
    """Forma de comparación por nombre: normalize_text y sin la "s" final de palabras de más de 3 letras.

    Así "cuentas expuestas" y "cuenta expuesta", o "vintages" y "vintage", comparan igual.
    Es una regla simple y determinista, no un análisis gramatical.
    """
    words = normalize_text(text).split()
    return " ".join(w[:-1] if len(w) > 3 and w.endswith("s") else w for w in words)


def _slug(text: str) -> str:
    """Convierte un título en un identificador corto: minúsculas, sin acentos, con guiones."""
    return re.sub(r"[^a-z0-9]+", "-", normalize_text(text)).strip("-")


def relative_source(path: Path) -> str:
    """Ruta del archivo relativa a la raíz del repo, con "/" como separador.

    Si el archivo está fuera del repo (por ejemplo, en una carpeta temporal de pruebas),
    devuelve "<carpeta>/<archivo>".
    """
    path = Path(path).resolve()
    try:
        return path.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return f"{path.parent.name}/{path.name}"


def load_documents(knowledge_dir: Union[str, Path]) -> List[Dict[str, str]]:
    """Lee los documentos markdown de la base documental, en orden alfabético.

    Parámetros:
        knowledge_dir: carpeta con los archivos *.md (normalmente data/knowledge).

    Devuelve:
        Lista de diccionarios {"fuente": ruta relativa, "markdown": contenido en UTF-8}.
    """
    docs = []
    for path in sorted(Path(knowledge_dir).glob("*.md")):
        docs.append({"fuente": relative_source(path), "markdown": path.read_text(encoding="utf-8")})
    return docs


def split_fragments(markdown: str, fuente: str) -> List[Dict[str, str]]:
    """Divide un documento en fragmentos, uno por sección "## ...".

    El texto que esté entre el "# Título" y la primera sección (si hay) se vuelve un
    fragmento con el título del documento. Las líneas vacías de más se compactan.

    Parámetros:
        markdown: contenido del documento.
        fuente: ruta relativa del documento (se copia a cada fragmento).

    Devuelve:
        Lista de fragmentos {"fuente", "titulo", "texto", "id"} en el orden del documento.
    """
    stem = Path(fuente).stem
    doc_title = ""
    sections = []  # pares (titulo, lineas)
    current_title, current_lines = None, []

    for line in markdown.splitlines():
        if line.startswith("## "):
            if current_title is not None or any(l.strip() for l in current_lines):
                sections.append((current_title, current_lines))
            current_title, current_lines = line[3:].strip(), []
        elif line.startswith("# ") and not doc_title:
            doc_title = line[2:].strip()
        else:
            current_lines.append(line)
    if current_title is not None or any(l.strip() for l in current_lines):
        sections.append((current_title, current_lines))

    fragments = []
    for title, lines in sections:
        title = title if title is not None else doc_title
        # Qué hace: une los párrafos con una línea en blanco y quita espacios sobrantes.
        paragraphs = re.split(r"\n\s*\n", "\n".join(lines))
        text = "\n\n".join(" ".join(p.split()) for p in paragraphs if p.strip())
        fragments.append({
            "fuente": fuente,
            "titulo": title,
            "texto": text,
            "id": f"{stem}#{_slug(title)}",
        })
    return fragments


def load_fragments(knowledge_dir: Union[str, Path]) -> List[Dict[str, str]]:
    """Lee todos los documentos de la carpeta y devuelve sus fragmentos en orden."""
    fragments = []
    for doc in load_documents(knowledge_dir):
        fragments += split_fragments(doc["markdown"], doc["fuente"])
    return fragments


def term_aliases(fragment: Dict[str, str]) -> List[str]:
    """Nombres con los que se puede buscar un fragmento, ya normalizados (normalize_text).

    Se toman de:
        - el título completo ("GCL (pérdida bruta)");
        - las partes del título fuera y dentro del paréntesis ("GCL", "pérdida bruta");
        - las partes separadas por "/" ("Cohorte / perfil" -> "cohorte", "perfil");
        - la línea "Otros nombres: a; b; c." del texto (separador ";" o ",").

    Devuelve:
        Lista sin repetidos, en ese orden.
    """
    title = fragment["titulo"]
    raw = [title]
    match = re.match(r"^(.*?)\s*\((.*)\)\s*$", title)
    if match:
        raw += [match.group(1), match.group(2)]
    for part in list(raw):
        if "/" in part:
            raw += part.split("/")
    for line in fragment["texto"].splitlines():
        if line.strip().lower().startswith(ALIAS_PREFIX):
            names = line.strip()[len(ALIAS_PREFIX):]
            raw += re.split(r"[;,]", names)
    aliases = [normalize_text(a) for a in raw]
    return list(dict.fromkeys(a for a in aliases if a))


def find_causal_language(text: str) -> List[str]:
    """Devuelve las expresiones causales encontradas en el texto (lista vacía si no hay)."""
    norm = normalize_text(text.replace("-", " "))
    found = []
    for pattern in CAUSAL_PATTERNS:
        found += [m.group(0) for m in re.finditer(pattern, norm)]
    return found


def validate_fragments(frags: List[Dict[str, str]]) -> List[str]:
    """Revisa los fragmentos y devuelve la lista de errores en español (vacía si todo está bien).

    Errores que detecta:
        - texto o título vacío;
        - texto de más de MAX_FRAGMENT_CHARS caracteres;
        - lenguaje causal (CAUSAL_PATTERNS) en el título o el texto;
        - ids repetidos;
        - un mismo nombre de búsqueda (term_aliases, comparado con lexical_key) en dos fragmentos distintos, porque
          entonces la búsqueda por título no sabría cuál poner primero.
    """
    errors = []
    seen_ids: Dict[str, str] = {}
    alias_owner: Dict[str, str] = {}
    for frag in frags:
        where = f"{frag.get('fuente', '?')} › '{frag.get('titulo', '?')}'"
        if not frag.get("titulo", "").strip():
            errors.append(f"{where}: el fragmento no tiene título.")
        if not frag.get("texto", "").strip():
            errors.append(f"{where}: el texto está vacío.")
        if len(frag.get("texto", "")) > MAX_FRAGMENT_CHARS:
            errors.append(
                f"{where}: el texto tiene {len(frag['texto'])} caracteres (máximo {MAX_FRAGMENT_CHARS}); divídelo en secciones."
            )
        causal = find_causal_language(f"{frag.get('titulo', '')}\n{frag.get('texto', '')}")
        if causal:
            errors.append(f"{where}: lenguaje causal ({', '.join(sorted(set(causal)))}); reescríbelo de forma descriptiva.")
        frag_id = frag.get("id", "")
        if frag_id in seen_ids:
            errors.append(f"{where}: id repetido '{frag_id}' (también en {seen_ids[frag_id]}).")
        else:
            seen_ids[frag_id] = where
        if frag.get("titulo") and frag.get("texto") is not None:
            for alias in term_aliases(frag):
                owner = alias_owner.setdefault(lexical_key(alias), frag_id)
                if owner != frag_id:
                    errors.append(f"{where}: el nombre de búsqueda '{alias}' ya pertenece a '{owner}'.")
    return errors


def knowledge_hash(knowledge_dir: Union[str, Path], length: int = 12) -> str:
    """Hash corto SHA-256 del contenido de la base documental.

    Fórmula: SHA-256 de la concatenación, en orden alfabético, de "<nombre>\\0<bytes>\\0"
    de cada archivo *.md; se devuelven los primeros `length` caracteres hexadecimales.
    Cambia si cambia el contenido o el nombre de cualquier documento.
    """
    digest = hashlib.sha256()
    for path in sorted(Path(knowledge_dir).glob("*.md")):
        digest.update(path.name.encode("utf-8") + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()[:length]


def parse_glossary_terms(claude_md: str) -> List[str]:
    """Extrae los términos del glosario mínimo (sección "## 13.") de CLAUDE.md.

    Toma cada "**Término:**" de la sección, quita lo que va entre paréntesis y separa
    los términos compuestos con "/" ("GCL / NCL" -> "GCL", "NCL").

    Devuelve:
        Lista de términos sin repetir, en el orden del glosario.
    """
    match = re.search(r"^## 13\..*?$(.*?)(?=^## |\Z)", claude_md, flags=re.M | re.S)
    if not match:
        return []
    terms = []
    for bold in re.findall(r"\*\*(.+?):\*\*", match.group(1)):
        bold = re.sub(r"\(.*?\)", "", bold)
        terms += [t.strip() for t in bold.split("/") if t.strip()]
    return list(dict.fromkeys(terms))
