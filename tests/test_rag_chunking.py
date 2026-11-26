"""Pruebas de src/rag/chunking.py: fragmentos, validación, nombres de búsqueda y glosario.

No necesitan Ollama ni el índice de Chroma.
"""

from src.rag.chunking import (
    MAX_FRAGMENT_CHARS,
    find_causal_language,
    knowledge_hash,
    lexical_key,
    load_documents,
    load_fragments,
    normalize_text,
    parse_glossary_terms,
    split_fragments,
    term_aliases,
    validate_fragments,
)
from src.utils import PROJECT_ROOT, get_path, load_config

EJEMPLO = """# Pérdidas

## GCL (pérdida bruta)

GCL es la pérdida bruta.

Otros nombres: GCLAMTS; pérdida bruta de crédito.

## NCL (pérdida neta)

NCL es la pérdida neta:
NCL = GCL − recuperación.
"""


def _frag(titulo, texto, fid=None, fuente="data/knowledge/x.md"):
    return {"fuente": fuente, "titulo": titulo, "texto": texto, "id": fid or f"x#{titulo.lower()}"}


def test_split_fragments_una_seccion_por_fragmento():
    frags = split_fragments(EJEMPLO, "data/knowledge/perdidas.md")
    assert [f["titulo"] for f in frags] == ["GCL (pérdida bruta)", "NCL (pérdida neta)"]
    assert all(set(f) == {"fuente", "titulo", "texto", "id"} for f in frags)
    assert all(f["fuente"] == "data/knowledge/perdidas.md" for f in frags)
    assert frags[0]["texto"] == "GCL es la pérdida bruta.\n\nOtros nombres: GCLAMTS; pérdida bruta de crédito."
    # Las líneas de un mismo párrafo se unen con un espacio.
    assert frags[1]["texto"] == "NCL es la pérdida neta: NCL = GCL − recuperación."


def test_split_fragments_ids_estables_y_legibles():
    a = split_fragments(EJEMPLO, "data/knowledge/perdidas.md")
    b = split_fragments(EJEMPLO, "data/knowledge/perdidas.md")
    assert [f["id"] for f in a] == [f["id"] for f in b] == ["perdidas#gcl-perdida-bruta", "perdidas#ncl-perdida-neta"]


def test_split_fragments_texto_antes_de_la_primera_seccion_usa_el_titulo():
    frags = split_fragments("# Tema\n\nIntroducción breve.\n\n## Término\n\nDefinición.\n", "data/knowledge/t.md")
    assert [(f["titulo"], f["texto"]) for f in frags] == [("Tema", "Introducción breve."), ("Término", "Definición.")]


def test_term_aliases_titulo_parentesis_barra_y_otros_nombres():
    frags = split_fragments(EJEMPLO, "data/knowledge/perdidas.md")
    assert term_aliases(frags[0]) == ["gcl perdida bruta", "gcl", "perdida bruta", "gclamts", "perdida bruta de credito"]
    assert term_aliases(_frag("Cohorte / perfil", "Texto.")) == ["cohorte perfil", "cohorte", "perfil"]


def test_normalize_text_y_lexical_key():
    assert normalize_text("¿Qué es DARIA 2.0?") == "que es daria 2.0"
    assert normalize_text("r.Reca champ.") == "r.reca champ"
    assert lexical_key("Cuentas expuestas") == lexical_key("cuenta expuesta") == "cuenta expuesta"
    assert lexical_key("MES") == "mes"  # palabras de 3 letras no pierden la "s"


def test_validate_fragments_detecta_cada_error():
    frags = [
        _frag("Vacío", "   ", "x#a"),
        _frag("Largo", "a" * (MAX_FRAGMENT_CHARS + 1), "x#b"),
        _frag("Causal", "El canal provoca más impago.", "x#c"),
        _frag("Repetido 1", "Texto uno.", "x#d"),
        _frag("Repetido 2", "Texto dos.", "x#d"),
        _frag("Alias", "Texto.\n\nOtros nombres: largo.", "x#e"),
    ]
    errors = validate_fragments(frags)
    joined = "\n".join(errors)
    assert "texto está vacío" in joined
    assert "caracteres" in joined
    assert "lenguaje causal" in joined and "provoca" in joined
    assert "id repetido 'x#d'" in joined
    assert "'largo' ya pertenece a 'x#b'" in joined


def test_validate_fragments_sin_errores_en_un_ejemplo_correcto():
    assert validate_fragments(split_fragments(EJEMPLO, "data/knowledge/perdidas.md")) == []


def test_find_causal_language_detecta_causas_pero_no_aclaraciones():
    for texto in ["El score causa la mora.", "Esto hace que suba.", "Sube debido a que cambió el canal.",
                  "La tasa se debe a la edad.", "Lo ocasionó el producto."]:
        assert find_causal_language(texto), texto
    for texto in ["SHAP no establece relaciones causales.", "No afirma causalidad.",
                  "Un nivel Crítico genera una alerta de revisión."]:
        assert find_causal_language(texto) == [], texto


def test_load_documents_fuente_relativa_al_repo():
    docs = load_documents(get_path(load_config(), "knowledge_dir"))
    assert docs, "data/knowledge/ no tiene documentos"
    assert all(d["fuente"].startswith("data/knowledge/") and d["fuente"].endswith(".md") for d in docs)
    assert [d["fuente"] for d in docs] == sorted(d["fuente"] for d in docs)


def test_base_documental_real_es_valida():
    frags = load_fragments(get_path(load_config(), "knowledge_dir"))
    assert validate_fragments(frags) == []
    # Un "# Título" por documento.
    for doc in load_documents(get_path(load_config(), "knowledge_dir")):
        titulos = [l for l in doc["markdown"].splitlines() if l.startswith("# ")]
        assert len(titulos) == 1, doc["fuente"]


def test_glosario_de_claude_md_cubierto_por_la_base_documental():
    terms = parse_glossary_terms((PROJECT_ROOT / "CLAUDE.md").read_text(encoding="utf-8"))
    assert {"Booking", "Vintage", "MOB", "Over30", "GCL", "NCL", "Cuentas expuestas", "DARIA"} <= set(terms)
    frags = load_fragments(get_path(load_config(), "knowledge_dir"))
    known = {lexical_key(a) for f in frags for a in term_aliases(f)}
    assert [t for t in terms if lexical_key(t) not in known] == []


def test_parse_glossary_terms_separa_barras_y_quita_parentesis():
    md = "## 12. Otra\n**No:** x\n\n## 13. Glosario\n\n- **GCL / NCL:** a\n- **Cuentas expuestas (`ENRACCTS`):** b\n"
    assert parse_glossary_terms(md) == ["GCL", "NCL", "Cuentas expuestas"]


def test_knowledge_hash_estable_y_sensible_al_contenido(tmp_path):
    (tmp_path / "a.md").write_text("# A\n\n## Uno\n\nTexto.\n", encoding="utf-8")
    h1, h2 = knowledge_hash(tmp_path), knowledge_hash(tmp_path)
    assert h1 == h2 and len(h1) == 12
    (tmp_path / "a.md").write_text("# A\n\n## Uno\n\nTexto distinto.\n", encoding="utf-8")
    assert knowledge_hash(tmp_path) != h1
