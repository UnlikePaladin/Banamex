"""Pruebas del índice (src/rag/index.py), la búsqueda (src/rag/retrieve.py) y C7 (src/evidence/terms.py).

Las que no necesitan Ollama corren siempre. Las que sí (crear el índice y buscar) se
saltan si el servidor de Ollama no responde o no tiene el modelo de embeddings; usan un
índice temporal, así que no tocan data/chroma/.
"""

import copy
import shutil

import pytest

from src.evidence.contract import validate_evidence
from src.evidence.terms import define_term
from src.rag.chunking import load_fragments, term_aliases
from src.rag.index import (
    DOCUMENT_PREFIX,
    QUERY_PREFIX,
    OllamaPrefixedEmbedding,
    build_index,
    check_ollama,
    get_client,
    resolve_host,
)
from src.rag.retrieve import lexical_matches, query_core, retrieve
from src.utils import get_path, load_config

OLLAMA_OK = check_ollama(load_config(), timeout=3)["ok"]
needs_ollama = pytest.mark.skipif(not OLLAMA_OK, reason="Ollama no responde o no tiene el modelo de embeddings")


def _aliases():
    frags = load_fragments(get_path(load_config(), "knowledge_dir"))
    return {f["id"]: term_aliases(f) for f in frags}


# ===== Sin Ollama =====
def test_config_tiene_coleccion_y_modelo_de_embeddings():
    config = load_config()
    assert config["ollama"]["chroma_collection"] == "base_documental"
    assert config["ollama"]["embedding_model"] == "nomic-embed-text"


def test_resolve_host_respeta_ollama_host(monkeypatch):
    config = load_config()
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    assert resolve_host(config) == config["ollama"]["host"]
    monkeypatch.setenv("OLLAMA_HOST", "http://127.0.0.1:12345")
    assert resolve_host(config) == "http://127.0.0.1:12345"


class _FakeClient:
    """Sustituto de ollama.Client que guarda lo que recibe y devuelve vectores fijos."""

    def __init__(self):
        self.inputs = []

    def embed(self, model, input):
        self.inputs.append((model, list(input)))
        return {"embeddings": [[1.0, 0.0, 0.0] for _ in input]}


def test_embedding_function_usa_prefijos_de_nomic():
    ef = OllamaPrefixedEmbedding(host="http://localhost:11434", model="nomic-embed-text")
    ef._client = _FakeClient()
    ef(["documento"])
    ef.embed_query(["pregunta"])
    assert ef._client.inputs == [
        ("nomic-embed-text", [DOCUMENT_PREFIX + "documento"]),
        ("nomic-embed-text", [QUERY_PREFIX + "pregunta"]),
    ]
    assert ef.default_space() == "cosine"
    assert OllamaPrefixedEmbedding.build_from_config(ef.get_config()).model == "nomic-embed-text"


def test_query_core_quita_frases_de_pregunta():
    assert query_core("¿Qué significa GCL?") == "gcl"
    assert query_core("¿Qué son las cuentas expuestas?") == "cuenta expuesta"
    assert query_core("¿Qué es la vintage?") == "vintage"


@pytest.mark.parametrize("pregunta, esperado, nivel", [
    ("¿Qué significa GCL?", "gcl_ncl#gcl-perdida-bruta", 2),
    ("GCL", "gcl_ncl#gcl-perdida-bruta", 2),
    ("¿Qué es la pérdida neta?", "gcl_ncl#ncl-perdida-neta", 2),
    ("¿Qué son las vintages?", "vintage#vintage", 2),
    ("¿Qué es DARIA 2.0?", "estrategias#daria-2-0-no-evaluable-en-riesgo", 2),
    ("¿Qué rangos de score tiene DARIA?", "segmentos_y_scores#rangos-de-score-de-daria", 2),
    ("¿Qué significa confianza baja en un perfil?", "confianza#confianza", 1),
])
def test_lexical_matches_encuentra_el_termino(pregunta, esperado, nivel):
    hits = lexical_matches(pregunta, _aliases())
    assert hits[esperado]["nivel"] == nivel


def test_lexical_matches_prefiere_el_nombre_mas_largo():
    hits = lexical_matches("¿Qué es DARIA 2.0?", _aliases())
    # "daria" (familia) queda contenido en "daria 2.0" y no cuenta.
    assert "estrategias#familias-de-estrategia" not in hits


def test_lexical_matches_sin_coincidencia():
    assert lexical_matches("receta de pozole", _aliases()) == {}


def test_define_term_sin_termino_es_sin_evidencia():
    paquete = define_term("   ")
    assert paquete["estado"] == "sin_evidencia" and paquete["fragmentos"] == []
    assert validate_evidence(paquete) == []


def test_define_term_sin_indice_es_sin_evidencia(tmp_path):
    config = copy.deepcopy(load_config())
    config["paths"]["chroma_dir"] = str(tmp_path / "chroma_vacio")
    paquete = define_term("GCL", config)
    assert paquete["estado"] == "sin_evidencia"
    assert "09_indexar_chroma.py" in paquete["motivo"]
    assert validate_evidence(paquete) == []
    assert paquete["versiones"]["modelo_embeddings"] == "nomic-embed-text"
    assert len(paquete["versiones"]["base_documental"]) == 12


# ===== Con Ollama (índice temporal) =====
@pytest.fixture(scope="module")
def indexed_config(tmp_path_factory):
    config = copy.deepcopy(load_config())
    config["paths"]["chroma_dir"] = str(tmp_path_factory.mktemp("chroma"))
    summary = build_index(config)
    assert summary["fragmentos"] == len(load_fragments(get_path(config, "knowledge_dir")))
    return config


@needs_ollama
def test_build_index_usa_embeddings_de_ollama_y_es_reconstruible(indexed_config):
    collection = get_client(indexed_config).get_collection("base_documental")
    assert isinstance(collection.configuration.get("embedding_function"), OllamaPrefixedEmbedding)
    antes = collection.count()
    # Reconstruir no duplica: borra y recrea la colección.
    assert build_index(indexed_config)["fragmentos"] == antes


@needs_ollama
@pytest.mark.parametrize("pregunta, titulo", [
    ("¿Qué significa GCL?", "GCL (pérdida bruta)"),
    ("¿Qué es NCL?", "NCL (pérdida neta)"),
    ("¿Qué es Over30?", "Over30 (mora de más de 30 días)"),
    ("¿Qué quiere decir MOB?", "MOB (month on books)"),
    ("¿Qué son las cuentas expuestas?", "Cuentas expuestas (ENRACCTS)"),
])
def test_retrieve_pone_primero_la_definicion(indexed_config, pregunta, titulo):
    hits = retrieve(pregunta, k=3, config=indexed_config)
    assert hits[0]["titulo"] == titulo
    assert all(set(h) == {"fuente", "titulo", "texto", "puntaje"} for h in hits)
    assert all(0 <= h["puntaje"] <= 1 and round(h["puntaje"], 2) == h["puntaje"] for h in hits)
    assert hits[0]["fuente"].startswith("data/knowledge/")


@needs_ollama
def test_retrieve_es_determinista(indexed_config):
    assert retrieve("¿Qué es la tasa de impago?", 3, indexed_config) == retrieve("¿Qué es la tasa de impago?", 3, indexed_config)


@needs_ollama
def test_define_term_ok_cumple_el_contrato(indexed_config):
    paquete = define_term("GCL", indexed_config)
    assert validate_evidence(paquete) == []
    assert paquete["estado"] == "ok" and paquete["motivo"] is None
    assert paquete["fragmentos"][0]["titulo"] == "GCL (pérdida bruta)"
    assert paquete["cifras"] == {} and paquete["tablas"] == [] and paquete["simulado"] is False
    assert paquete["parametros"] == {"termino": "GCL"}
    assert set(paquete["versiones"]) == {"base_documental", "modelo_embeddings"}


@needs_ollama
def test_define_term_fuera_de_tema_es_sin_evidencia(indexed_config):
    paquete = define_term("receta de pozole con chile", indexed_config)
    assert paquete["estado"] == "sin_evidencia" and paquete["fragmentos"] == []
    assert validate_evidence(paquete) == []


@needs_ollama
def test_define_term_indice_desactualizado_es_sin_evidencia(indexed_config, tmp_path):
    config = copy.deepcopy(indexed_config)
    knowledge = tmp_path / "knowledge"
    shutil.copytree(get_path(indexed_config, "knowledge_dir"), knowledge)
    (knowledge / "booking.md").write_text("# Booking\n\n## Booking\n\nTexto cambiado.\n", encoding="utf-8")
    config["paths"]["knowledge_dir"] = str(knowledge)
    paquete = define_term("Booking", config)
    assert paquete["estado"] == "sin_evidencia" and "reconstrúyelo" in paquete["motivo"]
    assert validate_evidence(paquete) == []


@needs_ollama
def test_define_term_ollama_caido_es_sin_evidencia(indexed_config, monkeypatch):
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    config = copy.deepcopy(indexed_config)
    config["ollama"]["host"] = "http://127.0.0.1:9"
    config["ollama"]["timeout_seconds"] = 3
    paquete = define_term("GCL", config)
    assert paquete["estado"] == "sin_evidencia" and "Ollama no responde" in paquete["motivo"]
    assert validate_evidence(paquete) == []


def test_list_terms_un_tema_por_documento_sin_chroma(tmp_path):
    from src.assistant import templates
    from src.evidence.terms import list_terms
    config = load_config()
    paquete = define_term(None, config=config, listar=True)
    assert validate_evidence(paquete) == [] and paquete["estado"] == "ok"
    assert paquete["parametros"] == {"termino": None, "listar": True}
    docs = sorted(get_path(config, "knowledge_dir").glob("*.md"))
    assert [f["fuente"].rsplit("/", 1)[-1] for f in paquete["fragmentos"]] == [d.name for d in docs]
    assert all(f["titulo"] and f["texto"].endswith((".", "?", "!")) for f in paquete["fragmentos"])
    texto = templates.verified_answer(paquete)
    assert texto.count("\n- **") == len(docs) and "GCL y NCL" in texto
    # Sin documentos: se abstiene.
    vacio = copy.deepcopy(config)
    vacio["paths"]["knowledge_dir"] = str(tmp_path)
    assert list_terms(vacio)["estado"] == "sin_evidencia"


def test_define_term_inexistente_no_lista_y_se_abstiene_sin_indice(tmp_path):
    config = copy.deepcopy(load_config())
    config["paths"]["chroma_dir"] = str(tmp_path / "sin_indice")
    paquete = define_term("FOOBARX", config=config)
    assert paquete["estado"] == "sin_evidencia" and paquete["parametros"] == {"termino": "FOOBARX"}


@needs_ollama
def test_dos_definiciones_a_la_vez_no_chocan():
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(lambda t: define_term(t)["estado"], ["GCL", "NCL", "MOB", "vintage"]))
    assert results == ["ok"] * 4
