"""Evidencia determinista para el asistente (contrato: docs/contratos/evidencia.md)."""

from src.evidence.batch_summary import summarize_batch
from src.evidence.contract import CONSULTAS, ESTADOS, validate_evidence
from src.evidence.history import compare_groups, observed_rates_by, vintage_evolution
from src.evidence.inputs import data_sha256, load_history
from src.evidence.service import get_evidence, list_mock_names, real_evidence
from src.evidence.shap_evidence import explain_profile, variable_effect
from src.evidence.strategy_evidence import suggest_strategy

# define_term (C7) no se importa aquí: depende de chromadb y ollama (requirements/assistant.txt).
# Se importa desde src.evidence.terms cuando hace falta. La inferencia real de C1, C2 y C4 vive en
# src/serving/engine.py y se importa solo en modo "real" (necesita xgboost).

__all__ = [
    "CONSULTAS", "ESTADOS", "compare_groups", "data_sha256", "explain_profile", "get_evidence",
    "list_mock_names", "load_history", "observed_rates_by", "real_evidence", "suggest_strategy",
    "summarize_batch", "validate_evidence", "variable_effect", "vintage_evolution",
]
