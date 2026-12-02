"""Contratos de la API (tarea 4.1): entrada y salida de cada servicio, con Pydantic.

Servicios (api/main.py):
    POST /validar?tipo=perfiles|historico  cuerpo: CSV en UTF-8 -> ValidacionRespuesta
    POST /predecir                          PrediccionEntrada (perfiles en JSON) -> PrediccionRespuesta
    POST /predecir/csv                      cuerpo: CSV de perfiles -> PrediccionRespuesta
    POST /explicar                          PerfilEntrada -> ExplicacionRespuesta
    POST /comparar                          PerfilEntrada -> ComparacionRespuesta
    POST /historico/comparar                cuerpo: CSV histórico -> HistoricoRespuesta
    POST /chat                              ChatEntrada -> ChatRespuesta (docs/contratos/chat.md)
    GET  /estado                            -> EstadoSistema
    GET  /plantilla/perfiles.csv            -> plantilla de CSV descargable

Los nombres de campo están en español porque son los que ve el usuario al exportar.
"""

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

EstadoPerfil = Literal["ok", "no_evaluable"]
NivelRiesgo = Literal["Bajo", "Medio", "Alto", "Crítico"]
# "No aplica" en estrategias no evaluables en riesgo (DARIA 2.0), regla de src/consistency/rules.py.
NivelConfianza = Literal["Alta", "Media", "Baja", "No aplica"]


class Versiones(BaseModel):
    """Versiones de modelo y de datos con que se calculó un resultado."""

    model_config = ConfigDict(extra="allow")
    modelo_s1: Optional[str] = None
    modelo_s3: Optional[str] = None
    datos_sha256: Optional[str] = None
    horizonte_mob: int = 6


# ===== Entrada de perfiles =====
class PerfilEntrada(BaseModel):
    """Perfil de adquisición. Obligatorias las seis dimensiones; opcionales id, vintage y cuentas.

    vintage (AAAAMM) solo sirve para derivar el mes de booking; cuentas_planeadas habilita
    el monto total (S2 = cuentas_planeadas × S1).
    """

    model_config = ConfigDict(extra="forbid")
    estrategia: str
    segmento_estrategia: str
    producto: str
    canal: str
    rango_edad: str
    rango_score: str
    id_perfil: Optional[str] = None
    vintage: Optional[int] = None
    cuentas_planeadas: Optional[int] = Field(default=None, ge=0)


class PrediccionEntrada(BaseModel):
    perfiles: List[PerfilEntrada] = Field(min_length=1)


# ===== Validación =====
class Hallazgo(BaseModel):
    """Un problema del archivo: qué falló, en qué fila y columna, y qué hacer."""

    regla: str
    severidad: Literal["bloqueante", "aviso"]
    fila: Optional[int] = None
    columna: Optional[str] = None
    que_fallo: str
    que_hacer: str


class ValidacionRespuesta(BaseModel):
    valido: bool
    tipo: Literal["perfiles", "historico"]
    filas: int
    columnas_descartadas: List[str] = []
    hallazgos: List[Hallazgo] = []
    resumen: str


# ===== Predicción (salida por perfil) =====
class ResultadoPerfil(BaseModel):
    """Salida por perfil (también son las columnas de la exportación a CSV)."""

    id_perfil: str
    estrategia: str
    segmento_estrategia: str
    producto: str
    canal: str
    rango_edad: str
    rango_score: str
    vintage: Optional[int] = None
    cuentas_planeadas: Optional[int] = None
    linea_promedio: Optional[float] = Field(None, description="S1: línea promedio esperada por cuenta, en pesos.")
    monto_total: Optional[float] = Field(None, description="S2 = cuentas_planeadas × S1, en pesos.")
    tasa_impago: Optional[float] = Field(None, description="S3: tasa acumulada de Over30 a 6 meses (fracción 0–1).")
    nivel_riesgo: Optional[NivelRiesgo] = None
    estrategia_sugerida: Optional[str] = Field(None, description="S4 o 'Sin diferencia concluyente'.")
    intervalo_inferior: Optional[float] = None
    intervalo_superior: Optional[float] = None
    confianza: Optional[NivelConfianza] = None
    estado: EstadoPerfil
    motivo: Optional[str] = None
    alerta_revision: bool = Field(False, description="True si el riesgo es Crítico: requiere revisión (nunca rechazo).")
    frase_lectura: str
    modelo_s1: Optional[str] = None
    modelo_s3: Optional[str] = None
    datos_sha256: Optional[str] = None
    horizonte_mob: int = 6
    simulado: bool


class ResumenLote(BaseModel):
    perfiles_totales: int
    perfiles_evaluados: int
    perfiles_no_evaluables: int
    perfiles_riesgo_critico: int
    monto_total_esperado: Optional[float] = None


class PrediccionRespuesta(BaseModel):
    lote_id: str
    resultados: List[ResultadoPerfil]
    resumen: ResumenLote
    simulado: bool
    aviso: Optional[str] = None


# ===== Explicación (SHAP) =====
class Contribucion(BaseModel):
    variable: str
    valor: str
    direccion: Literal["sube", "baja"]
    contribucion_logit: float


class ExplicacionRespuesta(BaseModel):
    perfil: Dict[str, Any]
    estado: Literal["ok", "no_evaluable", "sin_evidencia"]
    motivo: Optional[str] = None
    tasa_impago: Optional[float] = None
    nivel_riesgo: Optional[str] = None
    contribuciones: List[Contribucion] = []
    frases: List[str] = []
    nota: str = "Estas explicaciones describen cómo usa las variables el modelo; no establecen relaciones causales."
    versiones: Dict[str, Any] = {}
    simulado: bool


# ===== Comparación de estrategias (S4) =====
class TasaEstrategia(BaseModel):
    estrategia: str
    metodo: Literal["observado", "prediccion"]
    tasa_over30: float


class ComparacionRespuesta(BaseModel):
    perfil: Dict[str, Any]
    estado: Literal["ok", "no_evaluable", "sin_evidencia"]
    motivo: Optional[str] = None
    estrategia_sugerida: Optional[str] = None
    diferencia_tasa: Optional[float] = None
    intervalo_inferior: Optional[float] = None
    intervalo_superior: Optional[float] = None
    nivel_intervalo: Optional[float] = None
    metodos_coinciden: Optional[bool] = None
    tasas: List[TasaEstrategia] = []
    frases: List[str] = []
    versiones: Dict[str, Any] = {}
    simulado: bool


class PerfilEstrategia(BaseModel):
    """Un perfil (producto × canal × edad) del comparador y si tiene evidencia para comparar."""

    producto: str
    canal: str
    rango_edad: str
    disponible: bool
    resultado: str = Field(description="Estrategia sugerida, 'Sin diferencia concluyente' o el motivo del bloqueo.")
    motivo: Optional[str] = None


class CombinacionDominio(BaseModel):
    """Combinación familia–segmento–producto–canal y si los modelos la vieron al entrenar."""

    familia: str
    segmento_estrategia: str
    producto: str
    canal: str
    linea: bool = Field(description="Está en el dominio de S1 (se puede estimar la línea).")
    riesgo: bool = Field(description="Está en el dominio de S3 (se puede estimar el riesgo).")


class DominioRespuesta(BaseModel):
    combinaciones: List[CombinacionDominio]
    simulado: bool


class PerfilesEstrategiaRespuesta(BaseModel):
    perfiles: List[PerfilEstrategia]
    disponibles: int
    bloqueados: int
    simulado: bool


# ===== Histórico: observado contra predicho =====
class FilaHistorico(BaseModel):
    """Una cohorte madura agregada: tasa observada (MOB 6) contra la predicha por S3."""

    estrategia: str
    segmento_estrategia: str
    producto: str
    canal: str
    rango_edad: str
    rango_score: str
    cuentas_expuestas: float
    tasa_observada: Optional[float] = None
    tasa_predicha: Optional[float] = None


class HistoricoRespuesta(BaseModel):
    validacion: ValidacionRespuesta
    filas: List[FilaHistorico] = []
    razon_observado_predicho: Optional[float] = None
    simulado: bool
    aviso: Optional[str] = None


# ===== Chat (docs/contratos/chat.md) =====
class ChatEntrada(BaseModel):
    model_config = ConfigDict(extra="forbid")
    pregunta: str = Field(min_length=1, max_length=1000)
    perfil: Optional[Dict[str, Any]] = None
    lote_id: Optional[str] = None
    conversacion_id: Optional[str] = Field(
        default=None, description="Conversación del historial donde se guarda el turno; sin ella se crea una nueva.")
    guardar: bool = Field(default=True, description="False para no guardar el turno en el historial.")
    perfiles: Optional[Dict[str, Dict[str, Any]]] = Field(
        default=None, max_length=8,
        description="Perfiles con nombre que se agregan a la conversación (por ejemplo, desde «Agregar a la comparación»).")
    perfil_activo: Optional[str] = Field(default=None, max_length=60,
                                         description="Perfil que el usuario eligió como activo en la interfaz.")


class Barrera(BaseModel):
    aprobada: bool
    cifras_sin_respaldo: List[str]
    uso_plantilla: bool


class ChatRespuesta(BaseModel):
    respuesta: str
    estado: Literal["respondida", "abstenida", "no_soportada", "conversacion"]
    consulta_id: Optional[str] = None
    funcion: Optional[str] = None
    parametros: Dict[str, Any] = {}
    versiones: Dict[str, Any] = {}
    estado_evidencia: Optional[Literal["ok", "no_evaluable", "sin_evidencia"]] = None
    motivo: Optional[str] = None
    barrera: Barrera
    consultas_disponibles: List[str] = []
    simulado: bool
    conversacion_id: Optional[str] = Field(default=None, description="Conversación del historial donde quedó el turno.")
    grafica: Optional[Dict[str, Any]] = Field(
        default=None, description="Especificación de la gráfica (src/assistant/charts.py); cifras solo del paquete.")
    herramientas: List[Dict[str, Any]] = Field(
        default=[], description="Herramientas que llamó el agente en este turno: funcion, parametros y estado.")
    perfiles: Dict[str, Dict[str, Any]] = Field(
        default={}, description="Perfiles con nombre de la conversación (solo campos del catálogo, sin cifras).")
    grafica_pedida: bool = Field(default=False, description="True si la pregunta pidió una gráfica; si no, la app la "
                                                            "muestra cerrada («Ver gráfica»).")
    perfil_activo: Optional[str] = None
    compactacion: Optional[Dict[str, Any]] = Field(
        default=None, description="Si este turno resumió la parte más antigua de la conversación: {'resumen': texto}.")


# ===== Historial de conversaciones =====
class ConversacionResumen(BaseModel):
    id: str
    titulo: str
    creada: str
    actualizada: str
    mensajes: int


class MensajeHistorial(BaseModel):
    orden: int
    pregunta: str
    respuesta: Dict[str, Any] = Field(description="Respuesta completa del chat, con el formato de ChatRespuesta.")
    perfil: Optional[Dict[str, Any]] = None
    lote_id: Optional[str] = None
    creado: str


class ConversacionDetalle(ConversacionResumen):
    mensajes_lista: List[MensajeHistorial]


class Renombrar(BaseModel):
    titulo: str = Field(min_length=1, max_length=200)


# ===== Estado del sistema =====
class EstadoSistema(BaseModel):
    api: Literal["ok"] = "ok"
    prediction_mode: str
    evidence_mode: str
    modelos_publicados: Dict[str, Optional[str]]
    ollama: Dict[str, Any]
    limites: Dict[str, Any]
    salud_modelo: Dict[str, Any] = Field(default_factory=dict, description="Estado del monitoreo de S3 (Fase 4C).")
    umbrales_riesgo: Dict[str, float] = Field(default_factory=dict,
                                              description="Límites p50, p80 y p95 de la tasa (Bajo ≤ p50 < Medio ≤ p80 < Alto ≤ p95 < Crítico).")
    simulado: bool


class Error(BaseModel):
    """Cuerpo de los errores de la API: qué falló y qué hacer."""

    detalle: str
    que_hacer: Optional[str] = None
