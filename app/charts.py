"""Gráficas de la interfaz, pensadas para personal sin formación técnica.

Reglas de diseño (iguales en toda la app):
    - Cada gráfica responde una pregunta, que es su título.
    - Las tasas se leen como "de cada 100 cuentas": 0.097 -> 9.7 de cada 100.
    - Colores con significado fijo: riesgo de verde a rojo; r.Reca champ petróleo y DARIA 1.6 aqua (colores de la marca).
    - El color nunca es la única señal: siempre va con texto.
"""

from typing import Any, Dict, List

import pandas as pd
import plotly.graph_objects as go

INK = "#0F2733"
MUTED = "#4F6875"
GRID = "#DCE8EC"
PAPER = "#FFFFFF"
ACCENT = "#003449"  # petróleo de la marca
NIVELES = ["Bajo", "Medio", "Alto", "Crítico"]
RIESGO = {"Bajo": "#2E7D5B", "Medio": "#C49A1C", "Alto": "#D2691E", "Crítico": "#B3261E"}
ESTRATEGIA = {"r.Reca champ": "#003449", "DARIA 1.6": "#1C97AD"}  # petróleo y aqua de la marca
FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif"

# Etiquetas legibles de las variables del modelo (claves del contrato).
ETIQUETAS = {
    "estrategia": "Estrategia", "segmento_estrategia": "Segmento", "producto": "Producto", "canal": "Canal",
    "rango_edad": "Edad", "rango_score": "Score", "familia": "Familia de estrategia", "mes_booking": "Mes de apertura",
}


def per100(rate: float) -> str:
    """0.0969 -> '9.7'."""
    return f"{rate * 100:.1f}"


def _layout(fig: go.Figure, title: str, height: int) -> go.Figure:
    fig.update_layout(
        title={"text": title, "x": 0, "xanchor": "left", "font": {"size": 16, "color": INK}},
        font={"family": FONT, "color": INK, "size": 13}, paper_bgcolor=PAPER, plot_bgcolor=PAPER,
        height=height, margin={"l": 8, "r": 8, "t": 56, "b": 8}, showlegend=False,
    )
    return fig


# ===== Termómetro de riesgo de un perfil =====
def risk_thermometer(rate: float, level: str, thresholds: Dict[str, float], marker: str = "Este perfil",
                     title: str = "¿Qué tan riesgoso es? Atrasos de más de 30 días en 6 meses, de cada 100 cuentas") -> go.Figure:
    """Barra con las zonas de riesgo (límites reales) y una marca donde cae el perfil.

    Eje: cuentas que se atrasan más de 30 días en 6 meses, de cada 100.
    """
    p50, p80, p95 = (thresholds[k] * 100 for k in ("p50", "p80", "p95"))
    top = max(p95 * 1.35, rate * 100 * 1.15)
    edges = [0, p50, p80, p95, top]
    fig = go.Figure()
    for i, name in enumerate(NIVELES):
        fig.add_shape(type="rect", x0=edges[i], x1=edges[i + 1], y0=0, y1=1, line_width=0,
                      fillcolor=RIESGO[name], opacity=0.22 if name != level else 0.55)
        fig.add_annotation(x=(edges[i] + edges[i + 1]) / 2, y=0.5, text=f"<b>{name}</b>" if name == level else name,
                           showarrow=False, font={"color": INK, "size": 13})
    for x in edges[1:4]:
        fig.add_annotation(x=x, y=-0.08, text=f"{x:.1f}", showarrow=False, yanchor="top",
                           font={"color": MUTED, "size": 11})
    value = rate * 100
    fig.add_shape(type="line", x0=value, x1=value, y0=-0.05, y1=1.05, line={"color": INK, "width": 3})
    fig.add_annotation(x=value, y=1.08, yanchor="bottom", showarrow=False,
                       text=f"<b>{marker}: {per100(rate)} de cada 100</b>", font={"size": 13, "color": INK})
    fig.update_xaxes(range=[0, top], showgrid=False, showticklabels=False, zeroline=False)
    fig.update_yaxes(range=[-0.35, 1.45], visible=False)
    return _layout(fig, title, 190)


# ===== Distribución del lote =====
def risk_distribution(levels: pd.Series, thresholds: Dict[str, float]) -> go.Figure:
    """Cuántos perfiles hay en cada nivel, con el rango de cada nivel en la etiqueta."""
    counts = levels.value_counts().reindex(NIVELES, fill_value=0)
    if thresholds:
        p50, p80, p95 = (per100(thresholds[k]) for k in ("p50", "p80", "p95"))
        ranges = {"Bajo": f"hasta {p50}", "Medio": f"{p50} a {p80}", "Alto": f"{p80} a {p95}", "Crítico": f"más de {p95}"}
    else:
        ranges = {n: "" for n in NIVELES}
    labels = [f"<b>{n}</b><br><span style='color:{MUTED}'>{ranges[n]} de cada 100</span>" for n in NIVELES]
    fig = go.Figure(go.Bar(y=labels, x=counts.values, orientation="h", marker_color=[RIESGO[n] for n in NIVELES],
                           text=[f"{v} perfil{'es' if v != 1 else ''}" for v in counts.values], textposition="outside",
                           cliponaxis=False, hoverinfo="skip"))
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(visible=False, range=[0, max(counts.max(), 1) * 1.3])
    return _layout(fig, "¿Cuántos perfiles hay en cada nivel de riesgo?", 260)


# ===== Factores del modelo (SHAP) =====
def factors_chart(contribuciones: List[Dict[str, Any]], n: int = 6) -> go.Figure:
    """Barras divergentes: a la derecha lo que sube el riesgo estimado, a la izquierda lo que lo baja.

    El tamaño es relativo (influencia en el modelo); no se muestra la escala logit.
    """
    df = pd.DataFrame(contribuciones)
    df = df.reindex(df["contribucion_logit"].abs().sort_values(ascending=False).index)
    # Solo las que pesan al menos 10% de la mayor: las diminutas se ven como barras vacías y confunden.
    strongest = float(df["contribucion_logit"].abs().max() or 0)
    small = df[df["contribucion_logit"].abs() < 0.1 * strongest]
    df = df[df["contribucion_logit"].abs() >= 0.1 * strongest].head(n).iloc[::-1]
    labels = [f"{ETIQUETAS.get(v, v)}: {val}" for v, val in zip(df["variable"], df["valor"])]
    colors = [RIESGO["Crítico"] if c > 0 else RIESGO["Bajo"] for c in df["contribucion_logit"]]
    text = ["sube el riesgo" if c > 0 else "baja el riesgo" for c in df["contribucion_logit"]]
    fig = go.Figure(go.Bar(x=df["contribucion_logit"], y=labels, orientation="h", marker_color=colors, text=text,
                           textposition="outside", cliponaxis=False, hoverinfo="skip"))
    lim = float(df["contribucion_logit"].abs().max() or 1) * 1.8
    fig.add_vline(x=0, line_color=MUTED, line_width=1)
    fig.update_xaxes(range=[-lim, lim], showticklabels=False, showgrid=False, zeroline=False,
                     title={"text": "← baja el riesgo estimado        sube el riesgo estimado →",
                            "font": {"color": MUTED, "size": 12}})
    fig.update_yaxes(showgrid=False)
    axis_title = "← baja el riesgo estimado        sube el riesgo estimado →"
    if len(small):
        names = ", ".join(ETIQUETAS.get(v, v).lower() for v in small["variable"])
        axis_title += f"<br><span style='font-size:11px'>Con influencia mínima: {names}.</span>"
    fig.update_xaxes(title={"text": axis_title, "font": {"color": MUTED, "size": 12}})
    return _layout(fig, "¿Qué características pesan más en la estimación de este perfil?", 90 + 44 * len(df))


# ===== Comparación de estrategias =====
def strategy_difference(diff: float, low: float, high: float) -> go.Figure:
    """Diferencia DARIA 1.6 − r.Reca champ con su intervalo de 95%, frente a la línea del cero.

    Si toda la barra queda de un lado del cero, la diferencia es concluyente.
    """
    d, lo, hi = diff * 100, low * 100, high * 100
    span = max(abs(lo), abs(hi), abs(d), 0.5) * 1.6
    fig = go.Figure()
    fig.add_vrect(x0=-span, x1=0, fillcolor=ESTRATEGIA["DARIA 1.6"], opacity=0.07, line_width=0)
    fig.add_vrect(x0=0, x1=span, fillcolor=ESTRATEGIA["r.Reca champ"], opacity=0.07, line_width=0)
    fig.add_annotation(x=-span * 0.97, y=1.35, xanchor="left", showarrow=False, text="DARIA 1.6 tiene menos atrasos",
                       font={"color": ESTRATEGIA["DARIA 1.6"], "size": 12})
    fig.add_annotation(x=span * 0.97, y=1.35, xanchor="right", showarrow=False, text="r.Reca champ tiene menos atrasos",
                       font={"color": ESTRATEGIA["r.Reca champ"], "size": 12})
    fig.add_vline(x=0, line_color=INK, line_width=1.5)
    fig.add_annotation(x=0, y=0.32, showarrow=False, yanchor="bottom", font={"color": MUTED, "size": 11},
                       text="0 = sin diferencia", bgcolor=PAPER)
    fig.add_trace(go.Scatter(x=[lo, hi], y=[1, 1], mode="lines", line={"color": INK, "width": 12}, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=[d], y=[1], mode="markers", marker={"color": PAPER, "size": 14,
                                                                     "line": {"color": INK, "width": 3}}, hoverinfo="skip"))
    fig.add_annotation(x=d, y=0.72, showarrow=False, font={"size": 12, "color": INK},
                       text=f"Diferencia: {abs(d):.1f} de cada 100 (rango probable {lo:.1f} a {hi:.1f})")
    fig.update_xaxes(range=[-span, span], showgrid=False, zeroline=False, showticklabels=False)
    fig.update_yaxes(range=[0.25, 1.6], visible=False)
    return _layout(fig, "¿La diferencia es clara? Si la barra no cruza la línea del centro, sí", 200)


# ===== Gráficas del asistente (a partir de la especificación de src/assistant/charts.py) =====
def bars(spec: Dict[str, Any]) -> go.Figure:
    """Barras horizontales; tasas como "de cada 100", conteos tal cual."""
    is_rate = spec.get("formato") == "tasa"
    pairs = list(zip(spec["categorias"], spec["valores"]))
    if spec.get("ordenar"):
        pairs.sort(key=lambda p: p[1], reverse=True)
    categories = [c for c, _ in pairs]
    values = [v * 100 if is_rate else v for _, v in pairs]
    if spec.get("niveles"):
        # Un nivel de riesgo por barra (comparación de perfiles): el color sale del nivel, no de la categoría.
        levels = dict(zip(spec["categorias"], spec["niveles"]))
        colors = [RIESGO.get(levels.get(c), MUTED) for c in categories]
    elif spec.get("colores") == "riesgo":
        colors = [RIESGO.get(c, MUTED) for c in categories]
    elif spec.get("colores") == "extremos" and len(values) > 2:
        # La más alta en rojo y la más baja en verde; el resto en gris para no competir.
        hi, lo = max(values), min(values)
        colors = [RIESGO["Crítico"] if v == hi else RIESGO["Bajo"] if v == lo else "#AEB6C0" for v in values]
    else:
        colors = [ACCENT] * len(values)
    text = [f"{v:.1f} de cada 100" if is_rate else f"{v:,.0f}" for v in values]
    fig = go.Figure(go.Bar(y=categories, x=values, orientation="h", marker_color=colors, text=text,
                           textposition="outside", cliponaxis=False, hoverinfo="skip"))
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(visible=False, range=[0, (max(values) if values else 1) * 1.35])
    return _layout(fig, spec["titulo"], 90 + 34 * len(values))


def line(spec: Dict[str, Any]) -> go.Figure:
    """Línea de la tasa acumulada por mes, con el valor en cada punto."""
    y = [v * 100 for v in spec["y"]]
    fig = go.Figure(go.Scatter(x=spec["x"], y=y, mode="lines+markers+text", line={"color": ACCENT, "width": 3},
                               marker={"size": 8, "color": ACCENT}, text=[f"{v:.1f}" for v in y],
                               textposition="top center", hoverinfo="skip"))
    fig.update_xaxes(title={"text": spec.get("eje_x", ""), "font": {"color": MUTED}}, showgrid=False, dtick=1)
    fig.update_yaxes(title={"text": "de cada 100 cuentas", "font": {"color": MUTED}}, gridcolor=GRID,
                     range=[0, (max(y) if y else 1) * 1.2])
    return _layout(fig, spec["titulo"], 340)


def strategy_bars(spec: Dict[str, Any]) -> go.Figure:
    names = list(spec["tasas"])
    values = [spec["tasas"][n] * 100 for n in names]
    fig = go.Figure(go.Bar(x=names, y=values, marker_color=[ESTRATEGIA.get(n, MUTED) for n in names],
                           text=[f"{v:.1f} de cada 100" for v in values], textposition="outside", cliponaxis=False,
                           hoverinfo="skip"))
    fig.update_yaxes(visible=False, range=[0, max(values) * 1.3])
    return _layout(fig, spec["titulo"], 300)


def figures_from_spec(spec: Dict[str, Any]) -> List[go.Figure]:
    """Figuras de Plotly para una especificación de gráfica del asistente."""
    tipo = spec.get("tipo")
    if tipo == "factores":
        filas = [{"variable": f["variable"], "valor": f["valor"], "contribucion_logit": f["contribucion"]}
                 for f in spec["filas"]]
        return [factors_chart(filas)]
    if tipo == "barras":
        return [bars(spec)]
    if tipo == "linea":
        return [line(spec)]
    if tipo == "estrategia":
        figs = [strategy_bars(spec)]
        if spec.get("inferior") is not None:
            figs.append(strategy_difference(spec["diferencia"], spec["inferior"], spec["superior"]))
        return figs
    return []
