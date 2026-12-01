"""Dashboard del proyecto: Juego: trompo (aprendizaje por refuerzo).

Lee los archivos que genera el notebook (carpeta resultados_finales/ o la última corrida) y muestra:
resumen, curvas de aprendizaje, progreso por etapas, política y valores, partida animada y bitácora.
Ejecutar:  python app.py   y abrir http://127.0.0.1:8050
"""
import os, json, glob, copy
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from dash import Dash, dcc, html, Input, Output, State, ctx

# ----------------------------------------------------------------------------------------------
# Constantes y localización de los datos
# ----------------------------------------------------------------------------------------------
# Paleta: fondo plomo claro, tarjetas blancas y colores sobrios (azul, violeta, turquesa, rojo)
BG, SURF, BORDE = "#e4e7eb", "#ffffff", "#cdd3da"
TXT, TXT2 = "#1f2933", "#5f6b76"
ACENTO, PLOMO, VIOLETA, ROJO, AZUL, TURQ, MADERA = "#3f5d7d", "#6b7a8a", "#7b61a8", "#c8443a", "#2f6db5", "#2a9d8f", "#8d7b68"
GRIS = "#9aa5b1"
FUENTE = "Inter, 'Segoe UI', system-ui, Arial, sans-serif"
NOM = {"qlearning": "Q-Learning", "sarsa": "SARSA"}
COL = {"qlearning": AZUL, "sarsa": VIOLETA}                    # un color por algoritmo
COL_A, COL_B, COL_MUERTO = ROJO, TURQ, GRIS                 # un color por jugador
COL_ACC = [GRIS, AZUL, VIOLETA, ROJO]                      # esperar, jalar lana, ataque suave, ataque fuerte
COL_LANZ = [GRIS, MADERA, ROJO]                             # lanzamiento suave, medio, fuerte
ETIQ_W = ["<30%", "30-55", "55-80", ">80%"]
POS = {0: "centro", 1: "medio", 2: "borde"}
DIST = {0: "en contacto", 1: "cerca", 2: "lejos"}
ACC_TXT = {"ESPERAR": "espera", "JALAR_LANA": "jala la lana", "ATAQUE_SUAVE": "ataque suave", "ATAQUE_FUERTE": "¡ataque fuerte!"}
CAUSA_TXT = {"muerte": "el trompo rival dejó de girar", "fuera": "el trompo rival salió del círculo",
             "tiempo": "se acabó el tiempo y giraba con más fuerza", "doble_perdida": "ambos perdieron a la vez"}


S_LANZ = 432                                       # índice del estado de lanzamiento en la tabla Q (4*4*3*3*3 estados + 1)


def buscar_datos():
    """Carpeta con los resultados: variable TROMPO_DATA, resultados_finales/ o la última corrida."""
    if os.environ.get("TROMPO_DATA"):
        return os.environ["TROMPO_DATA"]
    aqui = os.path.dirname(os.path.abspath(__file__))
    for ruta in (os.path.join(aqui, "..", "resultados_finales"), os.path.join(aqui, "resultados_finales")):
        if os.path.exists(os.path.join(ruta, "dashboard_checkpoints.csv")):
            return ruta
    cand = sorted(glob.glob(os.path.join(aqui, "..", "resultados", "corrida_*")) +
                  glob.glob(os.path.join(aqui, "resultados", "corrida_*")))
    if not cand:
        raise SystemExit("No se encontraron resultados. Ejecuta primero el notebook o define TROMPO_DATA.")
    return cand[-1]


DATA = buscar_datos()
print("Datos:", os.path.abspath(DATA))
for _nombre in ("dashboard_episodios.csv", "dashboard_checkpoints.csv", "dashboard_estabilizacion.csv", "dashboard_progreso_etapas.csv",
                "trayectorias_etapas.csv", "config.json"):
    if not os.path.exists(os.path.join(DATA, _nombre)):
        raise SystemExit(f"Falta el archivo {_nombre} en la carpeta {os.path.abspath(DATA)}.\n"
                         "Define la carpeta correcta con:  $env:TROMPO_DATA=\"ruta\\de\\tu\\corrida\"  y vuelve a correr python app.py")


def leer(nombre):
    ruta = os.path.join(DATA, nombre)
    return pd.read_csv(ruta) if os.path.exists(ruta) else pd.DataFrame()


EP, CHK, EST = leer("dashboard_episodios.csv"), leer("dashboard_checkpoints.csv"), leer("dashboard_estabilizacion.csv")
PROG, TRAY = leer("dashboard_progreso_etapas.csv"), leer("trayectorias_etapas.csv")
with open(os.path.join(DATA, "config.json"), encoding="utf-8") as f:
    CFG = json.load(f)
LOG = open(os.path.join(DATA, "bitacora.log"), encoding="utf-8").read().splitlines() if os.path.exists(
    os.path.join(DATA, "bitacora.log")) else []
SNAPS = {}
for alg in NOM:
    ruta = os.path.join(DATA, f"Q_snapshots_{alg}.npz")
    if os.path.exists(ruta):
        z = np.load(ruta)
        SNAPS[alg] = {k: z[k] for k in z.files}
for _nombre, _df in (("dashboard_episodios.csv", EP), ("dashboard_checkpoints.csv", CHK)):
    if "algoritmo" not in _df.columns:
        raise SystemExit(f"{_nombre} no tiene la columna 'algoritmo' (columnas: {list(_df.columns)}). "
                         f"Es de otra versión del notebook; vuelve a generar los resultados. Carpeta: {os.path.abspath(DATA)}")
ALGS = [a for a in NOM if a in CHK["algoritmo"].unique()]
CHK["wr"] = (CHK["wr_A"] + CHK["wr_B"]) / 2
N_CORR = CHK["corrida_id"].nunique()


def rgba(hex_, a):
    h = hex_.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{a})"


def estilo(fig, h=420):
    fig.update_layout(template="plotly_white", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=h,
                      font=dict(color=TXT, family=FUENTE), colorway=[AZUL, VIOLETA, ROJO, TURQ, MADERA, PLOMO],
                      margin=dict(l=50, r=20, t=55, b=45), legend=dict(orientation="h", y=-0.22))
    fig.update_xaxes(gridcolor="#e3e7eb", zerolinecolor="#c9d0d7")
    fig.update_yaxes(gridcolor="#e3e7eb", zerolinecolor="#c9d0d7")
    return fig


def banda(fig, x, m, s, color, nombre, row, col, dash=None, leyenda=True):
    """Línea promedio con banda de ±1 desviación estándar."""
    fig.add_trace(go.Scatter(x=x, y=m + s, mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"), row=row, col=col)
    fig.add_trace(go.Scatter(x=x, y=m - s, mode="lines", line=dict(width=0), fill="tonexty", fillcolor=rgba(color, 0.2),
                             showlegend=False, hoverinfo="skip"), row=row, col=col)
    fig.add_trace(go.Scatter(x=x, y=m, mode="lines", name=nombre, showlegend=leyenda, line=dict(color=color, width=2.5, dash=dash)), row=row, col=col)


# ----------------------------------------------------------------------------------------------
# Figuras de resumen y aprendizaje
# ----------------------------------------------------------------------------------------------
def indicadores():
    max_ep, cada = CHK["episodio"].max(), CFG["eval_cada"]
    out = {}
    for alg in ALGS:
        c = CHK[(CHK["algoritmo"] == alg) & (CHK["episodio"] >= max_ep - 3 * cada)]
        wr = c.groupby("corrida_id")["wr"].mean()
        e = EST[EST["algoritmo"] == alg]
        out[alg] = dict(wr=wr.mean(), wr_sd=wr.std() if len(wr) > 1 else 0.0, est=e["episodio_estab"].mean(),
                        est_sd=e["episodio_estab"].std() if len(e) > 1 else 0.0, t=e["tiempo_estab_seg"].mean(),
                        ok=int(e["episodio_estab"].notna().sum()), n=len(e))
    return out


def ep_self():
    """Partidas de entrenamiento entre los dos agentes (sin los rivales fijos de la liga)."""
    return EP[EP["rival"] == "self"] if "rival" in EP.columns else EP


def fig_res_wr():
    ind = indicadores()
    fig = go.Figure(go.Bar(x=[NOM[a] for a in ALGS], y=[ind[a]["wr"] for a in ALGS], marker_color=[COL[a] for a in ALGS],
                           error_y=dict(type="data", array=[ind[a]["wr_sd"] for a in ALGS]),
                           text=[f"{ind[a]['wr']:.0%}" for a in ALGS], textposition="outside"))
    fig.add_hline(y=0.5, line_dash="dot", line_color="gray")
    fig.update_layout(title="Victorias contra rival aleatorio (final)", yaxis=dict(range=[0, 1.05], tickformat=".0%"))
    return estilo(fig, 400)


def fig_res_ganador():
    ult = ep_self().groupby("algoritmo").tail(1000)
    fig = go.Figure()
    for lado, color in (("A", COL_A), ("B", COL_B), ("Empate", GRIS)):
        fig.add_trace(go.Bar(name=f"Gana {lado}" if lado != "Empate" else "Empate", x=[NOM[a] for a in ALGS],
                             y=[(ult[ult["algoritmo"] == a]["ganador"] == lado).mean() for a in ALGS], marker_color=color))
    fig.update_layout(barmode="stack", title="¿Qué lado gana? (corrida 1, últimos 1000)", yaxis_tickformat=".0%")
    return estilo(fig, 400)


def fig_res_causas():
    ult = ep_self().groupby("algoritmo").tail(1000)
    fig = go.Figure()
    for causa, color in (("muerte", PLOMO), ("fuera", ROJO), ("tiempo", AZUL), ("doble_perdida", "#c3cad2")):
        fig.add_trace(go.Bar(name=causa, x=[NOM[a] for a in ALGS],
                             y=[(ult[ult["algoritmo"] == a]["causa"] == causa).mean() for a in ALGS], marker_color=color))
    fig.update_layout(barmode="stack", title="¿Cómo terminan las partidas?", yaxis_tickformat=".0%")
    return estilo(fig, 400)


def _una(titulo, h=380):
    fig = make_subplots(rows=1, cols=1)
    fig.update_layout(title=titulo, xaxis_title="Episodio")
    return fig, h


def fig_curva_wr():
    fig, h = _una(f"Victorias contra rival aleatorio (media de {N_CORR} corridas ± desv.)")
    for alg in ALGS:
        g = CHK[CHK["algoritmo"] == alg].groupby("episodio")["wr"]
        banda(fig, g.mean().index, g.mean().values, g.std().fillna(0).values, COL[alg], NOM[alg], 1, 1)
    fig.add_hline(y=0.5, line_dash="dot", line_color="gray")
    fig.update_yaxes(tickformat=".0%")
    return estilo(fig, h)


def fig_curva_cambio():
    fig, h = _una("Estabilización: % de estados cuya mejor acción cambió")
    for alg in ALGS:
        g = CHK[CHK["algoritmo"] == alg].groupby("episodio")["cambio_politica_A"]
        banda(fig, g.mean().index, g.mean().values * 100, g.std().fillna(0).values * 100, COL[alg], NOM[alg], 1, 1)
    fig.add_hline(y=CFG["umbral_estab"] * 100, line_dash="dot", line_color=ROJO, annotation_text="umbral de estabilización")
    return estilo(fig, h)


def fig_recompensa():
    fig, h = _una("Recompensa por episodio (corrida 1, media móvil 200; línea punteada = jugador B)")
    for alg in ALGS:
        d = EP[EP["algoritmo"] == alg].sort_values("episodio")
        fig.add_trace(go.Scatter(x=d["episodio"], y=d["rec_A"].rolling(200, min_periods=1).mean(), name=f"{NOM[alg]} · A",
                                 line=dict(color=COL[alg], width=2.5)))
        fig.add_trace(go.Scatter(x=d["episodio"], y=d["rec_B"].rolling(200, min_periods=1).mean(), name=f"{NOM[alg]} · B",
                                 line=dict(color=COL[alg], width=2, dash="dot")))
    return estilo(fig, h)


def fig_td():
    fig, h = _una("Error TD medio |R + γ·máx Q(s′,a′) − Q(s,a)| (corrida 1, media móvil 200)")
    for alg in ALGS:
        d = EP[EP["algoritmo"] == alg].sort_values("episodio")
        fig.add_trace(go.Scatter(x=d["episodio"], y=d["td_A"].rolling(200, min_periods=1).mean(), name=NOM[alg],
                                 line=dict(color=COL[alg], width=2.5)))
    return estilo(fig, h)


def fig_lado_gana():
    d0 = ep_self()
    fig = make_subplots(rows=1, cols=len(ALGS), subplot_titles=[NOM[a] for a in ALGS], shared_yaxes=True)
    for c, alg in enumerate(ALGS, start=1):
        d = d0[d0["algoritmo"] == alg].sort_values("episodio")
        dum = pd.get_dummies(d["ganador"]).astype(float).rolling(300, min_periods=1).mean()
        for lado, color in (("A", COL_A), ("B", COL_B), ("Empate", GRIS)):
            if lado in dum:
                fig.add_trace(go.Scatter(x=d["episodio"], y=dum[lado], name=lado, line=dict(color=color, width=2.5),
                                         showlegend=(c == 1)), row=1, col=c)
        fig.add_hline(y=0.5, line_dash="dot", line_color="gray", row=1, col=c)
    fig.update_layout(title="¿Qué lado gana? Victorias en self-play (A juega primero; media móvil 300)")
    fig.update_xaxes(title_text="Episodio"); fig.update_yaxes(tickformat=".0%")
    return estilo(fig, 380)


def fig_lanzamiento_evo():
    if "lanz_A" not in EP.columns:
        return estilo(go.Figure(), 380)
    fig = make_subplots(rows=len(ALGS), cols=2, subplot_titles=[f"{NOM[a]} · jugador {j}" for a in ALGS for j in "AB"],
                        vertical_spacing=0.14)
    for r, alg in enumerate(ALGS, start=1):
        d = EP[EP["algoritmo"] == alg].sort_values("episodio")
        for c, col in enumerate(("lanz_A", "lanz_B"), start=1):
            prop = pd.get_dummies(d[col]).astype(float).rolling(300, min_periods=1).mean()
            for k, nombre in enumerate(("Suave", "Medio", "Fuerte")):
                fig.add_trace(go.Scatter(x=d["episodio"], y=prop.get(k, 0 * d["episodio"]), name=nombre, stackgroup=f"s{r}{c}",
                                         line=dict(width=0.5, color=COL_LANZ[k]), fillcolor=rgba(COL_LANZ[k], 0.85),
                                         showlegend=(r == 1 and c == 1)), row=r, col=c)
    fig.update_layout(title="Fuerza de lanzamiento elegida a lo largo del entrenamiento")
    fig.update_yaxes(range=[0, 1], tickformat=".0%"); fig.update_xaxes(title_text="Episodio", row=len(ALGS))
    return estilo(fig, 380 if len(ALGS) == 1 else 560)


CAMPOS_ETAPA = [("wr_vs_B_final", "contra el B ya entrenado"), ("wr_vs_azar", "contra un rival aleatorio"),
                ("wr_vs_pasivo", "contra un rival pasivo (solo espera)"), ("wr_vs_atacante", "contra un atacante fijo")]


def campos_etapa():
    return [c for c in CAMPOS_ETAPA if c[0] in PROG.columns]


def fig_etapa(campo, titulo):
    etapas = sorted(PROG["etapa"].unique())
    x = [f"ep {e}" for e in etapas]
    fig = make_subplots(rows=1, cols=1)
    for alg in ALGS:
        g = PROG[PROG["algoritmo"] == alg].groupby("etapa")[campo]
        banda(fig, x, g.mean().reindex(etapas).values, g.std().fillna(0).reindex(etapas).values, COL[alg], NOM[alg], 1, 1)
    fig.add_hline(y=0.5, line_dash="dot", line_color="gray")
    fig.update_layout(title=f"Victorias de A (en cada etapa) {titulo}", xaxis_title="Etapa (episodio)",
                      yaxis=dict(range=[0, 1], tickformat=".0%"))
    return estilo(fig, 380)


def fig_estab():
    fig = go.Figure()
    for alg in ALGS:
        e = EST[EST["algoritmo"] == alg].dropna(subset=["episodio_estab"])
        fig.add_trace(go.Box(y=e["episodio_estab"], name=NOM[alg], marker_color=COL[alg], boxpoints="all", jitter=0.4,
                             pointpos=0, line=dict(width=2)))
    fig.update_layout(title="Episodio en que se estabiliza la política (una marca por corrida)", yaxis_title="Episodio")
    return estilo(fig, 380)


def fig_epsilon():
    d = EP[EP["algoritmo"] == ALGS[0]].sort_values("episodio")
    fig = go.Figure(go.Scatter(x=d["episodio"], y=d["epsilon"], line=dict(color=ACENTO, width=2.5)))
    fig.update_layout(title="ε: exploración (ε-greedy)", xaxis_title="Episodio", yaxis_title="ε")
    return estilo(fig, 340)


def fig_alpha():
    d = EP[EP["algoritmo"] == ALGS[0]].sort_values("episodio")
    fig = go.Figure(go.Scatter(x=d["episodio"], y=d["alpha"], line=dict(color=TURQ, width=2.5)))
    fig.update_layout(title="α: tasa de aprendizaje", xaxis_title="Episodio", yaxis_title="α")
    return estilo(fig, 340)


# ----------------------------------------------------------------------------------------------
# Política y valores
# ----------------------------------------------------------------------------------------------
def matrices(Q, rj, rr, di):
    """Mejor acción y valor V(s) para cada combinación de giro propio y giro del rival."""
    pol, val = np.full((4, 4), np.nan), np.full((4, 4), np.nan)
    for ow in range(4):
        for orv in range(4):
            s = (((ow * 4 + orv) * 3 + rj) * 3 + rr) * 3 + di
            q = Q[s, 3:7]
            if np.any(q != 0):
                pol[ow, orv], val[ow, orv] = np.argmax(q), q.max()
    return pol, val


ESCALA_ACC = [[0, COL_ACC[0]], [.25, COL_ACC[0]], [.25, COL_ACC[1]], [.5, COL_ACC[1]], [.5, COL_ACC[2]], [.75, COL_ACC[2]],
              [.75, COL_ACC[3]], [1, COL_ACC[3]]]


def mapas_politica(Q, rj, rr, di):
    pol, val = matrices(Q, rj, rr, di)
    letras = np.array(["Esperar", "Jalar\nlana", "Ataque\nsuave", "Ataque\nfuerte"])
    txt = np.where(np.isnan(pol), "", letras[np.nan_to_num(pol).astype(int)])
    f1 = go.Figure(go.Heatmap(z=pol, x=ETIQ_W, y=ETIQ_W, text=txt, texttemplate="%{text}", colorscale=ESCALA_ACC, zmin=-.5, zmax=3.5,
                              showscale=False, xgap=3, ygap=3, hoverinfo="skip"))
    f1.update_layout(title="Mejor acción en cada estado (política)", xaxis_title="Giro del rival", yaxis_title="Giro propio")
    f1.update_yaxes(autorange="reversed")
    f2 = go.Figure(go.Heatmap(z=val, x=ETIQ_W, y=ETIQ_W, text=[["" if np.isnan(v) else f"{v:.0f}" for v in fila] for fila in val],
                              texttemplate="%{text}", colorscale="Blues", colorbar=dict(title="V(s)"), xgap=3, ygap=3))
    f2.update_layout(title="Valor del estado V(s) = máx Q(s,a)", xaxis_title="Giro del rival", yaxis_title="Giro propio")
    f2.update_yaxes(autorange="reversed")
    return estilo(f1, 430), estilo(f2, 430)


def fig_lanzamiento(Q, jugador):
    f = go.Figure(go.Bar(x=["Suave", "Medio", "Fuerte"], y=Q[S_LANZ, 0:3], marker_color=COL_LANZ,
                         text=np.round(Q[S_LANZ, 0:3], 1), textposition="outside"))
    f.update_layout(title=f"Valor Q del lanzamiento inicial (jugador {jugador})", yaxis_title="Q(s, a)")
    return estilo(f, 430)


def fig_evolucion_politica(alg, jug, rj, rr, di):
    """Cómo cambian la política (arriba) y el valor V(s) (abajo) a medida que avanza el entrenamiento."""
    etapas = sorted(int(k.split("_")[1]) for k in SNAPS[alg] if k.startswith(jug + "_"))
    n = len(etapas)
    mats = [matrices(SNAPS[alg][f"{jug}_{e}"], rj, rr, di) for e in etapas]
    vals = np.concatenate([m[1].ravel() for m in mats])
    vmin, vmax = (np.nanmin(vals), np.nanmax(vals)) if np.any(~np.isnan(vals)) else (0, 1)
    fig = make_subplots(rows=2, cols=n, subplot_titles=[f"ep {e}" for e in etapas], vertical_spacing=0.16, horizontal_spacing=0.02)
    letras = np.array(["E", "J", "a", "A"])
    for c, (e, (pol, val)) in enumerate(zip(etapas, mats), start=1):
        txt = np.where(np.isnan(pol), "", letras[np.nan_to_num(pol).astype(int)])
        fig.add_trace(go.Heatmap(z=pol, x=ETIQ_W, y=ETIQ_W, text=txt, texttemplate="%{text}", colorscale=ESCALA_ACC, zmin=-.5, zmax=3.5,
                                 showscale=False, xgap=2, ygap=2, hoverinfo="skip"), row=1, col=c)
        fig.add_trace(go.Heatmap(z=val, x=ETIQ_W, y=ETIQ_W, colorscale="Blues", zmin=vmin, zmax=vmax, xgap=2, ygap=2,
                                 showscale=(c == n), colorbar=dict(title="V(s)", len=0.42, y=0.2)), row=2, col=c)
    fig.update_yaxes(autorange="reversed", tickfont=dict(size=9))
    fig.update_xaxes(tickfont=dict(size=9))
    fig.update_yaxes(showticklabels=False, col=2)
    for c in range(3, n + 1):
        fig.update_yaxes(showticklabels=False, col=c)
    fig.update_xaxes(showticklabels=False, row=1)
    fig.update_layout(title="Cómo cambian la política (arriba: E esperar · J jalar lana · a ataque suave · A ataque fuerte) "
                            "y el valor V(s) (abajo) durante el entrenamiento")
    return estilo(fig, 560)


# ----------------------------------------------------------------------------------------------
# Animación de los trompos (posiciones 2D reales, lana y choques)
# ----------------------------------------------------------------------------------------------
def disco(cx, cy, rad, theta, n=36, aspas=3):
    """Trompo visto desde arriba: un círculo con aspas que giran (las aspas son solo para notar el giro)."""
    t = np.linspace(0, 2 * np.pi, n + 1)
    xs, ys = list(cx + rad * np.cos(t)), list(cy + rad * np.sin(t))              # contorno del cuerpo
    for k in range(aspas):                                                       # aspas: centro -> borde -> centro
        ang = theta + k * 2 * np.pi / aspas
        xs += [cx, cx + rad * np.cos(ang), cx]
        ys += [cy, cy + rad * np.sin(ang), cy]
    return np.array(xs), np.array(ys)


def circulo(radio, n=120):
    t = np.linspace(0, 2 * np.pi, n)
    return radio * np.cos(t), radio * np.sin(t)


def mano(j, radio):
    """Donde está parado cada jugador (de ahí sale la lana)."""
    return np.array([-1.3 * radio if j == 0 else 1.3 * radio, 0.0])


def hist_desde_df(df):
    """Convierte las filas de trayectorias_etapas.csv en una lista de estados."""
    df = df.sort_values("tick").reset_index(drop=True)
    H = [dict(tick=int(r["tick"]), om=[float(r["omega_A"]), float(r["omega_B"])],
              pos=[[float(r["x_A"]), float(r["y_A"])], [float(r["x_B"]), float(r["y_B"])]], impacto=float(r["impacto"]),
              jug=r["jugador_actuo"] if isinstance(r["jugador_actuo"], str) else None,
              acc=r["accion"] if isinstance(r["accion"], str) else None) for _, r in df.iterrows()]
    return H, df["ganador"].iloc[0], df["causa"].iloc[0]


def construir_animacion(H, gan, causa, radio, rb, nsub=6, texto_final=None, con_final=True, inicio_final=False):
    perdedor = {"A": "B", "B": "A"}.get(gan)
    K, cols = 0.0065, (COL_A, COL_B)
    th, frames, pasos, f = [0.0, 0.0], [], [], 0

    def trazas(om, pos, th, f, choque, final, hilo=(0.0, 0.0)):
        out, pp = [], []
        for j in (0, 1):
            inest = float(np.clip(1 - om[j] / 100, 0, 1))                  # un trompo lento se tambalea
            pp.append(np.array(pos[j], dtype=float) + 0.03 * inest * np.array([np.sin(0.9 * f + 2 * j), np.cos(1.3 * f + j)]))
        d = pp[1] - pp[0]
        dist = float(np.hypot(d[0], d[1]))
        if dist < 2 * rb:                                                  # los cuerpos nunca se dibujan superpuestos
            n = d / dist if dist > 1e-6 else np.array([1.0, 0.0])
            falta = (2 * rb - dist) / 2
            pp[0], pp[1] = pp[0] - n * falta, pp[1] + n * falta
        for j, nom in enumerate("AB"):
            col = COL_MUERTO if final and (perdedor == nom or gan == "Empate") else cols[j]
            x, y = disco(pp[j][0], pp[j][1], rb, th[j])
            out.append(go.Scatter(x=x, y=y, fill="toself", fillcolor=rgba(col, 0.85), line=dict(color="white", width=1.5), mode="lines"))
        for j in (0, 1):                                                   # la lana solo aparece al lanzar o al jalar; si no, el trompo gira suelto
            m = mano(j, radio)
            if hilo[j] > 0:
                fin_ = m + (pp[j] - m) * hilo[j]
                out.append(go.Scatter(x=[m[0], fin_[0]], y=[m[1], fin_[1]], mode="lines", line=dict(color=cols[j], width=3)))
            else:
                out.append(go.Scatter(x=[], y=[]))
        if choque > 0:                                                     # destello en el punto de choque
            mid = (pp[0] + pp[1]) / 2
            out.append(go.Scatter(x=[mid[0]], y=[mid[1]], mode="markers",
                                  marker=dict(symbol="star", size=24 + 34 * choque, color="#ffffff", line=dict(color="#1f2933", width=2.5))))
        else:
            out.append(go.Scatter(x=[], y=[]))
        return out

    def agregar(om, pos, titulo, choque=0.0, final=False, lbl="", hilo=(0.0, 0.0)):
        nonlocal f
        frames.append(go.Frame(data=trazas(om, pos, th, f, choque, final, hilo), traces=[2, 3, 4, 5, 6], name=str(f),
                               layout=go.Layout(title=dict(text=titulo, x=0.5, font=dict(size=20)))))
        pasos.append(dict(method="animate", label=lbl, args=[[str(f)], dict(mode="immediate", frame=dict(duration=0, redraw=True),
                                                                             transition=dict(duration=0))]))
        f += 1

    ini_pos = H[0]["pos"]
    for i in range(10):                                                    # lanzamiento: el trompo sale de la mano con la lana
        t = (i + 1) / 10
        e = 1 - (1 - t) ** 2
        pos = [list(mano(j, radio) + (np.array(ini_pos[j]) - mano(j, radio)) * e) for j in (0, 1)]
        for j in (0, 1):
            th[j] += max(H[0]["om"][j], 0) * K
        agregar(H[0]["om"], pos, "Lanzamiento: cada jugador tira su trompo con la lana", hilo=(1.0, 1.0), lbl="lanz" if i == 0 else "")
    for i in range(4):                                                     # el jugador retira la lana y el trompo queda girando solo
        for j in (0, 1):
            th[j] += max(H[0]["om"][j], 0) * K
        agregar(H[0]["om"], ini_pos, "Lanzamiento: se retira la lana", hilo=(1 - (i + 1) / 4,) * 2)
    if len(H) == 1:
        agregar(H[0]["om"], H[0]["pos"], "Los trompos acaban de caer al círculo", lbl="0")
    for i in range(len(H) - 1):
        a, b = H[i], H[i + 1]
        titulo = f"Tick {b['tick']}" + (f" · {b['jug']}: {ACC_TXT.get(b['acc'], b['acc'])}" if b["acc"] else "") + \
                 (" · choque" if b["impacto"] > 0 else "")
        for s in range(nsub):
            t = s / nsub
            om = [a["om"][j] + (b["om"][j] - a["om"][j]) * t for j in (0, 1)]
            pos = [[a["pos"][j][k] + (b["pos"][j][k] - a["pos"][j][k]) * t for k in (0, 1)] for j in (0, 1)]
            for j in (0, 1):
                th[j] += max(om[j], 0) * K
            jala = tuple(1.0 if (b["acc"] == "JALAR_LANA" and b["jug"] == nom) else 0.0 for nom in "AB")
            agregar(om, pos, titulo, choque=b["impacto"] if s >= nsub // 2 else 0.0, lbl=str(b["tick"]) if s == 0 else "", hilo=jala)
    if con_final and gan is not None:
        z = H[-1]
        fin = texto_final or (("Empate" if gan == "Empate" else f"Gana {gan}") + f" — {CAUSA_TXT.get(causa, causa)}")
        for k in range(12):
            for j in (0, 1):
                th[j] += max(z["om"][j], 0) * K * 0.3
            agregar(z["om"], z["pos"], fin, final=True, lbl="fin" if k == 0 else "")

    cx, cy = circulo(radio)
    cx2, cy2 = circulo(radio * 0.5)
    ini = frames[-1] if inicio_final else frames[0]
    fig = go.Figure(data=[
        go.Scatter(x=cx, y=cy, mode="lines", fill="toself", fillcolor="rgba(95,111,128,0.10)", line=dict(color="#475569", width=5),
                   hoverinfo="skip", showlegend=False),
        go.Scatter(x=cx2, y=cy2, mode="lines", line=dict(color="rgba(71,85,105,0.30)", width=2, dash="dot"),
                   hoverinfo="skip", showlegend=False),
        *ini.data], frames=frames)
    fig.update_traces(showlegend=False)
    for nombre, col, j in (("A", COL_A, 0), ("B", COL_B, 1)):
        m = mano(j, radio)
        fig.add_annotation(x=m[0] * 1.12, y=m[1] + 0.35, text=f"<b>Jugador {nombre}</b>", showarrow=False, font=dict(color=col, size=15))
    lim = radio * 1.6
    fig.update_xaxes(range=[-lim, lim], visible=False)
    fig.update_yaxes(range=[-lim * 0.75, lim * 0.75], visible=False, scaleanchor="x", scaleratio=1)

    def play(txt, dur):
        return dict(label=txt, method="animate", args=[None, dict(frame=dict(duration=dur, redraw=True),
                                                                   transition=dict(duration=0), fromcurrent=True, mode="immediate")])
    fig.update_layout(
        template="plotly_white", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=620,
        font=dict(color=TXT, family=FUENTE),
        title=dict(text=ini.layout.title.text, x=0.5, font=dict(size=20)), margin=dict(l=10, r=10, t=70, b=10),
        updatemenus=[dict(type="buttons", direction="left", x=0.02, y=0.0, xanchor="left", yanchor="top", pad=dict(t=60),
                          buttons=[play("Lento", 90), play("Normal", 45), play("Rápido", 20),
                                   dict(label="Pausa", method="animate",
                                        args=[[None], dict(mode="immediate", frame=dict(duration=0, redraw=False),
                                                           transition=dict(duration=0))])])],
        sliders=[dict(active=len(pasos) - 1 if inicio_final else 0, steps=pasos, x=0.02, len=0.96, y=0.0, yanchor="top",
                      pad=dict(t=20), currentvalue=dict(prefix="Tick: "))])
    return fig


def figura_animada(df, radio):
    H, gan, causa = hist_desde_df(df)
    return construir_animacion(H, gan, causa, radio, CFG.get("radio_cuerpo", 0.45))


def fig_curvas_partida(df, radio):
    df = df.sort_values("tick")
    entre = np.hypot(df["x_A"] - df["x_B"], df["y_A"] - df["y_B"])
    f = make_subplots(rows=1, cols=3, subplot_titles=("Velocidad de giro", "Distancia de cada trompo al centro", "Distancia entre los trompos"))
    for nombre, col in (("A", COL_A), ("B", COL_B)):
        f.add_trace(go.Scatter(x=df["tick"], y=df[f"omega_{nombre}"], name=f"Trompo {nombre}", mode="lines+markers",
                               line=dict(color=col, width=3)), row=1, col=1)
        f.add_trace(go.Scatter(x=df["tick"], y=df[f"dist_{nombre}"], name=f"Trompo {nombre}", mode="lines+markers",
                               line=dict(color=col, width=3), showlegend=False), row=1, col=2)
    f.add_trace(go.Scatter(x=df["tick"], y=entre, mode="lines+markers", line=dict(color=VIOLETA, width=3), showlegend=False), row=1, col=3)
    f.add_hline(y=CFG["omega_min"], line_dash="dash", line_color=ROJO, row=1, col=1, annotation_text="muere")
    f.add_hline(y=radio, line_dash="dash", line_color=ROJO, row=1, col=2, annotation_text="borde")
    f.add_hline(y=2 * CFG.get("radio_cuerpo", 0.45), line_dash="dash", line_color=PLOMO, row=1, col=3, annotation_text="contacto")
    for t in df[df["impacto"] > 0]["tick"]:
        for c in (1, 2, 3):
            f.add_vline(x=t, line_dash="dot", line_color="#1f2933", opacity=0.45, row=1, col=c)      # línea oscura = choque
    f.update_xaxes(title_text="Tick")
    return estilo(f, 360)


def fig_cuadros(df, radio, n=6):
    """Seis cuadros de la partida sobre el círculo (posiciones reales, lana y choques)."""
    H, gan, causa = hist_desde_df(df)
    rb = CFG.get("radio_cuerpo", 0.45)
    idx = np.unique(np.linspace(0, len(H) - 1, n).astype(int))
    n = len(idx)
    titulos = [f"Tick {H[i]['tick']}" + (" · choque" if H[i]["impacto"] > 0 else "") for i in idx]
    fig = make_subplots(rows=1, cols=n, subplot_titles=titulos, horizontal_spacing=0.01)
    cx, cy = circulo(radio)
    for c, i in enumerate(idx, start=1):
        h = H[i]
        pos = [np.array(p, dtype=float) for p in h["pos"]]
        fig.add_trace(go.Scatter(x=cx, y=cy, mode="lines", fill="toself", fillcolor="rgba(95,111,128,0.10)",
                                 line=dict(color="#475569", width=2), hoverinfo="skip", showlegend=False), row=1, col=c)
        for j, col in enumerate((COL_A, COL_B)):
            m = mano(j, radio)
            if h["acc"] == "JALAR_LANA" and h["jug"] == "AB"[j]:           # la lana solo se ve cuando el jugador la jala
                fig.add_trace(go.Scatter(x=[m[0], pos[j][0]], y=[m[1], pos[j][1]], mode="lines", line=dict(color=col, width=2.5),
                                         hoverinfo="skip", showlegend=False), row=1, col=c)
            x, y = disco(pos[j][0], pos[j][1], rb, 0.5)
            fig.add_trace(go.Scatter(x=x, y=y, mode="lines", fill="toself", fillcolor=rgba(col, 0.85), line=dict(color="white", width=1),
                                     hoverinfo="skip", showlegend=False), row=1, col=c)
        if h["impacto"] > 0:
            mid = (pos[0] + pos[1]) / 2
            fig.add_trace(go.Scatter(x=[mid[0]], y=[mid[1]], mode="markers", hoverinfo="skip", showlegend=False,
                                     marker=dict(symbol="star", size=26, color="#ffffff", line=dict(color="#1f2933", width=2))), row=1, col=c)
    lim = radio * 1.6
    for c in range(1, n + 1):
        fig.update_xaxes(range=[-lim, lim], visible=False, row=1, col=c)
        fig.update_yaxes(range=[-lim * 0.75, lim * 0.75], visible=False, scaleanchor="x" + (str(c) if c > 1 else ""), scaleratio=1, row=1, col=c)
    fig.update_layout(title="Cuadros de la partida (rojo = A, turquesa = B; la estrella blanca marca un choque; la línea es la lana cuando se jala)")
    return estilo(fig, 300)


# ----------------------------------------------------------------------------------------------
# Textos
# ----------------------------------------------------------------------------------------------
TEORIA = """
### Marco teórico y justificación del método

**1. Proceso de decisión de Markov (MDP).** El juego se modela como un MDP (S, A, P, R, γ). El estado
(giro propio, giro del rival, distancia de cada trompo al centro y distancia entre los dos trompos) resume todo lo necesario para predecir lo que sigue
(propiedad de Markov). Markov es el *marco*: define el problema, pero no dice cómo resolverlo.

**2. Ecuación de optimalidad de Bellman.** Q\\*(s,a) = E[ R + γ · máx Q\\*(s′,a′) ]. Es la herramienta que *resuelve*
el MDP: descompone el valor de una jugada en la recompensa inmediata más el valor descontado del mejor futuro. Por eso
un buen lanzamiento al inicio recibe crédito aunque la victoria llegue varios turnos después.

**3. Aprendizaje por diferencia temporal (TD).** El agente no conoce la física del juego (*model-free*) y aprende
jugando. Tras cada paso actualiza su tabla Q con el error TD:

> Q(s,a) ← Q(s,a) + α · [ R + γ · máx Q(s′,a′) − Q(s,a) ]

**4. ¿Por qué Q-Learning?** Es *off-policy*: aprende la política óptima aunque explore con ε-greedy, y su
actualización es la ecuación de Bellman de optimalidad aplicada a la experiencia. El espacio de estados discretizado
(433 estados × 7 acciones) es pequeño, así que una tabla Q es suficiente y no se necesitan redes neuronales.

**5. ¿Y SARSA?** Es *on-policy*: usa la acción que realmente elegirá (Q(s′,a′)) y por eso incorpora el riesgo de su propia
exploración. Se entrena también como método de comparación.

**6. Exploración y aprendizaje.** ε-greedy con ε decreciente (de 1.0 a 0.05): primero explora, luego explota. La tasa
α también decrece (de 0.2 a 0.005) para que las estimaciones se estabilicen.

**7. Recompensas.** +1 por turno que el trompo sigue girando dentro del círculo, +100 si gana, −100 si pierde
(±50 si se acaba el tiempo).

**8. Física del juego.** Cada trompo es un cuerpo circular con posición 2D y velocidad. Se lanza con la lana (más fuerza = más giro pero peor puntería); después la lana se retira y el trompo gira suelto. Más adelante el jugador puede volver a usarla un momento para jalar su trompo y moverlo un poco (por ejemplo para esquivar un choque), y la retira otra vez. Cuando los cuerpos se tocan **chocan**: se separan, rebotan y el que recibe el golpe pierde giro (el que embiste pierde poco). Un trompo con poco giro se vuelve inestable y se desvía. Pierde el que sale del círculo o deja de girar.\n\n**9. Entrenamiento por liga.** Parte de las partidas (20 %) se juega contra rivales fijos (azar, pasivo, atacante) para que el agente no solo aprenda contra otro agente que también cambia.\n\n**Limitaciones.** La física del giro es una simplificación inventada para el modelo; los resultados dependen del azar,
por eso se repite el entrenamiento en varias corridas independientes con distinta semilla y se muestra la variación.
"""

COMPONENTES = [("Agente", "Jugador que lanza el trompo (A y B)"),
               ("Entorno", "Círculo de juego en 2D: fricción, deriva, lana y choques entre cuerpos circulares"),
               ("Estado", "Giro propio y del rival, distancia de cada uno al centro y distancia entre ambos (433 estados)"),
               ("Acción", "Lanzar (suave, medio, fuerte); luego esperar, jalar la lana para mover el trompo, ataque suave o ataque fuerte"),
               ("Recompensa", "+1 por turno girando; +100 gana; −100 pierde"),
               ("Política", "ε-greedy sobre la tabla Q"),
               ("Función de valor", "Q(s,a): valor esperado de cada acción en cada estado")]

# ----------------------------------------------------------------------------------------------
# Interfaz
# ----------------------------------------------------------------------------------------------
from flask import send_from_directory

app = Dash(__name__, suppress_callback_exceptions=True, title="Juego: trompo")
app.index_string = """<!DOCTYPE html><html><head>{%metas%}<title>{%title%}</title>{%favicon%}{%css%}
<style>
:root{color-scheme:light;--Dash-Fill-Inverse-Strong:#ffffff;--Dash-Fill-Interactive-Strong:#3f5d7d;--Dash-Fill-Interactive-Weak:#e4e7eb;
--Dash-Fill-Disabled:#eef0f3;--Dash-Fill-Primary-Hover:#eef0f3;--Dash-Fill-Primary-Active:#e4e7eb;--Dash-Text-Strong:#1f2933;
--Dash-Text-Primary:#1f2933;--Dash-Text-Weak:#5f6b76;--Dash-Text-Disabled:#9aa5b1;--Dash-Stroke-Strong:#b7c0c9;--Dash-Stroke-Weak:#cdd3da}
body{margin:0;background:#e4e7eb;color:#1f2933;font-family:Inter,'Segoe UI',system-ui,Arial,sans-serif}
.card{background:#ffffff;border:1px solid #cdd3da;border-radius:14px;padding:16px 20px;min-width:0}
.hero{display:flex;justify-content:space-between;align-items:center;gap:16px;flex-wrap:wrap;padding:6px 4px 22px}
.hero h1{margin:0;font-size:36px;letter-spacing:-.02em;color:#1f2933}
.hero .sub{color:#5f6b76;margin-top:6px}
.chips{display:flex;gap:8px;flex-wrap:wrap}
.chip{border:1px solid #cdd3da;border-radius:999px;padding:6px 14px;font-size:13px;color:#1f2933;background:#ffffff}
.chip b{color:#3f5d7d}
.kpis{display:flex;gap:14px;flex-wrap:wrap;margin-top:16px}
.kpi{flex:1;min-width:210px}
.kpi h4{margin:0;color:#5f6b76;font-weight:500;font-size:12px;text-transform:uppercase;letter-spacing:.07em}
.kpi .v{font-size:30px;font-weight:700;margin:6px 0 2px}.kpi .s{color:#5f6b76;font-size:13px}
.grid2,.grid3{display:grid;gap:16px;margin-top:16px}
.grid2{grid-template-columns:repeat(2,minmax(0,1fr))}.grid3{grid-template-columns:repeat(3,minmax(0,1fr))}
@media(max-width:1100px){.grid2,.grid3{grid-template-columns:minmax(0,1fr)}}
.controles{display:flex;gap:16px;flex-wrap:wrap;align-items:end;margin-top:16px}
.etq{font-size:12px;color:#5f6b76;margin:0 0 4px 2px}
.expl{margin:4px 4px 2px;padding-top:8px;border-top:1px solid #e3e7eb;color:#4a5662;font-size:13.5px;line-height:1.5}
.nota{margin-top:16px;color:#3a4651;font-size:14px;line-height:1.5;border-left:4px solid #3f5d7d}
.nota b{color:#3f5d7d}
.galeria{display:grid;grid-template-columns:repeat(auto-fill,minmax(520px,1fr));gap:16px;margin-top:16px}
.galeria .img-t{font-weight:600;margin-bottom:10px;color:#1f2933}
.galeria img{width:100%;border-radius:10px;background:#fff;border:1px solid #e3e7eb;display:block}
table.comp{width:100%;border-collapse:collapse}table.comp td{padding:8px 10px;border-bottom:1px solid #e3e7eb;font-size:14px;vertical-align:top}
table.comp td:first-child{color:#3f5d7d;font-weight:600;width:170px}
pre.log{background:#f1f3f5;border:1px solid #cdd3da;border-radius:10px;padding:12px;max-height:360px;overflow:auto;font-size:12px;color:#334155}
.Select-control{background:#ffffff!important;border-color:#b7c0c9!important}.Select-value-label,.Select-placeholder{color:#1f2933!important}
.Select-menu-outer{background:#ffffff!important;border-color:#b7c0c9!important}.Select-option{background:#ffffff!important;color:#1f2933!important}
.Select-option.is-focused{background:#e4e7eb!important}.Select-arrow{border-top-color:#5f6b76!important}
a{color:#3f5d7d}
</style></head><body>{%app_entry%}<footer>{%config%}{%scripts%}{%renderer%}</footer></body></html>"""

TAB = dict(backgroundColor=SURF, color=TXT2, border=f"1px solid {BORDE}", padding="12px 14px", fontWeight=500)
TAB_SEL = dict(backgroundColor=ACENTO, color="#ffffff", border=f"1px solid {ACENTO}", padding="12px 14px", fontWeight=700)

# Imágenes que generó el notebook (se muestran en la pestaña Galería)
IMG_DIR = os.path.join(DATA, "imagenes")
IMGS = sorted(f for f in os.listdir(IMG_DIR) if f.lower().endswith((".png", ".jpg", ".jpeg", ".webp"))) if os.path.isdir(IMG_DIR) else []
TITULOS = {"curva_aprendizaje": "Curva de aprendizaje y estabilización", "recompensa_y_error_td": "Recompensa y error TD",
           "ventaja_primer_turno_y_causas": "Ventaja del primer turno y causas del final",
           "evolucion_lanzamiento": "Evolución de la fuerza de lanzamiento", "mapas_politica": "Mapas de la política aprendida",
           "valores_V_y_lanzamiento": "Valores V(s) y valor del lanzamiento", "evolucion_politica_y_valores": "Evolución de la política y del valor",
           "progreso_por_etapas": "Progreso por etapas del entrenamiento", "partida_demo_curvas": "Partida de demostración: curvas",
           "partida_demo_cuadros": "Partida de demostración: cuadros", "aprendizaje_promedio_corridas": "Aprendizaje promedio de todas las corridas",
           "estabilizacion_y_progreso": "Estabilización y progreso", "evolucion_epsilon_alpha": "Evolución de ε y α"}


def titulo_img(f):
    num, _, nombre = os.path.splitext(f)[0].partition("_")
    return f"{num}. " + TITULOS.get(nombre, nombre.replace("_", " ").capitalize())


@app.server.route("/imagenes/<path:nombre>")
def servir_imagen(nombre):
    return send_from_directory(os.path.abspath(IMG_DIR), nombre)


def card(hijos, **estilo_):
    return html.Div(className="card", style=estilo_, children=hijos)


def grafico(id_, fig=None, texto=None):
    """Gráfico con una explicación corta debajo."""
    hijos = [dcc.Graph(id=id_, figure=fig if fig is not None else go.Figure(), config={"displaylogo": False})]
    if texto:
        hijos.append(html.Div(texto, className="expl"))
    return card(hijos)


def grid(hijos, cols=2):
    return html.Div(className=f"grid{cols}", children=hijos)


def nota(*contenido):
    return html.Div(className="card nota", children=list(contenido))


def dd(id_, opciones, valor, ancho="190px"):
    return dcc.Dropdown(id=id_, options=opciones, value=valor, clearable=False, style={"width": ancho})


def etiqueta(txt):
    return html.Div(txt, className="etq")


def kpi(titulo, valor, sub, color=TXT):
    return html.Div(className="card kpi", style={"borderLeft": f"4px solid {color}"},
                    children=[html.H4(titulo), html.Div(valor, className="v", style={"color": color}), html.Div(sub, className="s")])


def kpis():
    ind, tarjetas = indicadores(), [kpi("Corridas independientes", f"{N_CORR}", f"{CFG['episodios']:,} episodios cada una".replace(",", " "), ACENTO)]
    for a in ALGS:
        i = ind[a]
        tarjetas.append(kpi(f"{NOM[a]} · victorias vs azar", f"{i['wr']:.0%}", f"± {i['wr_sd']:.1%} entre corridas", COL[a]))
        est = "no se estabilizó" if np.isnan(i["est"]) else f"ep. {i['est']:.0f} ± {0 if np.isnan(i['est_sd']) else i['est_sd']:.0f}"
        tarjetas.append(kpi(f"{NOM[a]} · estabilización", est, f"{i['ok']} de {i['n']} corridas · ~{0 if np.isnan(i['t']) else i['t']:.0f} s", COL[a]))
    return tarjetas


alg_opts = [{"label": NOM[a], "value": a} for a in ALGS]
etapas_snap = sorted({int(k.split("_")[1]) for k in SNAPS[ALGS[0]]}) if SNAPS else []
etapas_tray = sorted(TRAY["etapa"].unique()) if len(TRAY) else []
n_part = int(TRAY["partida"].max()) if len(TRAY) else 1

# ---------------------------------------------------------------- textos cortos debajo de cada gráfico
def txt_res1():
    ind = indicadores()
    partes = " y ".join(f"{NOM[a]} llega a {ind[a]['wr']:.0%}" for a in ALGS)
    return ("Porcentaje de partidas que gana el agente contra un rival que juega al azar. En promedio " + partes +
            ". La línea punteada es el 50 %, que sería jugar igual que el azar.")


EXP = dict(
    res2="Muestra si gana más el jugador A (el que mueve primero) o el B. Si las barras están parejas, mover primero no da ventaja.",
    res3="Cómo terminan las partidas: muerte es que el trompo deja de girar, fuera es que sale del círculo, tiempo es que se acabaron los turnos "
         "y gana el que gira más fuerte, y doble pérdida es que pierden los dos a la vez.",
    wr="Victorias contra el azar durante el entrenamiento. Al inicio ronda el 50 % porque el agente casi no sabe nada; si la línea sube, está aprendiendo. "
       "La banda es la variación entre corridas.",
    cambio="Porcentaje de estados en los que cambió la mejor acción entre una revisión y la siguiente. Cuando baja del umbral, la política ya casi no cambia "
           "y se considera estabilizada.",
    rec="Recompensa promedio por partida de cada jugador (la línea punteada es B). Si sube, el jugador está ganando más o aguantando más tiempo girando.",
    td="Error TD: qué tanto se equivoca el agente al calcular el valor de sus jugadas. Mientras más baja, más se parecen sus cálculos a lo que pasa en el juego.",
    lado="Victorias de A y de B mientras entrenan entre ellos. Si las dos líneas se acercan, ninguno de los lados tiene ventaja.",
    lanz="Qué fuerza de lanzamiento elige cada jugador a lo largo del entrenamiento. Se nota cuál termina usando casi siempre.",
    eps="ε es la probabilidad de probar una acción al azar. Baja con los episodios: al inicio explora y al final casi siempre usa lo que aprendió.",
    alpha="α es cuánto se corrige la tabla Q en cada actualización. Baja con el tiempo para que los valores se estabilicen.",
    estab="Episodio en el que se estabiliza la política en cada corrida (un punto por corrida). Si los puntos están juntos, el algoritmo estabiliza más o menos igual siempre.",
    pol="Mejor acción para cada combinación de giro propio (filas) y giro del rival (columnas), con las posiciones y la distancia elegidas arriba. "
        "Las celdas vacías son estados que casi no se vivieron.",
    val="Qué tan bueno es cada estado para el agente: mientras más oscuro, más cerca de ganar.",
    lanzq="Cuánto valora el agente cada fuerza de lanzamiento al empezar. La barra más alta es la que elegiría.",
    evo="Cómo fue cambiando la política (arriba) y el valor de los estados (abajo) desde el episodio 0 hasta el final. Al principio está desordenado y después se va armando un patrón.",
    anim="Partida de A (rojo) contra B (turquesa). La lana solo se ve al lanzar el trompo y cuando un jugador la jala para moverlo; el resto del tiempo "
         "el trompo gira suelto. La estrella blanca marca un choque y, cuando a un trompo le queda poco giro, se tambalea.",
    curvas="Giro de cada trompo, distancia al centro y distancia entre los dos. Las líneas verticales son choques: después de uno, el giro del trompo golpeado baja de golpe.",
    cuadros="Seis momentos de la misma partida sobre el círculo. La línea aparece solo en el turno en que un jugador jala la lana.")
EXP_ETAPA = dict(
    wr_vs_B_final="Cada punto es el agente A como estaba en ese episodio, jugando contra el B ya entrenado. Si la línea sube, A va mejorando.",
    wr_vs_azar="El mismo agente A contra un rival que elige al azar. En el episodio 0 está cerca del 50 %.",
    wr_vs_pasivo="Contra un rival que lanza fuerte y después solo espera. Sirve para ver si el agente aprendió a atacar.",
    wr_vs_atacante="Contra un rival que ataca siempre. Sirve para ver si el agente aprendió a defenderse.")

DESC_IMG = {
    "curva_aprendizaje": "Victorias contra el azar durante el entrenamiento y el momento en que la política se estabiliza.",
    "recompensa_y_error_td": "Recompensa promedio por partida y error TD. La recompensa sube y el error baja a medida que aprende.",
    "ventaja_primer_turno_y_causas": "Si mover primero da ventaja y de qué forma terminan las partidas.",
    "evolucion_lanzamiento": "Qué tan seguido se elige cada fuerza de lanzamiento durante el entrenamiento.",
    "mapas_politica": "Mejor acción del agente según el giro propio y el del rival, en distintas posiciones.",
    "valores_V_y_lanzamiento": "Qué tan bueno es cada estado para el agente y cuánto vale cada lanzamiento inicial.",
    "evolucion_politica_y_valores": "Cómo cambian la política y el valor de los estados desde el inicio hasta el final.",
    "progreso_por_etapas": "Cómo juega el agente en distintos momentos del entrenamiento contra varios rivales.",
    "partida_demo_curvas": "Giro, distancia al centro y distancia entre trompos en una partida de ejemplo.",
    "partida_demo_cuadros": "Seis momentos de la partida de ejemplo sobre el círculo.",
    "aprendizaje_promedio_corridas": "Promedio de todas las corridas independientes, con su variación.",
    "estabilizacion_y_progreso": "En qué episodio se estabiliza cada algoritmo y cómo mejora por etapas.",
    "evolucion_epsilon_alpha": "Cómo bajan la exploración (ε) y la tasa de aprendizaje (α) con los episodios."}

# ---------------------------------------------------------------- pestañas
tab_resumen = html.Div([
    html.Div(kpis(), className="kpis"),
    grid([grafico("g-res1", fig_res_wr(), txt_res1()), grafico("g-res2", fig_res_ganador(), EXP["res2"]),
          grafico("g-res3", fig_res_causas(), EXP["res3"])], 3),
    card([html.H3("Los 7 componentes del problema", style={"marginTop": 0}),
          html.Table(className="comp", children=[html.Tr([html.Td(a), html.Td(b)]) for a, b in COMPONENTES])], marginTop="16px"),
])
tab_aprendizaje = html.Div([
    grid([grafico("g-wr", fig_curva_wr(), EXP["wr"]), grafico("g-cambio", fig_curva_cambio(), EXP["cambio"])]),
    grid([grafico("g-rec", fig_recompensa(), EXP["rec"]), grafico("g-td", fig_td(), EXP["td"])]),
    grid([grafico("g-lado", fig_lado_gana(), EXP["lado"]), grafico("g-lanz", fig_lanzamiento_evo(), EXP["lanz"])]),
    grid([grafico("g-eps", fig_epsilon(), EXP["eps"]), grafico("g-alpha", fig_alpha(), EXP["alpha"])]),
])
tab_etapas = html.Div([
    html.Div(style={"height": "16px"}),
    grid([grafico(f"g-et{k}", fig_etapa(c, t), EXP_ETAPA[c]) for k, (c, t) in enumerate(campos_etapa())] +
         [grafico("g-estab", fig_estab(), EXP["estab"])]),
])
tab_politica = html.Div([
    card([html.Div([etiqueta("Algoritmo"), dd("p-alg", alg_opts, ALGS[0])]),
          html.Div([etiqueta("Etapa del entrenamiento"), dd("p-etapa", [{"label": f"episodio {e}", "value": e} for e in etapas_snap],
                                                            etapas_snap[-1] if etapas_snap else 0)]),
          html.Div([etiqueta("Jugador"), dd("p-jug", [{"label": "A", "value": "A"}, {"label": "B", "value": "B"}], "A", "110px")]),
          html.Div([etiqueta("Mi posición"), dd("p-rj", [{"label": POS[k], "value": k} for k in POS], 0)]),
          html.Div([etiqueta("Posición del rival"), dd("p-rr", [{"label": POS[k], "value": k} for k in POS], 1)]),
          html.Div([etiqueta("Distancia entre trompos"), dd("p-di", [{"label": DIST[k], "value": k} for k in DIST], 2)])],
         display="flex", gap="16px", flexWrap="wrap", marginTop="16px"),
    grid([grafico("p-pol", texto=EXP["pol"]), grafico("p-val", texto=EXP["val"]), grafico("p-lanz", texto=EXP["lanzq"])], 3),
    html.Div(style={"marginTop": "16px"}, children=[grafico("p-evo", texto=EXP["evo"])]),
])
tab_anim = html.Div([
    card([html.Div([etiqueta("Algoritmo"), dd("a-alg", alg_opts, ALGS[0])]),
          html.Div([etiqueta("Etapa del agente A"), dd("a-etapa", [{"label": f"episodio {e}", "value": int(e)} for e in etapas_tray],
                                                        int(etapas_tray[-1]) if etapas_tray else 0)]),
          html.Div([etiqueta("Partida"), dd("a-part", [{"label": f"partida {i}", "value": i} for i in range(1, n_part + 1)], 1, "150px")]),
          html.Div("El jugador A usa lo aprendido hasta la etapa elegida y juega contra el B ya entrenado.",
                   style={"color": TXT2, "fontSize": "13px", "maxWidth": "420px"})],
         display="flex", gap="16px", flexWrap="wrap", alignItems="end", marginTop="16px"),
    html.Div(style={"marginTop": "16px"}, children=[grafico("a-fig", texto=EXP["anim"])]),
    html.Div(style={"marginTop": "16px"}, children=[grafico("a-curvas", texto=EXP["curvas"])]),
    html.Div(style={"marginTop": "16px"}, children=[grafico("a-cuadros", texto=EXP["cuadros"])]),
])


def galeria():
    if not IMGS:
        return nota("No se encontró la carpeta ", html.B("imagenes/"), " dentro de los resultados. Se crea al ejecutar el notebook.")
    tarjetas = []
    for f in IMGS:
        clave = os.path.splitext(f)[0].partition("_")[2]
        tarjetas.append(html.Div(className="card", children=[
            html.Div(titulo_img(f), className="img-t"),
            html.A(href=f"/imagenes/{f}", target="_blank", children=html.Img(src=f"/imagenes/{f}")),
            html.Div(DESC_IMG.get(clave, ""), className="expl") if DESC_IMG.get(clave) else None]))
    return html.Div([html.H3("Galería de imágenes", style={"margin": "28px 0 0"}),
                     html.Div(f"{len(IMGS)} imágenes generadas por el notebook. Al hacer clic en una se abre en tamaño completo.",
                              style={"color": TXT2, "fontSize": "13px", "marginTop": "4px"}),
                     html.Div(className="galeria", children=tarjetas)])


tab_bitacora = html.Div([
    card([dcc.Markdown(TEORIA)], marginTop="16px"),
    card([html.H3("Configuración de la corrida", style={"marginTop": 0}),
          html.Table(className="comp", children=[html.Tr([html.Td(k), html.Td(str(v))]) for k, v in CFG.items()])], marginTop="16px"),
    card([html.H3("Bitácora automática (últimas 80 líneas)", style={"marginTop": 0}),
          html.Div(f"Carpeta de datos: {os.path.abspath(DATA)}", style={"color": TXT2, "fontSize": "12px", "marginBottom": "8px"}),
          html.Pre("\n".join(LOG[-80:]), className="log")], marginTop="16px"),
    galeria(),
])


def chip(txt, valor):
    return html.Div(className="chip", children=[txt + " ", html.B(valor)])


app.layout = html.Div(style={"maxWidth": "1500px", "margin": "0 auto", "padding": "22px"}, children=[
    html.Div(className="hero", children=[
        html.Div([html.H1("Juego: trompo"),
                  html.Div("Aprendizaje por refuerzo (Q-Learning y SARSA) en un juego boliviano de la infancia", className="sub")]),
        html.Div(className="chips", children=[chip("Corridas", str(N_CORR)), chip("Episodios", f"{CFG['episodios']:,}".replace(",", " ")),
                                              chip("Imágenes", str(len(IMGS))), chip("Config", str(CFG.get("config_id", "-")))])]),
    dcc.Tabs(value="t1", colors=dict(border=BORDE, primary=ACENTO, background=SURF), children=[
        dcc.Tab(label="Resumen", value="t1", children=tab_resumen, style=TAB, selected_style=TAB_SEL),
        dcc.Tab(label="Aprendizaje", value="t2", children=tab_aprendizaje, style=TAB, selected_style=TAB_SEL),
        dcc.Tab(label="Progreso por etapas", value="t3", children=tab_etapas, style=TAB, selected_style=TAB_SEL),
        dcc.Tab(label="Política y valores", value="t4", children=tab_politica, style=TAB, selected_style=TAB_SEL),
        dcc.Tab(label="Partida animada", value="t5", children=tab_anim, style=TAB, selected_style=TAB_SEL),
        dcc.Tab(label="Teoría, bitácora y galería", value="t6", children=tab_bitacora, style=TAB, selected_style=TAB_SEL)])])


@app.callback(Output("p-pol", "figure"), Output("p-val", "figure"), Output("p-lanz", "figure"), Output("p-evo", "figure"),
              Input("p-alg", "value"), Input("p-etapa", "value"), Input("p-jug", "value"), Input("p-rj", "value"), Input("p-rr", "value"),
              Input("p-di", "value"))
def cb_politica(alg, etapa, jug, rj, rr, di):
    Q = SNAPS[alg][f"{jug}_{etapa}"]
    f1, f2 = mapas_politica(Q, rj, rr, di)
    return f1, f2, fig_lanzamiento(Q, jug), fig_evolucion_politica(alg, jug, rj, rr, di)


@app.callback(Output("a-fig", "figure"), Output("a-curvas", "figure"), Output("a-cuadros", "figure"),
              Input("a-alg", "value"), Input("a-etapa", "value"), Input("a-part", "value"))
def cb_animacion(alg, etapa, partida):
    d = TRAY[(TRAY["algoritmo"] == alg) & (TRAY["etapa"] == etapa) & (TRAY["partida"] == partida)]
    return figura_animada(d, CFG["radio"]), fig_curvas_partida(d, CFG["radio"]), fig_cuadros(d, CFG["radio"])


server = app.server                                 # lo usa el servidor web (gunicorn) cuando se publica en línea

if __name__ == "__main__":
    en_linea = "PORT" in os.environ                 # los servicios de hosting definen PORT
    app.run(debug=False, host="0.0.0.0" if en_linea else "127.0.0.1", port=int(os.environ.get("PORT", 8050)))
