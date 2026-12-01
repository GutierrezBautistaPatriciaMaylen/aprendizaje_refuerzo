# %%
# Instalación e importaciones
# (En Colab ya vienen numpy, pandas, matplotlib y seaborn; si falta algo: !pip install numpy pandas matplotlib seaborn)
import os, json, time, random, logging, hashlib
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Circle, Patch
from matplotlib.colors import ListedColormap

sns.set_theme(style="whitegrid")

# %%
# Configuración del proyecto y carpeta de la corrida
CONFIG = dict(
    gamma=0.95,                # factor de descuento (visión a largo plazo)
    semilla=42,                # la corrida k usa la semilla semilla + k - 1
    n_corridas=10,             # corridas independientes (réplicas), cada una empieza de cero
    episodios=10000,           # partidas de entrenamiento por algoritmo y por corrida
    alpha_inicio=0.2, alpha_min=0.005, alpha_decay=0.9998,   # tasa de aprendizaje decreciente
    eps_inicio=1.0, eps_min=0.05, eps_decay=0.9996,         # exploración epsilon-greedy
    eval_cada=250,             # cada cuántos episodios se evalúa (checkpoint)
    eval_partidas=300,         # partidas de evaluación contra rival aleatorio
    etapas=[0, 100, 500, 1500, 4000, 10000],   # episodios en los que se guarda una copia del agente
    etapa_partidas=300,        # partidas para medir cada etapa
    demo_partidas=8,           # partidas animables por etapa (corrida 1)
    umbral_estab=0.10,         # cambio de política (<10%) para considerar estabilización
    checkpoints_estab=3,       # checkpoints consecutivos bajo el umbral
    p_liga=0.2,                # fracción de partidas de entrenamiento contra rivales fijos (azar, pasivo, atacante) en vez de self-play
    # Parámetros físicos del juego (modelo 2D: cuerpos circulares que chocan; ver FISICA en el entorno)
    max_ticks=40, radio=3.0, radio_cuerpo=0.45, omega_ref=100.0, omega_min=15.0, friccion=0.96,
)
# Identificador de la configuración: sirve para no mezclar corridas con parámetros distintos
_base = {k: v for k, v in CONFIG.items() if k not in ("n_corridas",)}
CONFIG["config_id"] = hashlib.md5(json.dumps(_base, sort_keys=True).encode()).hexdigest()[:8]

# Cada ejecución guarda TODO en su propia carpeta (bitácora, imágenes, CSV, tablas Q)
RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S")
RUN_DIR = f"resultados/corrida_{RUN_ID}"
IMG_DIR = os.path.join(RUN_DIR, "imagenes")
os.makedirs(IMG_DIR, exist_ok=True)

random.seed(CONFIG["semilla"])
np.random.seed(CONFIG["semilla"])
with open(os.path.join(RUN_DIR, "config.json"), "w", encoding="utf-8") as f:
    json.dump(CONFIG, f, indent=2)
print("Carpeta de la ejecución:", RUN_DIR, "| config_id:", CONFIG["config_id"])

# %%
# Bitácora automática: registro de eventos y guardado numerado de figuras
logger = logging.getLogger("trompo")
logger.handlers.clear()
logger.setLevel(logging.INFO)
_fmt = logging.Formatter("%(asctime)s | %(message)s", "%Y-%m-%d %H:%M:%S")
for _h in (logging.FileHandler(os.path.join(RUN_DIR, "bitacora.log"), encoding="utf-8"),
           logging.StreamHandler()):
    _h.setFormatter(_fmt)
    logger.addHandler(_h)

_contador_img = {"n": 0}

def guardar_figura(fig, nombre):
    """Guarda la figura con número correlativo y lo anota en la bitácora."""
    _contador_img["n"] += 1
    ruta = os.path.join(IMG_DIR, f"{_contador_img['n']:02d}_{nombre}.png")
    fig.savefig(ruta, dpi=150, bbox_inches="tight")
    logger.info(f"Figura guardada: {ruta}")

logger.info(f"Inicio de ejecución {RUN_ID} con configuración: {CONFIG}")

# %%
# Entorno del juego del trompo (MDP de dos jugadores por turnos, con geometría 2D, lana y choques entre cuerpos)
ACCIONES = ["LANZ_SUAVE", "LANZ_MEDIO", "LANZ_FUERTE", "ESPERAR", "JALAR_LANA", "ATAQUE_SUAVE", "ATAQUE_FUERTE"]
N_ACCIONES = len(ACCIONES)
N_ESTADOS = 4 * 4 * 3 * 3 * 3 + 1   # (giro propio, giro rival, dist. propia al centro, dist. rival al centro, dist. entre trompos) + lanzamiento
S_LANZAMIENTO = N_ESTADOS - 1

class TrompoEnv:
    # acción de lanzamiento -> (giro inicial, error de puntería al tirar la lana)
    LANZ = {0: (60.0, 0.30), 1: (80.0, 0.45), 2: (100.0, 0.80)}
    # parámetros de la física 2D (se pueden ajustar para cambiar el "carácter" del juego)
    FISICA = dict(rebote=1.6, perd_atac=(0.04, 0.10), perd_recibe=(0.05, 0.45), deriva=(0.015, 0.25),
                  suave=(0.6, 0.20, 0.04), fuerte=(1.4, 0.12, 0.06), lana=(0.5, 0.4, 0.985))

    def __init__(self, cfg, rng):
        self.cfg, self.rng = cfg, rng
        self.reset()

    def reset(self):
        self.tick, self.turno, self.fase = 0, 0, "lanzamiento"
        self.omega = [0.0, 0.0]
        self.p = np.zeros((2, 2))        # posición (x, y) de cada trompo dentro del círculo
        self.v = np.zeros((2, 2))        # velocidad de cada trompo
        self.impacto = 0.0               # intensidad (0 a 1) del último choque
        self.choques = 0                 # cantidad de choques en la partida

    def acciones_validas(self):
        return [0, 1, 2] if self.fase == "lanzamiento" else [3, 4, 5, 6]

    def lanzar(self, a0, a1):
        """Cada jugador tira su trompo con la lana desde su lado: más fuerza = más giro pero menos puntería."""
        base = self.cfg["radio"] * 0.55
        for j, a in enumerate((a0, a1)):
            w, error = self.LANZ[a]
            self.omega[j] = w * (1 + self.rng.normal(0, 0.03))
            self.p[j] = np.array([-base if j == 0 else base, 0.0]) + self.rng.normal(0, error, size=2)
        self.fase, self.turno = "juego", 0

    def _choque(self):
        """Choque entre los dos cuerpos circulares: se separan, rebotan y pierden giro (más el que recibe el golpe)."""
        F = self.FISICA
        lim = 2 * self.cfg["radio_cuerpo"]
        d = self.p[1] - self.p[0]
        dist = float(np.hypot(d[0], d[1]))
        if dist >= lim:
            return                                                          # los cuerpos no se tocan
        n = d / dist if dist > 1e-6 else np.array([1.0, 0.0])
        m0, m1 = 0.5 + self.omega[0] / 100, 0.5 + self.omega[1] / 100     # el que gira más resiste más (inercia giroscópica)
        sol = lim - dist                                                    # se separan según su masa: nunca quedan superpuestos
        self.p[0] -= n * sol * m1 / (m0 + m1)
        self.p[1] += n * sol * m0 / (m0 + m1)
        s0, s1 = float(np.dot(self.v[0], n)), float(-np.dot(self.v[1], n))  # velocidad de acercamiento de cada uno
        vn = s0 + s1
        if vn > 0:                                                          # choque nuevo (se estaban acercando)
            J = F["rebote"] * vn / (1 / m0 + 1 / m1)                        # impulso del rebote
            self.v[0] -= J / m0 * n
            self.v[1] += J / m1 * n
            I = min(vn, 1.5) / 1.5                                          # intensidad del choque (0 roce, 1 golpe fuerte)
            atac = 0 if s0 >= s1 else 1
            self.omega[atac] *= 1 - (F["perd_atac"][0] + F["perd_atac"][1] * I)
            self.omega[1 - atac] *= 1 - (F["perd_recibe"][0] + F["perd_recibe"][1] * I)
            self.impacto = max(self.impacto, I)
            self.choques += 1

    def _tick(self):
        """Paso del tiempo: fricción, deriva (más inestable mientras menos gira), movimiento y choque."""
        c, F = self.cfg, self.FISICA
        for j in (0, 1):
            self.omega[j] *= c["friccion"] * (1 + self.rng.normal(0, 0.005))
            inestab = float(np.clip(1 - self.omega[j] / c["omega_ref"], 0, 1))
            self.p[j] = self.p[j] + self.v[j] + self.rng.normal(0, F["deriva"][0] + F["deriva"][1] * inestab ** 3, size=2)
        self._choque()
        self.v *= 0.6                                                       # la velocidad se amortigua

    def paso(self, j, a):
        c, F, rv = self.cfg, self.FISICA, 1 - j
        rew = [0.0, 0.0]
        self.impacto = 0.0
        if a == 4:                                  # JALAR_LANA: el jugador envuelve el trompo con la lana y lo corre un poco (esquiva o se acomoda); luego retira la lana
            self.p[j] = self.p[j] * F["lana"][0]
            self.v[j] = self.v[j] * F["lana"][1]
            self.omega[j] *= F["lana"][2]
        elif a in (5, 6):                           # ATAQUE: el trompo se lanza hacia el rival
            u, jitter, costo = F["fuerte"] if a == 6 else F["suave"]
            inestab = 1 - float(np.clip(self.omega[j] / c["omega_ref"], 0, 1))
            d = self.p[rv] - self.p[j]
            ang = np.arctan2(d[1], d[0]) + self.rng.normal(0, jitter * (1 + inestab))   # un trompo inestable apunta peor
            self.v[j] = self.v[j] + u * np.array([np.cos(ang), np.sin(ang)])
            self.omega[j] *= (1 - costo)
        self._tick()
        self.tick += 1
        self.turno = rv

        dist_c = [float(np.hypot(self.p[k][0], self.p[k][1])) for k in (0, 1)]
        perdio = [dist_c[k] > c["radio"] or self.omega[k] < c["omega_min"] for k in (0, 1)]
        if not perdio[j]:
            rew[j] += 1.0                           # sigue girando dentro del círculo
        causa = {k: ("fuera" if dist_c[k] > c["radio"] else "muerte") for k in (0, 1)}

        if perdio[0] and perdio[1]:
            return True, -1, "doble_perdida", rew
        if perdio[0] or perdio[1]:
            perd = 0 if perdio[0] else 1
            rew[perd] -= 100; rew[1 - perd] += 100
            return True, 1 - perd, causa[perd], rew
        if self.tick >= c["max_ticks"]:             # tiempo agotado: gana el que gira más fuerte
            gan = 0 if self.omega[0] > self.omega[1] else 1
            rew[gan] += 50; rew[1 - gan] -= 50
            return True, gan, "tiempo", rew
        return False, None, None, rew

    def obs(self, j):
        """Estado discretizado visto por el jugador j."""
        if self.fase == "lanzamiento":
            return S_LANZAMIENTO
        c, rv = self.cfg, 1 - j
        e_w = [0.3, 0.55, 0.8]                      # cortes de giro (fracción de omega_ref)
        e_r = [c["radio"] * 0.4, c["radio"] * 0.75] # centro / medio / borde
        e_d = [1.4, 2.6]                            # cerca / medio / lejos entre trompos
        ow = int(np.digitize(self.omega[j] / c["omega_ref"], e_w))
        orv = int(np.digitize(self.omega[rv] / c["omega_ref"], e_w))
        rj = int(np.digitize(np.hypot(*self.p[j]), e_r))
        rr = int(np.digitize(np.hypot(*self.p[rv]), e_r))
        di = int(np.digitize(np.hypot(*(self.p[0] - self.p[1])), e_d))
        return (((ow * 4 + orv) * 3 + rj) * 3 + rr) * 3 + di

# %%
# Agentes: Q-Learning, SARSA y rival aleatorio
class Agente:
    def __init__(self, nombre, cfg, algoritmo, rng):
        self.nombre, self.cfg, self.algoritmo, self.rng = nombre, cfg, algoritmo, rng
        self.Q = np.zeros((N_ESTADOS, N_ACCIONES))     # tabla Q: valor de cada acción en cada estado
        self.N = np.zeros(N_ESTADOS, dtype=int)        # visitas por estado
        self.eps = cfg["eps_inicio"]
        self.alpha = cfg["alpha_inicio"]
        self.td_suma, self.td_n = 0.0, 0               # para seguir el error TD medio

    def elegir(self, s, validas, explorar=True):
        """Política epsilon-greedy (si explorar=False, es codiciosa)."""
        if explorar:
            self.N[s] += 1
            if self.rng.random() < self.eps:
                return int(self.rng.choice(validas))
        q = self.Q[s, validas]
        mejores = np.flatnonzero(q == q.max())          # desempate aleatorio entre las mejores
        return int(validas[self.rng.choice(mejores)])

    def actualizar(self, s, a, r, s2, a2, terminal):
        """Actualización de diferencia temporal basada en la ecuación de Bellman."""
        if terminal:
            objetivo = r
        elif self.algoritmo == "qlearning":
            objetivo = r + self.cfg["gamma"] * self.Q[s2, 3:7].max()    # off-policy: mejor acción siguiente
        else:
            objetivo = r + self.cfg["gamma"] * self.Q[s2, a2]           # on-policy (SARSA): acción realmente elegida
        td = objetivo - self.Q[s, a]                                    # error de predicción (error TD)
        self.Q[s, a] += self.alpha * td
        self.td_suma += abs(td); self.td_n += 1

    def td_medio(self):
        m = self.td_suma / max(self.td_n, 1)
        self.td_suma, self.td_n = 0.0, 0
        return m

    def politica(self):
        """Acción codiciosa por estado (lanzamiento al final)."""
        pol = np.argmax(self.Q[:, 3:7], axis=1) + 3
        pol[S_LANZAMIENTO] = np.argmax(self.Q[S_LANZAMIENTO, 0:3])
        return pol

class AgenteAleatorio:
    def __init__(self, rng): self.rng = rng
    def elegir(self, s, validas, explorar=True): return int(self.rng.choice(validas))
    def actualizar(self, *args): pass

class AgentePasivo:
    """Rival de comparación: lanza fuerte y después solo espera (nunca ataca ni jala la lana)."""
    def __init__(self, rng): self.rng = rng
    def elegir(self, s, validas, explorar=True): return 2 if 2 in validas else 3
    def actualizar(self, *args): pass

class AgenteAtacante:
    """Rival de comparación: lanza fuerte y ataca suave en todos sus turnos (estrategia fija muy agresiva)."""
    def __init__(self, rng): self.rng = rng
    def elegir(self, s, validas, explorar=True): return 2 if 2 in validas else 5
    def actualizar(self, *args): pass

def agente_desde_Q(Q, nombre, algoritmo, cfg, rng):
    """Reconstruye un agente (solo para jugar, sin explorar) a partir de una tabla Q guardada."""
    ag = Agente(nombre, cfg, algoritmo, rng)
    ag.Q, ag.eps = Q.copy(), 0.0
    return ag

# %%
# Función que juega una partida completa (entrenando o solo evaluando)
def jugar_partida(env, ags, entrenar=True, traza=False):
    env.reset()
    s0 = [env.obs(0), env.obs(1)]
    a0 = [ags[j].elegir(s0[j], env.acciones_validas(), explorar=entrenar) for j in (0, 1)]
    env.lanzar(a0[0], a0[1])
    pend = [(s0[j], a0[j]) for j in (0, 1)]        # (estado, acción) a la espera de su siguiente estado
    acum, total = [0.0, 0.0], [0.0, 0.0]
    hist = [dict(tick=0, omega=list(env.omega), pos=env.p.tolist(), impacto=0.0, jug=None, acc=None)] if traza else None

    while True:
        j = env.turno
        s = env.obs(j)
        a = ags[j].elegir(s, env.acciones_validas(), explorar=entrenar)
        if entrenar:                                # cierra la transición anterior de este jugador
            ags[j].actualizar(pend[j][0], pend[j][1], acum[j], s, a, False)
            acum[j] = 0.0
        pend[j] = (s, a)
        done, ganador, causa, rew = env.paso(j, a)
        for k in (0, 1):
            acum[k] += rew[k]; total[k] += rew[k]
        if traza:
            hist.append(dict(tick=env.tick, omega=list(env.omega), pos=env.p.tolist(), impacto=env.impacto, jug=j, acc=a))
        if done:
            if entrenar:
                for k in (0, 1):
                    ags[k].actualizar(pend[k][0], pend[k][1], acum[k], None, None, True)
            break
    return dict(ganador=ganador, causa=causa, ticks=env.tick, rec=total, lanz=tuple(a0), traza=hist, choques=env.choques)

def evaluar(ag, slot, cfg, rng, n):
    """Tasa de victorias del agente (greedy) contra un rival aleatorio."""
    env, azar, vict = TrompoEnv(cfg, rng), AgenteAleatorio(rng), 0
    for _ in range(n):
        ags = [None, None]
        ags[slot], ags[1 - slot] = ag, azar
        vict += jugar_partida(env, ags, entrenar=False)["ganador"] == slot
    return vict / n

# %%
# Entrenamiento de una corrida completa (guarda copias del agente en las etapas definidas)
ETIQ = {0: "A", 1: "B", -1: "Empate"}

def entrenar(algoritmo, cfg, corrida_id=1):
    semilla = cfg["semilla"] + corrida_id - 1
    rng = np.random.default_rng(semilla)
    env = TrompoEnv(cfg, rng)
    ags = [Agente("A", cfg, algoritmo, rng), Agente("B", cfg, algoritmo, rng)]
    snaps = {}
    if 0 in cfg["etapas"]:
        snaps[0] = (ags[0].Q.copy(), ags[1].Q.copy())
    filas_ep, filas_ev, pol_prev = [], [], None
    t0 = time.time()
    logger.info(f"[corrida {corrida_id} | {algoritmo}] Inicio: {cfg['episodios']} episodios, semilla {semilla}")

    for ep in range(1, cfg["episodios"] + 1):
        # Entrenamiento por liga: parte de las partidas es contra rivales fijos, así el agente no solo
        # aprende a ganarle a otro agente que también está aprendiendo (blanco móvil)
        rival_nom = "self"
        if rng.random() < cfg["p_liga"]:
            k = int(rng.integers(2))                          # cuál de los dos aprende en esta partida
            rival_nom = ("azar", "pasivo", "atacante")[int(rng.integers(3))]
            rival = {"azar": AgenteAleatorio, "pasivo": AgentePasivo, "atacante": AgenteAtacante}[rival_nom](rng)
            par = [None, None]; par[k], par[1 - k] = ags[k], rival
            res = jugar_partida(env, par, entrenar=True)
        else:
            res = jugar_partida(env, ags, entrenar=True)
        for ag in ags:
            ag.eps = max(cfg["eps_min"], ag.eps * cfg["eps_decay"])
            ag.alpha = max(cfg["alpha_min"], ag.alpha * cfg["alpha_decay"])
        filas_ep.append(dict(corrida_id=corrida_id, episodio=ep, algoritmo=algoritmo, rival=rival_nom, choques=res["choques"], ganador=ETIQ[res["ganador"]],
                             causa=res["causa"], ticks=res["ticks"], rec_A=res["rec"][0], rec_B=res["rec"][1],
                             lanz_A=res["lanz"][0], lanz_B=res["lanz"][1], td_A=ags[0].td_medio(), td_B=ags[1].td_medio(),
                             epsilon=ags[0].eps, alpha=ags[0].alpha, tiempo_seg=time.time() - t0))
        if ep in cfg["etapas"]:
            snaps[ep] = (ags[0].Q.copy(), ags[1].Q.copy())

        if ep % cfg["eval_cada"] == 0:              # checkpoint
            wr_a = evaluar(ags[0], 0, cfg, rng, cfg["eval_partidas"])
            wr_b = evaluar(ags[1], 1, cfg, rng, cfg["eval_partidas"])
            pol = ags[0].politica()
            visit = ags[0].N[:S_LANZAMIENTO] >= 30
            cambio = 1.0 if pol_prev is None else float(np.mean(pol[:S_LANZAMIENTO][visit] != pol_prev[:S_LANZAMIENTO][visit]))
            pol_prev = pol.copy()
            filas_ev.append(dict(corrida_id=corrida_id, config_id=cfg["config_id"], semilla=semilla, algoritmo=algoritmo,
                                 episodio=ep, tiempo_seg=time.time() - t0, wr_A=wr_a, wr_B=wr_b,
                                 cambio_politica_A=cambio, epsilon=ags[0].eps, alpha=ags[0].alpha))
            if ep % (cfg["eval_cada"] * 8) == 0:
                logger.info(f"[corrida {corrida_id} | {algoritmo}] ep {ep}: win-rate vs azar A={wr_a:.2f} B={wr_b:.2f} | "
                            f"cambio de política={cambio:.3f} | {time.time()-t0:.1f}s")

    logger.info(f"[corrida {corrida_id} | {algoritmo}] Fin en {time.time()-t0:.1f}s")
    return dict(ags=ags, df_ep=pd.DataFrame(filas_ep), df_ev=pd.DataFrame(filas_ev), snaps=snaps)

# %%
# Funciones de estabilización, progreso por etapas y acumulación de corridas
def episodio_estabilizacion(df_ev, umbral, consecutivos):
    """Primer checkpoint desde el cual el cambio de política queda bajo el umbral varios checkpoints seguidos."""
    c = df_ev["cambio_politica_A"].values
    for i in range(len(c) - consecutivos + 1):
        if (c[i:i + consecutivos] < umbral).all():
            return df_ev.iloc[i]
    return None

def progreso_etapas(res, algoritmo, cfg, corrida_id, trayectorias=False):
    """Mide cómo jugaba el agente A en cada etapa contra el B final, el azar, un rival pasivo y un atacante fijo."""
    rng = np.random.default_rng(cfg["semilla"] + 1000 + corrida_id)
    env = TrompoEnv(cfg, rng)
    rivales = {"B_final": agente_desde_Q(res["snaps"][max(cfg["etapas"])][1], "B", algoritmo, cfg, rng),
               "azar": AgenteAleatorio(rng), "pasivo": AgentePasivo(rng), "atacante": AgenteAtacante(rng)}
    filas, tray = [], []
    for e in cfg["etapas"]:
        A = agente_desde_Q(res["snaps"][e][0], "A", algoritmo, cfg, rng)
        n, w = cfg["etapa_partidas"], {k: 0 for k in rivales}
        for _ in range(n):
            for k, rv in rivales.items():
                w[k] += jugar_partida(env, [A, rv], entrenar=False)["ganador"] == 0
        filas.append(dict(corrida_id=corrida_id, algoritmo=algoritmo, etapa=e, wr_vs_B_final=w["B_final"] / n,
                          wr_vs_azar=w["azar"] / n, wr_vs_pasivo=w["pasivo"] / n, wr_vs_atacante=w["atacante"] / n))
        if trayectorias:
            for p in range(1, cfg["demo_partidas"] + 1):
                r = jugar_partida(env, [A, rivales["B_final"]], entrenar=False, traza=True)
                for h in r["traza"]:
                    tray.append(dict(algoritmo=algoritmo, etapa=e, partida=p, tick=h["tick"],
                                     jugador_actuo=None if h["jug"] is None else "AB"[h["jug"]],
                                     accion=None if h["acc"] is None else ACCIONES[h["acc"]],
                                     lanz_A=ACCIONES[r["lanz"][0]], lanz_B=ACCIONES[r["lanz"][1]],
                                     omega_A=round(h["omega"][0], 3), omega_B=round(h["omega"][1], 3),
                                     x_A=round(h["pos"][0][0], 3), y_A=round(h["pos"][0][1], 3),
                                     x_B=round(h["pos"][1][0], 3), y_B=round(h["pos"][1][1], 3),
                                     dist_A=round(float(np.hypot(*h["pos"][0])), 3), dist_B=round(float(np.hypot(*h["pos"][1])), 3),
                                     impacto=round(h["impacto"], 3), ganador=ETIQ[r["ganador"]], causa=r["causa"]))
    return pd.DataFrame(filas), pd.DataFrame(tray)

ACUM = dict(chk=[], est=[], prog=[], tray=[])

def guardar_acumulados():
    """Escribe en disco los resultados de todas las corridas hechas hasta ahora."""
    pd.concat(ACUM["chk"], ignore_index=True).to_csv(os.path.join(RUN_DIR, "dashboard_checkpoints.csv"), index=False)
    pd.concat(ACUM["est"], ignore_index=True).to_csv(os.path.join(RUN_DIR, "dashboard_estabilizacion.csv"), index=False)
    pd.concat(ACUM["prog"], ignore_index=True).to_csv(os.path.join(RUN_DIR, "dashboard_progreso_etapas.csv"), index=False)
    if ACUM["tray"]:
        pd.concat(ACUM["tray"], ignore_index=True).to_csv(os.path.join(RUN_DIR, "trayectorias_etapas.csv"), index=False)

def registrar_corrida(alg, res, k):
    est = episodio_estabilizacion(res["df_ev"], CONFIG["umbral_estab"], CONFIG["checkpoints_estab"])
    ACUM["chk"].append(res["df_ev"])
    ACUM["est"].append(pd.DataFrame([dict(
        corrida_id=k, config_id=CONFIG["config_id"], algoritmo=alg,
        episodio_estab=np.nan if est is None else int(est["episodio"]),
        tiempo_estab_seg=np.nan if est is None else round(float(est["tiempo_seg"]), 2),
        tiempo_total_seg=round(float(res["df_ev"]["tiempo_seg"].iloc[-1]), 2))]))
    prog, tray = progreso_etapas(res, alg, CONFIG, k, trayectorias=(k == 1))
    ACUM["prog"].append(prog)
    if k == 1:
        ACUM["tray"].append(tray)
    e = ACUM["est"][-1].iloc[0]["episodio_estab"]
    logger.info(f"[corrida {k} | {alg}] estabilización: " + ("no alcanzada" if np.isnan(e) else f"episodio {int(e)}"))

# %%
# Corrida 1 con Q-Learning (la corrida de referencia, con todo el detalle)
RES = {}
RES["qlearning"] = entrenar("qlearning", CONFIG, 1)
registrar_corrida("qlearning", RES["qlearning"], 1)

# %%
# Corrida 1 con SARSA (para comparar con Q-Learning)
RES["sarsa"] = entrenar("sarsa", CONFIG, 1)
registrar_corrida("sarsa", RES["sarsa"], 1)
guardar_acumulados()

# %%
# Gráfica 1: curva de aprendizaje (victorias contra rival aleatorio) y estabilidad de la política
colores = {"qlearning": "#2ecc71", "sarsa": "#9b59b6"}
est1 = {a: r.iloc[0] for a, r in zip(("qlearning", "sarsa"), ACUM["est"])}
fig, ax = plt.subplots(1, 2, figsize=(15, 5))
for alg, r in RES.items():
    df_ev = r["df_ev"]
    ax[0].plot(df_ev["episodio"], (df_ev["wr_A"] + df_ev["wr_B"]) / 2, marker="o", ms=3, color=colores[alg], label=alg)
    ax[1].plot(df_ev["episodio"], df_ev["cambio_politica_A"] * 100, marker="o", ms=3, color=colores[alg], label=alg)
    if not np.isnan(est1[alg]["episodio_estab"]):
        for a_ in ax:
            a_.axvline(est1[alg]["episodio_estab"], color=colores[alg], ls="--", alpha=0.6)
ax[0].axhline(0.5, color="gray", ls=":", label="nivel aleatorio")
ax[0].set(title="Aprendizaje: victorias contra un rival aleatorio (corrida 1)", xlabel="Episodio", ylabel="Tasa de victorias")
ax[1].axhline(CONFIG["umbral_estab"] * 100, color="red", ls=":", label="umbral de estabilización")
ax[1].set(title="Estabilización: % de estados cuya mejor acción cambió", xlabel="Episodio", ylabel="Cambio de política (%)")
ax[0].legend(); ax[1].legend()
plt.tight_layout(); guardar_figura(fig, "curva_aprendizaje"); plt.show()

# %%
# Gráfica 2: recompensa por episodio y error TD (Q-Learning, corrida 1)
df_ep = RES["qlearning"]["df_ep"]
fig, ax = plt.subplots(1, 2, figsize=(15, 5))
for col, color in (("rec_A", "#e74c3c"), ("rec_B", "#3498db")):
    ax[0].plot(df_ep["episodio"], df_ep[col].rolling(200, min_periods=1).mean(), color=color, label=f"Jugador {col[-1]}")
ax[0].axhline(0, color="gray", ls=":")
ax[0].set(title="Recompensa promedio por episodio (media móvil de 200)", xlabel="Episodio", ylabel="Recompensa")
ax[0].legend()
for col, color in (("td_A", "#e74c3c"), ("td_B", "#3498db")):
    ax[1].plot(df_ep["episodio"], df_ep[col].rolling(200, min_periods=1).mean(), color=color, label=f"Jugador {col[-1]}")
ax[1].set(title="Error TD medio |R + γ·máx Q(s',a') − Q(s,a)| (media móvil de 200)", xlabel="Episodio", ylabel="Error TD absoluto")
ax[1].legend()
plt.tight_layout(); guardar_figura(fig, "recompensa_y_error_td"); plt.show()

# %%
# Gráfica 3: ¿qué lado gana? (ventaja del primer turno) y cómo terminan las partidas
fig, ax = plt.subplots(1, 2, figsize=(15, 5))
df_self = df_ep[df_ep["rival"] == "self"].reset_index(drop=True)      # solo partidas de self-play (A juega primero)
dummies = pd.get_dummies(df_self["ganador"]).astype(float)
for lado, color in (("A", "#e74c3c"), ("B", "#3498db"), ("Empate", "#95a5a6")):
    if lado in dummies:
        ax[0].plot(df_self["episodio"], dummies[lado].rolling(300, min_periods=1).mean(), color=color, label=lado)
ax[0].axhline(0.5, color="gray", ls=":")
ax[0].set(title="Proporción de victorias en self-play (A juega primero)", xlabel="Episodio", ylabel="Proporción (media móvil 300)")
ax[0].legend()
ult = df_self.tail(1000)
pd.crosstab(ult["ganador"], ult["causa"]).plot(kind="bar", stacked=True, ax=ax[1], colormap="Set2")
ax[1].set(title="Últimos 1000 episodios: ganador y causa del final", xlabel="Ganador", ylabel="Partidas")
ax[1].tick_params(axis="x", rotation=0)
plt.tight_layout(); guardar_figura(fig, "ventaja_primer_turno_y_causas"); plt.show()

# %%
# Gráfica 4: evolución de la fuerza de lanzamiento elegida
fig, ax = plt.subplots(1, 2, figsize=(15, 4.5))
nombres = ["Suave", "Medio", "Fuerte"]
for a_, col, titulo in zip(ax, ("lanz_A", "lanz_B"), ("Jugador A", "Jugador B")):
    prop = pd.get_dummies(df_ep[col]).astype(float).rolling(300, min_periods=1).mean()
    a_.stackplot(df_ep["episodio"], [prop.get(i, 0) for i in range(3)], labels=nombres, colors=["#95a5a6", "#f1c40f", "#e74c3c"])
    a_.set(title=f"Lanzamiento elegido - {titulo}", xlabel="Episodio", ylabel="Proporción", ylim=(0, 1))
ax[0].legend(loc="upper right")
plt.tight_layout(); guardar_figura(fig, "evolucion_lanzamiento"); plt.show()

# %%
# Gráfica 5: mapas de calor de la política aprendida (Q-Learning, jugador A)
ETIQ_W = ["<30%", "30-55", "55-80", ">80%"]

def idx_estado(ow, orv, rj, rr, di):
    return (((ow * 4 + orv) * 3 + rj) * 3 + rr) * 3 + di

def mapa_politica(ag, ax, rj, rr, di, titulo):
    M = np.full((4, 4), np.nan)
    for ow in range(4):
        for orv in range(4):
            s = idx_estado(ow, orv, rj, rr, di)
            if ag.N[s] >= 5:
                M[ow, orv] = np.argmax(ag.Q[s, 3:7])
    letras = np.array(["E", "L", "s", "F"])
    anot = np.where(np.isnan(M), "", letras[np.nan_to_num(M).astype(int)])
    cmap = ListedColormap(["#95a5a6", "#3498db", "#f1c40f", "#e74c3c"])
    sns.heatmap(M, ax=ax, cmap=cmap, vmin=-0.5, vmax=3.5, cbar=False, annot=anot, fmt="",
                linewidths=1, linecolor="white", xticklabels=ETIQ_W, yticklabels=ETIQ_W)
    ax.set(title=titulo, xlabel="Giro del rival", ylabel="Giro propio")

ag_A = RES["qlearning"]["ags"][0]
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
combos = [(0, 0, 0, "Yo y rival en el centro, trompos cerca"), (0, 2, 0, "Yo en el centro, rival en el borde, cerca"),
          (2, 0, 0, "Yo en el borde, rival en el centro, cerca"), (0, 0, 2, "Yo y rival en el centro, trompos lejos")]
for ax, (rj, rr, di, tit) in zip(axes.flat, combos):
    mapa_politica(ag_A, ax, rj, rr, di, tit)
fig.legend(handles=[Patch(color="#95a5a6", label="E: Esperar"), Patch(color="#3498db", label="L: Jalar la lana"),
                    Patch(color="#f1c40f", label="s: Ataque suave"), Patch(color="#e74c3c", label="F: Ataque fuerte")],
           loc="lower center", ncol=4)
fig.suptitle("Política aprendida por el jugador A (mejor acción por estado)", fontsize=14)
plt.tight_layout(rect=[0, 0.04, 1, 0.97]); guardar_figura(fig, "mapas_politica"); plt.show()
# %%
# Gráfica 6: mapa de valores V(s) = máx Q(s,a) y valor Q del lanzamiento inicial
fig, ax = plt.subplots(1, 3, figsize=(18, 5))
for a_, (rj, rr, di, tit) in zip(ax[:2], [(0, 0, 0, "V(s): ambos en el centro, cerca"), (2, 0, 0, "V(s): yo en el borde, rival en el centro, cerca")]):
    V = np.full((4, 4), np.nan)
    for ow in range(4):
        for orv in range(4):
            s = idx_estado(ow, orv, rj, rr, di)
            if ag_A.N[s] >= 5:
                V[ow, orv] = ag_A.Q[s, 3:7].max()
    sns.heatmap(V, ax=a_, cmap="viridis", annot=True, fmt=".0f", linewidths=1, linecolor="white",
                xticklabels=ETIQ_W, yticklabels=ETIQ_W, cbar_kws={"label": "Valor del estado V(s)"})
    a_.set(title=tit, xlabel="Giro del rival", ylabel="Giro propio")
ancho = 0.35
for i, (ag, color) in enumerate(zip(RES["qlearning"]["ags"], ("#e74c3c", "#3498db"))):
    ax[2].bar(np.arange(3) + i * ancho, ag.Q[S_LANZAMIENTO, 0:3], ancho, color=color, label=f"Jugador {ag.nombre}")
ax[2].set_xticks(np.arange(3) + ancho / 2); ax[2].set_xticklabels(nombres)
ax[2].set(title="Valor Q del lanzamiento inicial", ylabel="Q(s, a)"); ax[2].legend()
plt.tight_layout(); guardar_figura(fig, "valores_V_y_lanzamiento"); plt.show()
# %%
# Gráfica 6b: cómo cambian la política y el valor V(s) durante el entrenamiento (Q-Learning, jugador A)
# Se usan las copias del agente guardadas en cada etapa (episodio 0 = todavía no aprendió nada)
rj_, rr_, di_ = 0, 1, 2                          # situación fija: yo en el centro, rival a media distancia del centro, trompos lejos
etapas_g = sorted(RES["qlearning"]["snaps"])
fig, axes = plt.subplots(2, len(etapas_g), figsize=(3.7 * len(etapas_g), 7.8))
cmap_pol = ListedColormap(["#95a5a6", "#3498db", "#f1c40f", "#e74c3c"])
letras = np.array(["E", "L", "s", "F"])
for c, e in enumerate(etapas_g):
    Q = RES["qlearning"]["snaps"][e][0]
    M, V = np.full((4, 4), np.nan), np.full((4, 4), np.nan)
    for ow in range(4):
        for orv in range(4):
            q = Q[idx_estado(ow, orv, rj_, rr_, di_), 3:7]
            if np.any(q != 0):                   # estado que el agente ya visitó y actualizó
                M[ow, orv], V[ow, orv] = np.argmax(q), q.max()
    anot = np.where(np.isnan(M), "", letras[np.nan_to_num(M).astype(int)])
    sns.heatmap(M, ax=axes[0, c], cmap=cmap_pol, vmin=-0.5, vmax=3.5, cbar=False, annot=anot, fmt="", mask=np.isnan(M),
                linewidths=1, linecolor="white", xticklabels=ETIQ_W, yticklabels=ETIQ_W)
    axes[0, c].set(title=f"Política · episodio {e}", xlabel="Giro del rival", ylabel="Giro propio" if c == 0 else "")
    sns.heatmap(V, ax=axes[1, c], cmap="viridis", vmin=-100, vmax=150, annot=True, fmt=".0f", cbar=False, mask=np.isnan(V),
                linewidths=1, linecolor="white", xticklabels=ETIQ_W, yticklabels=ETIQ_W)
    axes[1, c].set(title=f"V(s) · episodio {e}", xlabel="Giro del rival", ylabel="Giro propio" if c == 0 else "")
fig.legend(handles=[Patch(color="#95a5a6", label="E: Esperar"), Patch(color="#3498db", label="L: Jalar la lana"),
                    Patch(color="#f1c40f", label="s: Ataque suave"), Patch(color="#e74c3c", label="F: Ataque fuerte")],
           loc="lower center", ncol=4)
fig.suptitle("Evolución del aprendizaje: política (arriba) y valor de los estados V(s) (abajo). Casilla vacía = estado aún no visitado", fontsize=13)
plt.tight_layout(rect=[0, 0.04, 1, 0.96]); guardar_figura(fig, "evolucion_politica_y_valores"); plt.show()
# %%
# Progreso por etapas: cómo jugaba el agente A en cada momento del entrenamiento (corrida 1)
prog1 = pd.concat([p[p["corrida_id"] == 1] for p in ACUM["prog"]])
fig, ax = plt.subplots(1, 4, figsize=(22, 4.8))
cols_wr = ("wr_vs_B_final", "wr_vs_azar", "wr_vs_pasivo", "wr_vs_atacante")
for alg in ("qlearning", "sarsa"):
    d = prog1[prog1["algoritmo"] == alg]
    for a_, col in zip(ax, cols_wr):
        a_.plot(range(len(d)), d[col], marker="o", color=colores[alg], label=alg)
for a_, tit in zip(ax, ("Contra el B final", "Contra rival aleatorio", "Contra rival pasivo", "Contra atacante fijo")):
    a_.set_xticks(range(len(CONFIG["etapas"]))); a_.set_xticklabels([f"ep {e}" for e in CONFIG["etapas"]])
    a_.axhline(0.5, color="gray", ls=":"); a_.set(title=tit, xlabel="Etapa del entrenamiento", ylabel="Tasa de victorias", ylim=(0, 1))
    a_.legend()
plt.tight_layout(); guardar_figura(fig, "progreso_por_etapas"); plt.show()
# %%
# Partida de demostración con la política aprendida: giro, distancia al centro y distancia entre trompos
rng_demo = np.random.default_rng(7)
env_demo = TrompoEnv(CONFIG, rng_demo)
ags_q = RES["qlearning"]["ags"]
demo = jugar_partida(env_demo, ags_q, entrenar=False, traza=True)
ticks = [h["tick"] for h in demo["traza"]]
om = np.array([h["omega"] for h in demo["traza"]])
dc = np.array([[np.hypot(*q) for q in h["pos"]] for h in demo["traza"]])
dentre = np.array([np.hypot(*(np.array(h["pos"][0]) - np.array(h["pos"][1]))) for h in demo["traza"]])
choques = [h["tick"] for h in demo["traza"] if h["impacto"] > 0]
logger.info(f"Partida demo: ganador={ETIQ[demo['ganador']]}, causa={demo['causa']}, ticks={demo['ticks']}, choques={len(choques)}")

fig, ax = plt.subplots(1, 3, figsize=(20, 5))
for j, (color, nom_) in enumerate((("#e74c3c", "A"), ("#3498db", "B"))):
    ax[0].plot(ticks, om[:, j], color=color, marker="o", ms=3, label=f"Trompo {nom_}")
    ax[1].plot(ticks, dc[:, j], color=color, marker="o", ms=3, label=f"Trompo {nom_}")
ax[2].plot(ticks, dentre, color="#444", marker="o", ms=3, label="distancia entre centros")
ax[2].axhline(2 * CONFIG["radio_cuerpo"], color="orange", ls="--", label="contacto entre cuerpos")
ax[0].axhline(CONFIG["omega_min"], color="red", ls="--", label="giro mínimo (muere)")
ax[1].axhline(CONFIG["radio"], color="red", ls="--", label="borde del círculo")
for a_ in ax:
    for t in choques:
        a_.axvline(t, color="gold", alpha=0.5, lw=3)          # franja dorada = hubo choque en ese tick
ax[0].set(title=f"Giro (gana {ETIQ[demo['ganador']]} por {demo['causa']}; franjas = choques)", xlabel="Tick", ylabel="Velocidad de giro")
ax[1].set(title="Distancia de cada trompo al centro", xlabel="Tick", ylabel="Distancia")
ax[2].set(title="Distancia entre los dos trompos", xlabel="Tick", ylabel="Distancia")
for a_ in ax: a_.legend()
plt.tight_layout(); guardar_figura(fig, "partida_demo_curvas"); plt.show()
# %%
# Cuadros de la partida demo sobre el círculo de juego (posiciones reales, lana y choques)
idx_c = np.linspace(0, len(demo["traza"]) - 1, 6).astype(int)
fig, axes = plt.subplots(1, 6, figsize=(21, 3.8))
manos = [np.array([-CONFIG["radio"] * 1.25, 0.0]), np.array([CONFIG["radio"] * 1.25, 0.0])]   # donde está cada jugador
for ax, i in zip(axes, idx_c):
    h = demo["traza"][i]
    ax.add_patch(Circle((0, 0), CONFIG["radio"], fill=False, lw=2, ec="black"))
    for j, color in enumerate(("#e74c3c", "#3498db")):
        if h["acc"] == 4 and h["jug"] == j:                                    # la lana solo se ve cuando el jugador la jala
            ax.plot([manos[j][0], h["pos"][j][0]], [manos[j][1], h["pos"][j][1]], color=color, lw=2, alpha=0.8)
        ax.add_patch(Circle(h["pos"][j], CONFIG["radio_cuerpo"], fc=color, ec="white", alpha=0.35 + 0.6 * min(h["omega"][j], 100) / 100))
        ax.text(h["pos"][j][0], h["pos"][j][1], "AB"[j], ha="center", va="center", color="white", fontsize=9, weight="bold")
    if h["impacto"] > 0:
        mx = (h["pos"][0][0] + h["pos"][1][0]) / 2; my = (h["pos"][0][1] + h["pos"][1][1]) / 2
        ax.scatter([mx], [my], marker="*", s=300 + 500 * h["impacto"], c="gold", edgecolors="black", zorder=5)
    lim = CONFIG["radio"] * 1.4
    ax.set(xlim=(-lim, lim), ylim=(-lim, lim), aspect="equal", xticks=[], yticks=[])
    ax.set_title(f"Tick {h['tick']}" + ("" if h["acc"] is None else f"\n{'AB'[h['jug']]}: {ACCIONES[h['acc']]}"), fontsize=9)
fig.suptitle("Cuadros de la partida (opacidad = giro; la línea es la lana, solo cuando un jugador la jala; estrella = choque)")
plt.tight_layout(); guardar_figura(fig, "partida_demo_cuadros"); plt.show()
# %%
# Corridas adicionales (réplicas independientes con otra semilla, cada una empieza de cero)
t_rep = time.time()
for k in range(2, CONFIG["n_corridas"] + 1):
    logger.info(f"=== Corrida {k} de {CONFIG['n_corridas']} ===")
    for alg in ("qlearning", "sarsa"):
        res_k = entrenar(alg, CONFIG, k)
        registrar_corrida(alg, res_k, k)
    guardar_acumulados()                         # se guarda tras cada corrida por si se corta la sesión
logger.info(f"Corridas adicionales terminadas en {time.time()-t_rep:.0f}s")

# %%
# Gráfica 7: aprendizaje promedio de todas las corridas con su banda de variación
chk = pd.concat(ACUM["chk"], ignore_index=True)
chk["wr"] = (chk["wr_A"] + chk["wr_B"]) / 2
fig, ax = plt.subplots(1, 2, figsize=(15, 5))
for alg in ("qlearning", "sarsa"):
    g = chk[chk["algoritmo"] == alg].groupby("episodio")
    m, s = g["wr"].mean(), g["wr"].std().fillna(0)
    ax[0].plot(m.index, m, color=colores[alg], label=f"{alg} (media de {chk['corrida_id'].nunique()} corridas)")
    ax[0].fill_between(m.index, m - s, m + s, color=colores[alg], alpha=0.2)
    m2, s2 = g["cambio_politica_A"].mean() * 100, g["cambio_politica_A"].std().fillna(0) * 100
    ax[1].plot(m2.index, m2, color=colores[alg], label=alg)
    ax[1].fill_between(m2.index, m2 - s2, m2 + s2, color=colores[alg], alpha=0.2)
ax[0].axhline(0.5, color="gray", ls=":")
ax[0].set(title="Victorias contra rival aleatorio (media ± desviación)", xlabel="Episodio", ylabel="Tasa de victorias")
ax[1].axhline(CONFIG["umbral_estab"] * 100, color="red", ls=":", label="umbral")
ax[1].set(title="Cambio de política (media ± desviación)", xlabel="Episodio", ylabel="Cambio de política (%)")
ax[0].legend(); ax[1].legend()
plt.tight_layout(); guardar_figura(fig, "aprendizaje_promedio_corridas"); plt.show()

# %%
# Gráfica 8: episodio de estabilización en cada corrida y progreso por etapas (promedio)
est = pd.concat(ACUM["est"], ignore_index=True)
prog = pd.concat(ACUM["prog"], ignore_index=True)
fig, ax = plt.subplots(1, 2, figsize=(15, 5))
if est["episodio_estab"].notna().any():
    est_ok = est.dropna(subset=["episodio_estab"])
    sns.boxplot(data=est_ok, x="algoritmo", y="episodio_estab", hue="algoritmo", palette=colores, legend=False, ax=ax[0], width=0.4)
    sns.stripplot(data=est_ok, x="algoritmo", y="episodio_estab", color="black", size=5, ax=ax[0])
else:
    ax[0].text(0.5, 0.5, "Ninguna corrida alcanzó la estabilización\ncon el umbral definido", ha="center", va="center")
ax[0].set(title="Episodio de estabilización por corrida", xlabel="", ylabel="Episodio")
for alg in ("qlearning", "sarsa"):
    g = prog[prog["algoritmo"] == alg].groupby("etapa")["wr_vs_B_final"]
    m, s = g.mean().values, g.std().fillna(0).values
    ax[1].plot(range(len(m)), m, marker="o", color=colores[alg], label=alg)
    ax[1].fill_between(range(len(m)), m - s, m + s, color=colores[alg], alpha=0.2)
ax[1].set_xticks(range(len(CONFIG["etapas"]))); ax[1].set_xticklabels([f"ep {e}" for e in CONFIG["etapas"]])
ax[1].axhline(0.5, color="gray", ls=":")
ax[1].set(title="Progreso de A contra el B final (media ± desviación)", xlabel="Etapa del entrenamiento",
          ylabel="Tasa de victorias", ylim=(0, 1))
ax[1].legend()
plt.tight_layout(); guardar_figura(fig, "estabilizacion_y_progreso"); plt.show()

# %%
# Resumen final: comparación Q-Learning vs SARSA con media y desviación entre corridas
filas = []
for alg in ("qlearning", "sarsa"):
    e = est[est["algoritmo"] == alg]
    ult = chk[(chk["algoritmo"] == alg) & (chk["episodio"] >= chk["episodio"].max() - 3 * CONFIG["eval_cada"])]
    wr_corr = ult.groupby("corrida_id")["wr"].mean()
    filas.append(dict(
        algoritmo=alg, corridas=len(e), corridas_que_estabilizaron=int(e["episodio_estab"].notna().sum()),
        episodio_estab_media=round(e["episodio_estab"].mean(), 0), episodio_estab_desv=round(e["episodio_estab"].std(), 0),
        tiempo_estab_media_seg=round(e["tiempo_estab_seg"].mean(), 1), tiempo_total_media_seg=round(e["tiempo_total_seg"].mean(), 1),
        winrate_final_media=round(wr_corr.mean(), 3), winrate_final_desv=round(wr_corr.std(), 3),
        wr_vs_pasivo=round(prog[(prog['algoritmo'] == alg) & (prog['etapa'] == max(CONFIG['etapas']))]['wr_vs_pasivo'].mean(), 3),
        wr_vs_atacante=round(prog[(prog['algoritmo'] == alg) & (prog['etapa'] == max(CONFIG['etapas']))]['wr_vs_atacante'].mean(), 3)))
resumen = pd.DataFrame(filas)
print(resumen.to_string(index=False))
resumen.to_csv(os.path.join(RUN_DIR, "resumen_comparacion.csv"), index=False)
logger.info("Resumen de comparación guardado")

# %%
# Exportar archivos para el dashboard (corrida de referencia y copias del agente)
pd.concat([r["df_ep"] for r in RES.values()], ignore_index=True).to_csv(
    os.path.join(RUN_DIR, "dashboard_episodios.csv"), index=False)
for alg, r in RES.items():
    datos = {}
    for e, (QA, QB) in r["snaps"].items():
        datos[f"A_{e}"], datos[f"B_{e}"] = QA, QB
    np.savez_compressed(os.path.join(RUN_DIR, f"Q_snapshots_{alg}.npz"), **datos)
guardar_acumulados()
logger.info(f"Archivos del dashboard exportados en {RUN_DIR}")
logger.info("Fin de la ejecución")
print("Listo. Revisa la carpeta:", RUN_DIR)