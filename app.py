"""
Simulatore Orbitale 3D — Interfaccia Web (Streamlit + Plotly)
=============================================================
Visualizzazione 3D interattiva di orbite kepleriane attorno a pianeti,
stelle o buchi neri, con massa e dimensioni personalizzabili per entrambi i corpi.
"""

import time
import traceback
import numpy as np
import plotly.graph_objects as go
import streamlit as st

# Costanti fisiche universali
G_KM = 6.67430e-20        # Costante gravitazionale [km^3 / (kg * s^2)]
C_KM = 299792.458         # Velocità della luce [km / s]

st.set_page_config(
    page_title="Orbital Sim 3D — Mission Control",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Stile CSS aerospaziale moderno
st.markdown(
    """
    <style>
    .stApp {
        background: radial-gradient(circle at 20% 20%, #10192b 0%, #070b14 70%);
        color: #e6edf3;
    }
    section[data-testid="stSidebar"] {
        background-color: #0c1220;
        border-right: 1px solid #1e293b;
    }
    div[data-testid="stMetric"] {
        background: linear-gradient(145deg, rgba(19, 28, 46, 0.9), rgba(12, 18, 32, 0.95));
        border: 1px solid rgba(0, 229, 255, 0.22);
        border-radius: 12px;
        padding: 14px 18px;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.35);
    }
    div[data-testid="stMetric"] label {
        color: #94a3b8 !important;
        font-size: 0.85rem !important;
    }
    div[data-testid="stMetric"] div[data-testid="stMetricValue"] {
        color: #f8fafc !important;
        font-weight: 600 !important;
    }
    .hero-title {
        font-size: 2.1rem;
        font-weight: 700;
        background: linear-gradient(90deg, #00e5ff, #38bdf8, #818cf8);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.1rem;
    }
    .hero-sub {
        color: #94a3b8;
        font-size: 0.95rem;
        margin-bottom: 1.2rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Preset Corpi Centrali: (Massa [kg], Raggio [km], Colore, hp_default [km], ha_default [km])
CENTRAL_BODIES = {
    "Terra": (5.972e24, 6371.0, "#155e8a", 420.0, 4500.0),
    "Luna": (7.342e22, 1737.4, "#94a3b8", 100.0, 800.0),
    "Marte": (6.417e23, 3389.5, "#c2410c", 300.0, 3000.0),
    "Giove": (1.898e27, 69911.0, "#d97706", 20000.0, 150000.0),
    "Saturno": (5.683e26, 58232.0, "#eab308", 15000.0, 120000.0),
    "Sole (Stella)": (1.989e30, 696340.0, "#f59e0b", 1.47e8, 1.52e8),
    "Buco Nero Stellare (10 M☉)": (1.989e31, 29.5, "#09090b", 500.0, 5000.0),
    "Sagittarius A* (Buco Nero)": (8.26e36, 1.2e7, "#09090b", 5.0e7, 2.0e8),
    "Personalizzato": None,
}

# Preset Satelliti / Corpi Orbitanti: (Massa [kg], Raggio [km], Colore)
ORBITING_BODIES = {
    "Satellite Artificiale (ISS)": (4.2e5, 0.05, "#facc15"),
    "Luna": (7.342e22, 1737.4, "#cbd5e1"),
    "Terra (attorno al Sole)": (5.972e24, 6371.0, "#38bdf8"),
    "Marte": (6.417e23, 3389.5, "#fb923c"),
    "Phobos": (1.066e16, 11.27, "#a8a29e"),
    "Personalizzato": None,
}


def compute_orbit(hp_km: float, ha_km: float, r_central: float, m_central: float, m_sat: float) -> dict:
    """Calcola i parametri orbitali kepleriani a due corpi con validazione."""
    hp_safe = max(1.0, float(hp_km))
    ha_safe = max(1.0, float(ha_km))
    mu = G_KM * (max(1.0, float(m_central)) + max(0.0, float(m_sat)))

    rp = r_central + min(hp_safe, ha_safe)
    ra = r_central + max(hp_safe, ha_safe)
    a = 0.5 * (rp + ra)
    e = (ra - rp) / (ra + rp)
    e = min(max(e, 0.0), 0.9999)

    T = 2.0 * np.pi * np.sqrt(a**3 / mu)
    vp = np.sqrt(mu * (2.0 / rp - 1.0 / a))
    va = np.sqrt(mu * (2.0 / ra - 1.0 / a))
    energy = -mu / (2.0 * a)
    rs = (2.0 * G_KM * m_central) / (C_KM**2)  # Raggio di Schwarzschild [km]

    return {
        "rp": rp, "ra": ra,
        "hp": rp - r_central, "ha": ra - r_central,
        "a": a, "e": e, "T": T, "mu": mu,
        "vp": vp, "va": va, "energy": energy, "rs": rs,
    }


def perifocal_to_eci(x_p, y_p, inc_deg: float, raan_deg: float, argp_deg: float):
    """Trasforma coordinate dal piano orbitale (perifocale) al sistema 3D ECI."""
    inc = np.radians(inc_deg)
    raan = np.radians(raan_deg)
    argp = np.radians(argp_deg)

    cO, sO = np.cos(raan), np.sin(raan)
    ci, si = np.cos(inc), np.sin(inc)
    co, so = np.cos(argp), np.sin(argp)

    r11 = cO * co - sO * so * ci
    r12 = -cO * so - sO * co * ci
    r21 = sO * co + cO * so * ci
    r22 = -sO * so + cO * co * ci
    r31 = so * si
    r32 = co * si

    x = r11 * x_p + r12 * y_p
    y = r21 * x_p + r22 * y_p
    z = r31 * x_p + r32 * y_p
    return x, y, z


@st.cache_data
def build_sphere_mesh(radius: float, n_lat: int = 30, n_lon: int = 60):
    """Genera e mette in cache la mesh 3D di una sfera."""
    u = np.linspace(0, 2 * np.pi, n_lon)
    v = np.linspace(0, np.pi, n_lat)
    x = radius * np.outer(np.cos(u), np.sin(v))
    y = radius * np.outer(np.sin(u), np.sin(v))
    z = radius * np.outer(np.ones_like(u), np.cos(v))
    return x, y, z


# --- SIDEBAR: Controlli ---
st.sidebar.title("🛰️ Mission Control")

st.sidebar.subheader("🪐 Corpo Centrale")
central_choice = st.sidebar.selectbox("Preset Corpo Centrale", list(CENTRAL_BODIES.keys()), index=0)
if CENTRAL_BODIES[central_choice] is not None:
    def_mc, def_rc, central_color, def_hp, def_ha = CENTRAL_BODIES[central_choice]
else:
    def_mc, def_rc, central_color, def_hp, def_ha = 5.972e24, 6371.0, "#155e8a", 420.0, 4500.0

m_central = st.sidebar.number_input("Massa Corpo Centrale [kg]", min_value=1.0, value=float(def_mc), format="%.3e")
r_central = st.sidebar.number_input("Raggio Corpo Centrale [km]", min_value=0.1, value=float(def_rc), format="%.2f")

st.sidebar.subheader("🛸 Corpo Orbitante (Satellite)")
sat_choice = st.sidebar.selectbox("Preset Satellite", list(ORBITING_BODIES.keys()), index=0)
if ORBITING_BODIES[sat_choice] is not None:
    def_ms, def_rs, sat_color = ORBITING_BODIES[sat_choice]
else:
    def_ms, def_rs, sat_color = 4.2e5, 0.05, "#facc15"

m_sat = st.sidebar.number_input("Massa Satellite [kg]", min_value=0.1, value=float(def_ms), format="%.3e")
r_sat_body = st.sidebar.number_input("Raggio Satellite [km]", min_value=0.001, value=float(def_rs), format="%.3f")

st.sidebar.subheader("📐 Parametri Orbitali")
hp = st.sidebar.number_input("Quota Perigeo [km]", min_value=1.0, value=float(def_hp), format="%.1f")
ha = st.sidebar.number_input("Quota Apogeo [km]", min_value=1.0, value=float(def_ha), format="%.1f")
inc = st.sidebar.slider("Inclinazione i [°]", 0.0, 180.0, 35.0, step=0.5)
raan = st.sidebar.slider("Nodo Ascendente Ω [°]", 0.0, 360.0, 30.0, step=1.0)
argp = st.sidebar.slider("Argomento del Perigeo ω [°]", 0.0, 360.0, 20.0, step=1.0)
nu_deg = st.sidebar.slider("Posizione Satellite (ν) [°]", 0.0, 360.0, 45.0, step=1.0)

st.sidebar.divider()
st.sidebar.subheader("☀️ Terzo Corpo (Sistema a 3 Corpi)")
enable_3body = st.sidebar.toggle("Attiva Terzo Corpo (es. Sole)", value=False)
if enable_3body:
    m_third = st.sidebar.number_input("Massa 3° Corpo [kg]", min_value=1.0, value=1.989e30, format="%.3e")
    r_third_orbit = st.sidebar.number_input("Distanza orbita 3° Corpo [km]", min_value=1000.0, value=5.0e5, format="%.1e")
    st.sidebar.caption("Suggerimento: usa una distanza ~5e5 km per vedere chiaramente sia l'orbita del pianeta che quella del satellite.")
else:
    m_third = 1.989e30
    r_third_orbit = 5.0e5

st.sidebar.divider()
st.sidebar.subheader("⏱️ Animazione Temporale")
animate_mode = st.sidebar.toggle("▶️ Avvia Animazione", value=False)
anim_speed = st.sidebar.slider("Velocità animazione", 0.5, 10.0, 2.0, step=0.5)

if "sim_nu" not in st.session_state:
    st.session_state.sim_nu = float(nu_deg)
if "sim_nu3" not in st.session_state:
    st.session_state.sim_nu3 = 0.0

st.sidebar.divider()
debug_mode = st.sidebar.toggle("🛠️ Modalità Debug", value=False)

# --- HEADER ---
st.markdown('<div class="hero-title">🛰️ Orbital Sim 3D — Mission Control</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="hero-sub">Simulatore kepleriano a due corpi — Pianeti, Stelle e Buchi Neri</div>',
    unsafe_allow_html=True,
)

# --- ESECUZIONE PROTETTA DA CRASH ---
t_start = time.perf_counter()
debug_warnings = []
error_trace = None

try:
    if hp > ha:
        debug_warnings.append("Perigeo > Apogeo: i valori sono stati scambiati automaticamente.")

    params = compute_orbit(hp, ha, r_central, m_central, m_sat)
    a, e = params["a"], params["e"]

    if r_central <= params["rs"]:
        debug_warnings.append(
            f"Attenzione: il raggio del corpo centrale ({r_central:.2f} km) è minore o uguale al suo raggio di Schwarzschild ({params['rs']:.2f} km): è un Buco Nero!"
        )

    theta = np.linspace(0, 2 * np.pi, 360)
    r_orb = a * (1.0 - e**2) / (1.0 + e * np.cos(theta))
    ox_p, oy_p = r_orb * np.cos(theta), r_orb * np.sin(theta)
    ox, oy, oz = perifocal_to_eci(ox_p, oy_p, inc, raan, argp)

    # Posizione relativa (vettore dal corpo centrale al satellite)
    active_nu_deg = st.session_state.sim_nu if animate_mode else nu_deg
    nu = np.radians(active_nu_deg)
    r_pos = a * (1.0 - e**2) / (1.0 + e * np.cos(nu))
    rx_rel, ry_rel, rz_rel = perifocal_to_eci(r_pos * np.cos(nu), r_pos * np.sin(nu), inc, raan, argp)

    # Principio di azione e reazione: entrambi i corpi orbitano attorno al Baricentro
    m_tot = max(1.0, float(m_central)) + max(0.0, float(m_sat))
    f_central = float(m_sat) / m_tot       # Frazione di raggio per il corpo centrale
    f_sat = float(m_central) / m_tot       # Frazione di raggio per il satellite

    # Offset del baricentro planetario se il Terzo Corpo è attivo
    if enable_3body:
        mu_3 = G_KM * (m_third + m_tot)
        T_3 = 2.0 * np.pi * np.sqrt(r_third_orbit**3 / mu_3)
        nu3_rad = np.radians(st.session_state.sim_nu3)
        bx, by, bz = r_third_orbit * np.cos(nu3_rad), r_third_orbit * np.sin(nu3_rad), 0.0
    else:
        T_3 = None
        bx, by, bz = 0.0, 0.0, 0.0

    # Orbite attorno al baricentro (traslate in bx, by, bz se 3° corpo attivo)
    ox_sat, oy_sat, oz_sat = ox * f_sat + bx, oy * f_sat + by, oz * f_sat + bz
    ox_cen, oy_cen, oz_cen = -ox * f_central + bx, -oy * f_central + by, -oz * f_central + bz

    # Posizioni istantanee
    sx, sy, sz = rx_rel * f_sat + bx, ry_rel * f_sat + by, rz_rel * f_sat + bz
    cx, cy, cz = -rx_rel * f_central + bx, -ry_rel * f_central + by, -rz_rel * f_central + bz

    v_rel = np.sqrt(params["mu"] * (2.0 / r_pos - 1.0 / a))
    v_sat = v_rel * f_sat
    v_cen = v_rel * f_central
    alt_sat = r_pos - r_central

    # Perigeo e Apogeo (orbita del satellite rispetto al baricentro)
    px, py, pz = perifocal_to_eci(params["rp"] * f_sat, 0.0, inc, raan, argp)
    px, py, pz = px + bx, py + by, pz + bz
    ax_pt, ay_pt, az_pt = perifocal_to_eci(-params["ra"] * f_sat, 0.0, inc, raan, argp)
    ax_pt, ay_pt, az_pt = ax_pt + bx, ay_pt + by, az_pt + bz

    # Telemetria KPI
    c1, c2, c3, c4, c5 = st.columns(5)
    orb_type = "Circolare" if e < 0.01 else "Ellittica"
    T_sec = params["T"]
    if T_sec > 86400 * 2:
        T_str = f"{T_sec / 86400.0:.1f} giorni"
    elif T_sec > 3600:
        T_str = f"{T_sec / 3600.0:.2f} ore"
    else:
        T_str = f"{T_sec / 60.0:.1f} min"

    c1.metric("Tipo Orbita", orb_type)
    c2.metric("Eccentricità (e)", f"{e:.4f}")
    c3.metric("Periodo (T)", T_str)
    c4.metric("Quota Satellite", f"{alt_sat:,.0f} km")
    c5.metric("Velocità Istantanea", f"{v_sat:,.2f} km/s")

    # Mesh Corpo Centrale
    ex, ey, ez = build_sphere_mesh(r_central)

    fig = go.Figure()

    # Corpo Centrale 3D (centrato nella sua posizione rispetto al baricentro)
    fig.add_trace(
        go.Surface(
            x=ex + cx, y=ey + cy, z=ez + cz,
            colorscale=[[0, central_color], [1, central_color]],
            showscale=False,
            opacity=0.96,
            name=central_choice,
            hoverinfo="skip",
        )
    )

    # Baricentro (Centro di Massa)
    fig.add_trace(
        go.Scatter3d(
            x=[bx], y=[by], z=[bz],
            mode="markers",
            marker=dict(size=6, color="#ffffff", symbol="cross"),
            name="Baricentro (Centro di Massa)",
        )
    )

    # Terzo Corpo e la sua orbita (se attivo)
    if enable_3body:
        t3_ang = np.linspace(0, 2 * np.pi, 240)
        fig.add_trace(
            go.Scatter3d(
                x=r_third_orbit * np.cos(t3_ang),
                y=r_third_orbit * np.sin(t3_ang),
                z=np.zeros_like(t3_ang),
                mode="lines",
                line=dict(color="rgba(251, 191, 36, 0.45)", width=3, dash="dash"),
                name="Orbita attorno al 3° Corpo",
            )
        )
        fig.add_trace(
            go.Scatter3d(
                x=[0], y=[0], z=[0],
                mode="markers",
                marker=dict(size=18, color="#fbbf24", line=dict(color="#f59e0b", width=3)),
                name="3° Corpo (es. Sole)",
            )
        )

    # Piano equatoriale di riferimento
    eq_t = np.linspace(0, 2 * np.pi, 180)
    eq_r = params["ra"] * 1.06
    fig.add_trace(
        go.Scatter3d(
            x=eq_r * np.cos(eq_t),
            y=eq_r * np.sin(eq_t),
            z=np.zeros_like(eq_t),
            mode="lines",
            line=dict(color="rgba(148, 163, 184, 0.25)", width=2, dash="dot"),
            name="Piano Equatoriale",
        )
    )

    # Traiettoria orbitale del Satellite
    fig.add_trace(
        go.Scatter3d(
            x=ox_sat, y=oy_sat, z=oz_sat,
            mode="lines",
            line=dict(color="#00e5ff", width=5),
            name="Orbita Satellite",
        )
    )

    # Traiettoria orbitale del Corpo Centrale (oscillazione attorno al baricentro)
    if f_central > 1e-4:
        fig.add_trace(
            go.Scatter3d(
                x=ox_cen, y=oy_cen, z=oz_cen,
                mode="lines",
                line=dict(color="#fb923c", width=3, dash="dash"),
                name="Orbita Corpo Centrale",
            )
        )

    # Linea di congiunzione azione-reazione (passa per il baricentro)
    fig.add_trace(
        go.Scatter3d(
            x=[cx, sx], y=[cy, sy], z=[cz, sz],
            mode="lines",
            line=dict(color="rgba(250, 204, 21, 0.55)", width=3),
            name="Asse Azione-Reazione",
        )
    )

    # Perigeo e Apogeo
    fig.add_trace(
        go.Scatter3d(
            x=[px], y=[py], z=[pz],
            mode="markers",
            marker=dict(size=6, color="#34d399", symbol="diamond"),
            name=f"Perigeo ({params['hp']:,.0f} km)",
        )
    )
    fig.add_trace(
        go.Scatter3d(
            x=[ax_pt], y=[ay_pt], z=[az_pt],
            mode="markers",
            marker=dict(size=6, color="#f87171", symbol="diamond"),
            name=f"Apogeo ({params['ha']:,.0f} km)",
        )
    )

    # Dimensione visiva del satellite proporzionata (con minimo visibile)
    sat_marker_size = float(np.clip(8 + np.log10(max(r_sat_body, 0.01)) * 2.5, 7, 16))
    fig.add_trace(
        go.Scatter3d(
            x=[sx], y=[sy], z=[sz],
            mode="markers",
            marker=dict(size=sat_marker_size, color=sat_color, line=dict(color="#ffffff", width=1.5)),
            name=sat_choice,
        )
    )

    lim = (r_third_orbit + params["ra"]) * 1.1 if enable_3body else params["ra"] * 1.15
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=640,
        margin=dict(l=0, r=0, t=10, b=0),
        legend=dict(
            x=0.01, y=0.98,
            bgcolor="rgba(12, 18, 32, 0.8)",
            bordercolor="rgba(0, 229, 255, 0.25)",
            borderwidth=1,
        ),
        scene=dict(
            xaxis=dict(range=[-lim, lim], title="X [km]", gridcolor="#1e293b", showbackground=False),
            yaxis=dict(range=[-lim, lim], title="Y [km]", gridcolor="#1e293b", showbackground=False),
            zaxis=dict(range=[-lim, lim], title="Z [km]", gridcolor="#1e293b", showbackground=False),
            aspectmode="cube",
        ),
    )

    st.plotly_chart(fig, use_container_width=True)

    with st.expander("📊 Dettagli Fisici e Parametri Calcolati"):
        d1, d2, d3 = st.columns(3)
        d1.write(f"**Semiasse maggiore (a):** {a:,.1f} km")
        d1.write(f"**Energia specifica (ε):** {params['energy']:,.2f} km²/s²")
        d2.write(f"**Raggio Perigeo (rp):** {params['rp']:,.1f} km")
        d2.write(f"**Velocità al Perigeo:** {params['vp']:,.2f} km/s")
        d3.write(f"**Raggio Apogeo (ra):** {params['ra']:,.1f} km")
        d3.write(f"**Velocità all'Apogeo:** {params['va']:,.2f} km/s")
        if T_3 is not None:
            st.info(f"☀️ **Periodo di rivoluzione attorno al 3° Corpo ($T_3$):** {T_3 / 86400.0:.2f} giorni ({T_3 / 3600.0:.1f} ore)")
        st.caption(f"Raggio di Schwarzschild del corpo centrale: {params['rs']:.3e} km | Parametro μ = {params['mu']:.3e} km³/s²")

except Exception as exc:
    error_trace = traceback.format_exc()
    st.error(f"⚠️ Si è verificato un errore durante il calcolo: {exc}")

elapsed_ms = (time.perf_counter() - t_start) * 1000.0

# --- PANNELLO DEBUG ---
if debug_mode:
    st.divider()
    st.subheader("🛠️ Pannello Debug & Diagnostica")
    dbg1, dbg2, dbg3 = st.columns(3)
    dbg1.metric("Tempo di calcolo", f"{elapsed_ms:.1f} ms")
    dbg2.metric("Stato Sistema", "ERRORE" if error_trace else "OK")
    dbg3.metric("Avvisi", str(len(debug_warnings)))

    for w in debug_warnings:
        st.warning(w)

    if error_trace:
        st.code(error_trace, language="python")
    else:
        st.success("Nessuna eccezione rilevata. Tutti i parametri orbitali sono validi.")

# --- LOOP DI ANIMAZIONE ---
if animate_mode and not error_trace:
    st.session_state.sim_nu = (st.session_state.sim_nu + 4.0 * anim_speed) % 360.0
    if enable_3body and T_3 is not None and T_3 > 0:
        ratio = min(max(params["T"] / T_3, 0.02), 2.0)
        st.session_state.sim_nu3 = (st.session_state.sim_nu3 + 4.0 * anim_speed * ratio) % 360.0
    time.sleep(0.06)
    st.rerun()
