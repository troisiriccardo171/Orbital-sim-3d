"""
Orbital Sim 3D — Mission Control Suite (Streamlit + Plotly)
===========================================================
Suite interattiva di meccanica orbitale con animazioni fluide client-side (Plotly frames):
1. Simulatore Orbita 3D (2 corpi / 3 corpi + animazione fluida)
2. Trasferimento di Hohmann (calcolo Δv e visualizzazione)
3. Velocità di Fuga & Impatto (con animazione traiettoria)
4. Problema dei Tre Corpi (integrazione numerica RK4 + traiettorie caotiche)
5. Relatività Generale & Buchi Neri (precessione a rosetta + dilatazione temporale)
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
        background: radial-gradient(circle at 20% 15%, #111c33 0%, #060913 75%);
        color: #e6edf3;
    }
    section[data-testid="stSidebar"] {
        background-color: #0a101d;
        border-right: 1px solid #1e293b;
    }
    div[data-testid="stMetric"] {
        background: linear-gradient(145deg, rgba(19, 28, 46, 0.92), rgba(10, 15, 28, 0.96));
        border: 1px solid rgba(0, 229, 255, 0.25);
        border-radius: 12px;
        padding: 14px 18px;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.4);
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
        font-size: 2.3rem;
        font-weight: 800;
        background: linear-gradient(90deg, #00e5ff, #38bdf8, #a78bfa);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.15rem;
    }
    .hero-sub {
        color: #94a3b8;
        font-size: 1.0rem;
        margin-bottom: 1.5rem;
    }
    .menu-card {
        background: linear-gradient(145deg, rgba(20, 32, 56, 0.88), rgba(9, 14, 26, 0.96));
        border: 1px solid rgba(56, 189, 248, 0.28);
        border-radius: 16px;
        padding: 20px;
        margin-bottom: 12px;
        min-height: 175px;
        box-shadow: 0 8px 30px rgba(0, 0, 0, 0.45);
    }
    .menu-card h3 {
        margin-top: 0;
        color: #38bdf8;
        font-size: 1.18rem;
    }
    .menu-card p {
        color: #cbd5e1;
        font-size: 0.9rem;
        line-height: 1.5;
    }
    .physics-box {
        background: linear-gradient(135deg, rgba(15, 23, 42, 0.92), rgba(30, 41, 59, 0.75));
        border-left: 4px solid #38bdf8;
        border-radius: 10px;
        padding: 14px 18px;
        margin: 12px 0 18px 0;
        font-size: 0.92rem;
        color: #e2e8f0;
        box-shadow: 0 4px 16px rgba(0, 0, 0, 0.3);
    }
    .physics-box b {
        color: #38bdf8;
    }
    .featured-card {
        background: linear-gradient(135deg, rgba(49, 24, 82, 0.72), rgba(13, 20, 40, 0.96));
        border: 1px solid rgba(167, 139, 250, 0.48);
        border-radius: 16px;
        padding: 20px 24px;
        margin-top: 14px;
        margin-bottom: 10px;
        box-shadow: 0 8px 32px rgba(139, 92, 246, 0.22);
    }
    .featured-card h3 {
        margin-top: 0;
        color: #c4b5fd;
        font-size: 1.22rem;
    }
    .featured-card p {
        color: #e2e8f0;
        font-size: 0.93rem;
        line-height: 1.5;
        margin-bottom: 0;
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

ORBITING_BODIES = {
    "Satellite Artificiale (ISS)": (4.2e5, 0.05, "#facc15"),
    "Luna": (7.342e22, 1737.4, "#cbd5e1"),
    "Terra (attorno al Sole)": (5.972e24, 6371.0, "#38bdf8"),
    "Marte": (6.417e23, 3389.5, "#fb923c"),
    "Phobos": (1.066e16, 11.27, "#a8a29e"),
    "Personalizzato": None,
}


def compute_orbit(hp_km: float, ha_km: float, r_central: float, m_central: float, m_sat: float) -> dict:
    hp_safe = max(1.0, float(hp_km))
    ha_safe = max(1.0, float(ha_km))
    mu = G_KM * (max(1.0, float(m_central)) + max(0.0, float(m_sat)))

    rp = r_central + min(hp_safe, ha_safe)
    ra = r_central + max(hp_safe, ha_safe)
    a = 0.5 * (rp + ra)
    e = min(max((ra - rp) / (ra + rp), 0.0), 0.9999)

    T = 2.0 * np.pi * np.sqrt(a**3 / mu)
    vp = np.sqrt(mu * (2.0 / rp - 1.0 / a))
    va = np.sqrt(mu * (2.0 / ra - 1.0 / a))
    energy = -mu / (2.0 * a)
    rs = (2.0 * G_KM * m_central) / (C_KM**2)

    return {
        "rp": rp, "ra": ra,
        "hp": rp - r_central, "ha": ra - r_central,
        "a": a, "e": e, "T": T, "mu": mu,
        "vp": vp, "va": va, "energy": energy, "rs": rs,
    }


def perifocal_to_eci(x_p, y_p, inc_deg: float, raan_deg: float, argp_deg: float):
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

    return r11 * x_p + r12 * y_p, r21 * x_p + r22 * y_p, r31 * x_p + r32 * y_p


@st.cache_data
def build_planet_surface(name: str, radius: float, n_lat: int = 36, n_lon: int = 72):
    """Genera mesh 3D e texture procedurale realistica per ogni pianeta/stella/buco nero."""
    u = np.linspace(0, 2 * np.pi, n_lon)
    v = np.linspace(0, np.pi, n_lat)
    U, V = np.meshgrid(u, v, indexing="ij")

    x = radius * np.cos(U) * np.sin(V)
    y = radius * np.sin(U) * np.sin(V)
    z = radius * np.cos(V)

    lat = np.pi / 2 - V  # [-pi/2, pi/2]

    if "Terra" in name:
        # Continenti procedurali + calotte polari
        cont = np.sin(3 * U + 0.5) * np.cos(2 * lat) + 0.5 * np.sin(5 * U - 2 * lat) + 0.3 * np.cos(7 * U + 4 * lat)
        tex = np.where(np.abs(lat) > 1.28, 1.0, np.where(cont > 0.25, 0.65, 0.15))
        cscale = [[0.0, "#0b3d91"], [0.3, "#1565c0"], [0.55, "#2e7d32"], [0.75, "#c2b280"], [1.0, "#f8fafc"]]
    elif "Marte" in name:
        tex = 0.5 + 0.3 * np.sin(4 * U) * np.cos(3 * lat) + 0.2 * np.cos(6 * U + 2 * lat)
        tex = np.where(np.abs(lat) > 1.35, 1.0, np.clip(tex, 0.0, 0.85))
        cscale = [[0.0, "#5c1d0c"], [0.4, "#b43c14"], [0.75, "#e07a5f"], [1.0, "#f8fafc"]]
    elif "Giove" in name:
        # Bande atmosferiche orizzontali + Grande Macchia Rossa
        bands = 0.5 + 0.35 * np.sin(10 * lat) + 0.15 * np.cos(18 * lat + 0.3 * np.sin(U))
        spot = np.exp(-((U - 2.0) ** 2 / 0.15 + (lat + 0.35) ** 2 / 0.04))
        tex = np.clip(bands - 0.4 * spot, 0.0, 1.0)
        cscale = [[0.0, "#9a3412"], [0.35, "#d97706"], [0.65, "#fde68a"], [1.0, "#fffbeb"]]
    elif "Saturno" in name:
        tex = 0.5 + 0.35 * np.sin(12 * lat) + 0.1 * np.cos(20 * lat)
        cscale = [[0.0, "#a16207"], [0.5, "#eab308"], [1.0, "#fef08a"]]
    elif "Luna" in name:
        tex = 0.5 + 0.25 * np.sin(6 * U) * np.sin(5 * V) + 0.25 * np.cos(9 * U - 7 * V)
        cscale = [[0.0, "#475569"], [0.5, "#94a3b8"], [1.0, "#e2e8f0"]]
    elif "Sole" in name:
        tex = 0.5 + 0.3 * np.sin(8 * U) * np.cos(8 * V) + 0.2 * np.cos(13 * U + 11 * V)
        cscale = [[0.0, "#ea580c"], [0.5, "#f59e0b"], [1.0, "#fef08a"]]
    elif "Buco Nero" in name or "Sagittarius" in name:
        tex = np.zeros_like(U)
        cscale = [[0.0, "#020617"], [1.0, "#020617"]]
    else:
        tex = 0.5 + 0.2 * np.sin(4 * U) * np.cos(4 * lat)
        cscale = [[0.0, "#0f172a"], [0.5, "#1e40af"], [1.0, "#38bdf8"]]

    return x, y, z, tex, cscale


def integrate_schwarzschild_orbit(rp_rs: float, ecc_factor: float, vel_mult: float, n_revs: int):
    """Integra con RK4 l'equazione relativistica di Binet in metrica di Schwarzschild (unità R_s = 1)."""
    u0 = 1.0 / rp_rs
    h2_circ = (rp_rs ** 2) / (2.0 * (rp_rs - 1.5))
    h2_esc = (rp_rs ** 2) / (rp_rs - 1.0)
    h2_nom = h2_circ + ecc_factor * 0.85 * (h2_esc - h2_circ)
    h2 = (vel_mult ** 2) * h2_nom

    inv_p = 1.0 / (2.0 * h2)
    E_rel = np.sqrt(max(1e-8, (1.0 - u0) * (1.0 + h2 * u0 * u0)))

    def deriv(u_val, du_val):
        return du_val, inv_p + 1.5 * (u_val ** 2) - u_val

    dphi = 0.02
    max_steps = int((n_revs * 2.0 * np.pi) / dphi)

    phis = [0.0]
    us = [u0]
    dus = [0.0]

    u_c, du_c, phi_c = u0, 0.0, 0.0
    status = "bound"

    for _ in range(max_steps):
        k1_u, k1_du = deriv(u_c, du_c)
        k2_u, k2_du = deriv(u_c + 0.5 * dphi * k1_u, du_c + 0.5 * dphi * k1_du)
        k3_u, k3_du = deriv(u_c + 0.5 * dphi * k2_u, du_c + 0.5 * dphi * k2_du)
        k4_u, k4_du = deriv(u_c + dphi * k3_u, du_c + dphi * k3_du)

        u_c += (dphi / 6.0) * (k1_u + 2.0 * k2_u + 2.0 * k3_u + k4_u)
        du_c += (dphi / 6.0) * (k1_du + 2.0 * k2_du + 2.0 * k3_du + k4_du)
        phi_c += dphi

        if u_c >= 0.99:
            phis.append(phi_c)
            us.append(1.0)
            dus.append(du_c)
            status = "capture"
            break
        if u_c <= 0.003:
            phis.append(phi_c)
            us.append(0.003)
            dus.append(du_c)
            status = "escape" if E_rel >= 1.0 else "bound"
            break

        phis.append(phi_c)
        us.append(u_c)
        dus.append(du_c)

    phis_arr = np.array(phis)
    rs_arr = 1.0 / np.array(us)

    # Trova i periapside successivi per misurare la precessione effettiva (in gradi/orbita)
    periapside_phis = []
    for idx in range(1, len(us) - 1):
        if us[idx] > us[idx - 1] and us[idx] >= us[idx + 1] and phis[idx] > 1.0:
            periapside_phis.append(phis[idx])

    if len(periapside_phis) >= 1:
        precession_deg = float(np.degrees(periapside_phis[0] - 2.0 * np.pi))
    else:
        precession_deg = 0.0

    # Fattore di dilatazione temporale dt / dtau = E / (1 - R_s / r)
    r_min = float(np.min(rs_arr))
    r_max = float(np.max(rs_arr))
    dt_dtau_min_r = float(E_rel / max(1e-4, 1.0 - 1.0 / max(r_min, 1.001)))
    dt_dtau_max_r = float(E_rel / max(1e-4, 1.0 - 1.0 / max(r_max, 1.001)))

    return {
        "phi": phis_arr,
        "r": rs_arr,
        "status": status,
        "E_rel": float(E_rel),
        "precession_deg": precession_deg,
        "r_min": r_min,
        "r_max": r_max,
        "dt_dtau_p": dt_dtau_min_r,
        "dt_dtau_a": dt_dtau_max_r,
    }


def format_time(t_sec: float) -> str:
    if t_sec > 86400 * 2:
        return f"{t_sec / 86400.0:.1f} giorni"
    if t_sec > 3600:
        return f"{t_sec / 3600.0:.2f} ore"
    return f"{t_sec / 60.0:.1f} min"


def plotly_anim_buttons():
    return [
        dict(
            type="buttons",
            showactive=False,
            x=0.02, y=0.04,
            bgcolor="rgba(15, 23, 42, 0.85)",
            bordercolor="#38bdf8",
            buttons=[
                dict(label="▶️ Play", method="animate", args=[None, dict(frame=dict(duration=40, redraw=True), fromcurrent=True, mode="immediate")]),
                dict(label="⏸️ Pausa", method="animate", args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate")]),
            ],
        )
    ]


# --- STATO NAVIGAZIONE ---
PAGES = [
    "🏠 Menu Iniziale",
    "🛰️ Simulatore Orbita 3D",
    "🚀 Trasferimento di Hohmann",
    "☄️ Velocità di Fuga & Impatto",
    "🌌 Problema dei Tre Corpi",
    "🕳️ Relatività & Buchi Neri",
]
if "page" not in st.session_state:
    st.session_state.page = PAGES[0]

st.sidebar.title("🧭 Navigazione")
selected_page = st.sidebar.radio("Seleziona Modulo", PAGES, index=PAGES.index(st.session_state.page))
if selected_page != st.session_state.page:
    st.session_state.page = selected_page
    st.rerun()

st.sidebar.divider()
debug_mode = st.sidebar.toggle("🛠️ Modalità Debug", value=False)

t_start = time.perf_counter()
error_trace = None

try:
    # =========================================================================
    # PAGINA 0: MENU INIZIALE
    # =========================================================================
    if st.session_state.page == "🏠 Menu Iniziale":
        st.markdown('<div class="hero-title">🛰️ Orbital Sim 3D — Mission Control</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="hero-sub">Suite interattiva di meccanica orbitale: scegli il modulo che vuoi esplorare.</div>',
            unsafe_allow_html=True,
        )

        c1, c2 = st.columns(2)
        with c1:
            st.markdown('<div class="menu-card"><h3>🛰️ Simulatore Orbita 3D</h3><p>Orbite circolari ed ellittiche in 3D attorno a pianeti, stelle o buchi neri. Azione-reazione (baricentro), modalità a 3 corpi e animazione fluida a 60 FPS.</p></div>', unsafe_allow_html=True)
            if st.button("Apri Simulatore 3D", use_container_width=True, type="primary"):
                st.session_state.page = "🛰️ Simulatore Orbita 3D"
                st.rerun()

        with c2:
            st.markdown('<div class="menu-card"><h3>🚀 Trasferimento di Hohmann</h3><p>Calcola la manovra orbitale più efficiente tra due orbite circolari, con Δv₁, Δv₂, Δv totale e tempo di trasferimento.</p></div>', unsafe_allow_html=True)
            if st.button("Apri Calcolatore Hohmann", use_container_width=True, type="primary"):
                st.session_state.page = "🚀 Trasferimento di Hohmann"
                st.rerun()

        st.write("")
        c3, c4 = st.columns(2)
        with c3:
            st.markdown('<div class="menu-card"><h3>☄️ Velocità di Fuga & Impatto</h3><p>Simula la velocità di fuga nello spazio o la frenata retrograda che fa collassare il satellite sul pianeta, con animazione della traiettoria.</p></div>', unsafe_allow_html=True)
            if st.button("Apri Fuga & Impatto", use_container_width=True, type="primary"):
                st.session_state.page = "☄️ Velocità di Fuga & Impatto"
                st.rerun()

        with c4:
            st.markdown('<div class="menu-card"><h3>🌌 Problema dei Tre Corpi</h3><p>Simulazione dinamica caotica con integrazione numerica (Runge-Kutta 4) di tre corpi di massa simile che interagiscono gravitazionalmente.</p></div>', unsafe_allow_html=True)
            if st.button("Apri Problema dei Tre Corpi", use_container_width=True, type="primary"):
                st.session_state.page = "🌌 Problema dei Tre Corpi"
                st.rerun()

        st.markdown(
            '<div class="featured-card"><h3>🕳️ Novità: Relatività & Buchi Neri (Effetto Interstellar)</h3>'
            '<p>Esplora la Relatività Generale attorno a un buco nero di Schwarzschild: osserva la <b>precessione relativistica a rosetta</b>, '
            'l\'<b>Orizzonte degli Eventi</b>, la <b>Sfera Fotonica</b>, la caduta nel buco nero e la <b>dilatazione temporale</b> ("1 ora qui = X ore sulla Terra").</p></div>',
            unsafe_allow_html=True,
        )
        if st.button("🕳️ Apri Modulo Relatività & Buchi Neri", use_container_width=True, type="primary"):
            st.session_state.page = "🕳️ Relatività & Buchi Neri"
            st.rerun()

    # =========================================================================
    # PAGINA 1: SIMULATORE ORBITA 3D (ANIMAZIONE FLUIDA PLOTLY FRAMES)
    # =========================================================================
    elif st.session_state.page == "🛰️ Simulatore Orbita 3D":
        st.sidebar.subheader("🪐 Corpo Centrale")
        central_choice = st.sidebar.selectbox("Preset Corpo Centrale", list(CENTRAL_BODIES.keys()), index=0)
        if CENTRAL_BODIES[central_choice] is not None:
            def_mc, def_rc, central_color, def_hp, def_ha = CENTRAL_BODIES[central_choice]
        else:
            def_mc, def_rc, central_color, def_hp, def_ha = 5.972e24, 6371.0, "#155e8a", 420.0, 4500.0

        m_central = st.sidebar.number_input("Massa Corpo Centrale [kg]", min_value=1.0, value=float(def_mc), format="%.3e")
        r_central = st.sidebar.number_input("Raggio Corpo Centrale [km]", min_value=0.1, value=float(def_rc), format="%.2f")

        st.sidebar.subheader("🛸 Corpo Orbitante")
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

        st.sidebar.subheader("☀️ Terzo Corpo (Sistema a 3 Corpi)")
        enable_3body = st.sidebar.toggle("Attiva Terzo Corpo (es. Sole)", value=False)
        if enable_3body:
            m_third = st.sidebar.number_input("Massa 3° Corpo [kg]", min_value=1.0, value=1.989e30, format="%.3e")
            r_third_orbit = st.sidebar.number_input("Distanza orbita 3° Corpo [km]", min_value=1000.0, value=1.5e5, format="%.1e")
        else:
            m_third, r_third_orbit = 1.989e30, 1.5e5

        st.markdown('<div class="hero-title">🛰️ Simulatore Orbita 3D</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="physics-box"><b>💡 Cosa sta succedendo (Leggi di Keplero & Azione-Reazione):</b> '
            'Il satellite descrive un\'orbita chiusa attorno al <b>baricentro comune</b> (per la 3ª legge di Newton, anche il pianeta oscilla in proporzione alla massa del satellite). '
            'Per la 2ª legge di Keplero e l\'equazione <i>vis-viva</i>, il satellite accelera al <b>perigeo</b> (punto più vicino) e rallenta all\'<b>apogeo</b> (punto più lontano).</div>',
            unsafe_allow_html=True,
        )

        params = compute_orbit(hp, ha, r_central, m_central, m_sat)
        a, e = params["a"], params["e"]

        theta = np.linspace(0, 2 * np.pi, 240)
        r_orb = a * (1.0 - e**2) / (1.0 + e * np.cos(theta))
        ox, oy, oz = perifocal_to_eci(r_orb * np.cos(theta), r_orb * np.sin(theta), inc, raan, argp)

        m_tot = max(1.0, float(m_central)) + max(0.0, float(m_sat))
        f_central = float(m_sat) / m_tot
        f_sat = float(m_central) / m_tot

        if enable_3body:
            mu_3 = G_KM * (m_third + m_tot)
            T_3 = 2.0 * np.pi * np.sqrt(r_third_orbit**3 / mu_3)
            ratio_3 = min(max(params["T"] / T_3, 0.05), 0.5)
        else:
            T_3, ratio_3 = None, 0.0

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Tipo Orbita", "Circolare" if e < 0.01 else "Ellittica")
        c2.metric("Eccentricità (e)", f"{e:.4f}")
        c3.metric("Periodo (T)", format_time(params["T"]))
        c4.metric("v Perigeo", f"{params['vp']:,.2f} km/s")
        c5.metric("v Apogeo", f"{params['va']:,.2f} km/s")

        if params["rs"] > 0 and params["rp"] / params["rs"] < 100.0:
            ratio_rs = params["rp"] / params["rs"]
            if ratio_rs > 1.5:
                gamma_orb = 1.0 / np.sqrt(max(1e-6, 1.0 - 1.5 / ratio_rs))
                st.info(
                    f"⏳ **Effetto Relativistico rilevato** ($r_p = {ratio_rs:.2f}\\,R_s$): "
                    f"vicino al perigeo 1 ora a bordo corrisponde a **{gamma_orb:.3f} ore** sulla Terra! "
                    f"Apri il modulo **🕳️ Relatività & Buchi Neri** dal menu per vedere la precessione a rosetta."
                )

        ex, ey, ez, e_tex, e_cscale = build_planet_surface(central_choice, r_central)
        sat_marker_size = float(np.clip(8 + np.log10(max(r_sat_body, 0.01)) * 2.5, 7, 15))
        sat_symbol = "square" if "ISS" in sat_choice or "Satellite" in sat_choice else "circle"

        # Genera 60 frame fluidi per l'animazione client-side
        n_frames = 60
        frames = []
        for k in range(n_frames):
            nu_k = 2 * np.pi * k / n_frames
            r_k = a * (1.0 - e**2) / (1.0 + e * np.cos(nu_k))
            rx_k, ry_k, rz_k = perifocal_to_eci(r_k * np.cos(nu_k), r_k * np.sin(nu_k), inc, raan, argp)

            if enable_3body:
                nu3_k = nu_k * ratio_3
                bx_k, by_k, bz_k = r_third_orbit * np.cos(nu3_k), r_third_orbit * np.sin(nu3_k), 0.0
            else:
                bx_k, by_k, bz_k = 0.0, 0.0, 0.0

            sx_k, sy_k, sz_k = rx_k * f_sat + bx_k, ry_k * f_sat + by_k, rz_k * f_sat + bz_k
            cx_k, cy_k, cz_k = -rx_k * f_central + bx_k, -ry_k * f_central + by_k, -rz_k * f_central + bz_k

            frames.append(
                go.Frame(
                    data=[
                        go.Surface(x=ex + cx_k, y=ey + cy_k, z=ez + cz_k),
                        go.Scatter3d(x=[sx_k], y=[sy_k], z=[sz_k]),
                        go.Scatter3d(x=[cx_k, sx_k], y=[cy_k, sy_k], z=[cz_k, sz_k]),
                        go.Scatter3d(x=ox * f_sat + bx_k, y=oy * f_sat + by_k, z=oz * f_sat + bz_k),
                    ],
                    traces=[0, 1, 2, 3],
                )
            )

        fig = go.Figure(
            data=[
                go.Surface(x=ex, y=ey, z=ez, surfacecolor=e_tex, colorscale=e_cscale, cmin=0, cmax=1, showscale=False, opacity=0.98, name=central_choice, hoverinfo="skip"),
                go.Scatter3d(x=[ox[0] * f_sat], y=[oy[0] * f_sat], z=[oz[0] * f_sat], mode="markers", marker=dict(size=sat_marker_size, color=sat_color, symbol=sat_symbol, line=dict(color="#ffffff", width=1.5)), name=sat_choice),
                go.Scatter3d(x=[0, ox[0] * f_sat], y=[0, oy[0] * f_sat], z=[0, oz[0] * f_sat], mode="lines", line=dict(color="rgba(250, 204, 21, 0.55)", width=3), name="Asse Azione-Reazione"),
                go.Scatter3d(x=ox * f_sat, y=oy * f_sat, z=oz * f_sat, mode="lines", line=dict(color="#00e5ff", width=4), name="Orbita Satellite"),
            ],
            frames=frames,
        )

        # Anelli di Saturno o Disco di Accrescimento per Buco Nero
        if "Saturno" in central_choice:
            r_ang = np.linspace(0, 2 * np.pi, 120)
            for rr, col in [(r_central * 1.45, "#eab308"), (r_central * 1.85, "#fde047")]:
                fig.add_trace(go.Scatter3d(x=rr * np.cos(r_ang), y=rr * np.sin(r_ang), z=np.zeros_like(r_ang), mode="lines", line=dict(color=col, width=4), name="Anelli di Saturno"))
        elif "Buco Nero" in central_choice or "Sagittarius" in central_choice:
            r_ang = np.linspace(0, 2 * np.pi, 120)
            for rr, col in [(r_central * 1.8, "#f97316"), (r_central * 2.4, "#fbbf24")]:
                fig.add_trace(go.Scatter3d(x=rr * np.cos(r_ang), y=rr * np.sin(r_ang), z=np.zeros_like(r_ang), mode="lines", line=dict(color=col, width=4), name="Disco di Accrescimento"))

        if enable_3body:
            t3_ang = np.linspace(0, 2 * np.pi, 180)
            fig.add_trace(go.Scatter3d(x=r_third_orbit * np.cos(t3_ang), y=r_third_orbit * np.sin(t3_ang), z=np.zeros_like(t3_ang), mode="lines", line=dict(color="rgba(251, 191, 36, 0.45)", width=3, dash="dash"), name="Orbita 3° Corpo"))
            fig.add_trace(go.Scatter3d(x=[0], y=[0], z=[0], mode="markers", marker=dict(size=16, color="#fbbf24", line=dict(color="#f59e0b", width=3)), name="3° Corpo"))

        lim = (r_third_orbit + params["ra"]) * 1.1 if enable_3body else params["ra"] * 1.15
        fig.update_layout(
            template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            height=620, margin=dict(l=0, r=0, t=10, b=0),
            uirevision="constant",
            updatemenus=plotly_anim_buttons(),
            legend=dict(x=0.01, y=0.98, bgcolor="rgba(12, 18, 32, 0.8)"),
            scene=dict(
                xaxis=dict(range=[-lim, lim], title="X [km]", gridcolor="#1e293b", showbackground=False),
                yaxis=dict(range=[-lim, lim], title="Y [km]", gridcolor="#1e293b", showbackground=False),
                zaxis=dict(range=[-lim, lim], title="Z [km]", gridcolor="#1e293b", showbackground=False),
                aspectmode="data",
            ),
        )
        st.plotly_chart(fig, use_container_width=True)

    # =========================================================================
    # PAGINA 2: TRASFERIMENTO DI HOHMANN
    # =========================================================================
    elif st.session_state.page == "🚀 Trasferimento di Hohmann":
        st.markdown('<div class="hero-title">🚀 Trasferimento Orbitale di Hohmann</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="physics-box"><b>💡 Cosa sta succedendo (Manovra di Hohmann):</b> '
            'È il metodo più economico in termini di carburante (Δv) per passare tra due orbite circolari complanari. '
            'Il primo impulso <b>Δv₁</b> immette il satellite su un\'ellisse di trasferimento tangente a entrambe le orbite; arrivato all\'apogeo, il secondo impulso <b>Δv₂</b> circolarizza l\'orbita finale.</div>',
            unsafe_allow_html=True,
        )

        central_choice = st.sidebar.selectbox("Pianeta / Corpo Centrale", list(CENTRAL_BODIES.keys())[:-1], index=0)
        mc, rc, c_col, _, _ = CENTRAL_BODIES[central_choice]
        mu = G_KM * mc

        h1 = st.sidebar.number_input("Quota Orbita Iniziale h₁ [km]", min_value=50.0, value=400.0, step=50.0)
        h2 = st.sidebar.number_input("Quota Orbita Finale h₂ [km]", min_value=50.0, value=35786.0, step=100.0)

        r1, r2 = rc + h1, rc + h2
        a_trans = 0.5 * (r1 + r2)
        v1, v2 = np.sqrt(mu / r1), np.sqrt(mu / r2)
        v_trans_1 = np.sqrt(mu * (2.0 / r1 - 1.0 / a_trans))
        v_trans_2 = np.sqrt(mu * (2.0 / r2 - 1.0 / a_trans))

        dv1, dv2 = abs(v_trans_1 - v1), abs(v2 - v_trans_2)
        t_trans = np.pi * np.sqrt(a_trans**3 / mu)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Δv₁ (Partenza)", f"{dv1:.3f} km/s")
        c2.metric("Δv₂ (Arrivo)", f"{dv2:.3f} km/s")
        c3.metric("Δv Totale", f"{dv1 + dv2:.3f} km/s")
        c4.metric("Tempo Trasferimento", format_time(t_trans))

        ang = np.linspace(0, 2 * np.pi, 300)
        ang_half = np.linspace(0, np.pi, 200)
        e_trans = abs(r2 - r1) / (r1 + r2)
        r_t = a_trans * (1.0 - e_trans**2) / (1.0 + e_trans * np.cos(ang_half if r2 >= r1 else ang_half + np.pi))

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=rc * np.cos(ang), y=rc * np.sin(ang), fill="toself", fillcolor=c_col, line=dict(color="#38bdf8"), name=central_choice))
        fig.add_trace(go.Scatter(x=r1 * np.cos(ang), y=r1 * np.sin(ang), mode="lines", line=dict(color="#00e5ff", width=2.5), name=f"Orbita 1 ({h1:,.0f} km)"))
        fig.add_trace(go.Scatter(x=r2 * np.cos(ang), y=r2 * np.sin(ang), mode="lines", line=dict(color="#34d399", width=2.5), name=f"Orbita 2 ({h2:,.0f} km)"))
        fig.add_trace(go.Scatter(x=r_t * np.cos(ang_half), y=r_t * np.sin(ang_half), mode="lines", line=dict(color="#facc15", width=3.5, dash="dash"), name="Ellisse di Trasferimento"))

        lim = max(r1, r2) * 1.15
        fig.update_layout(
            template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            height=580, xaxis=dict(range=[-lim, lim], scaleanchor="y", scaleratio=1, gridcolor="#1e293b"),
            yaxis=dict(range=[-lim, lim], gridcolor="#1e293b"),
        )
        st.plotly_chart(fig, use_container_width=True)

    # =========================================================================
    # PAGINA 3: VELOCITÀ DI FUGA & IMPATTO (CON ANIMAZIONE)
    # =========================================================================
    elif st.session_state.page == "☄️ Velocità di Fuga & Impatto":
        st.markdown('<div class="hero-title">☄️ Velocità di Fuga & Traiettoria di Impatto</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="physics-box"><b>💡 Cosa sta succedendo (Energia Orbitale):</b> '
            'Se la velocità raggiunge la <b>velocità di fuga</b> (v<sub>esc</sub> = √(2μ/r)), l\'energia meccanica totale diventa ≥ 0 e il satellite sfugge per sempre su una traiettoria iperbolica. '
            'Se invece frena sotto la <b>soglia di impatto</b>, il perigeo scende sotto il raggio del pianeta causando la collisione.</div>',
            unsafe_allow_html=True,
        )

        central_choice = st.sidebar.selectbox("Pianeta / Corpo Centrale", list(CENTRAL_BODIES.keys())[:-1], index=0)
        mc, rc, c_col, _, _ = CENTRAL_BODIES[central_choice]
        mu = G_KM * mc

        h_curr = st.sidebar.number_input("Quota attuale del Satellite [km]", min_value=50.0, value=500.0, step=50.0)
        r_curr = rc + h_curr
        v_circ = np.sqrt(mu / r_curr)
        v_esc = np.sqrt(2.0 * mu / r_curr)
        a_imp = 0.5 * (r_curr + rc)
        v_impact_thresh = np.sqrt(mu * (2.0 / r_curr - 1.0 / a_imp))
        dv_deorbit = v_circ - v_impact_thresh

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Velocità Circolare", f"{v_circ:.2f} km/s")
        c2.metric("Velocità di Fuga", f"{v_esc:.2f} km/s")
        c3.metric("Soglia Impatto", f"≤ {v_impact_thresh:.2f} km/s")
        c4.metric("Frenata Impatto (Δv)", f"-{dv_deorbit:.2f} km/s")

        v_test = st.slider("Simula Velocità del Satellite [km/s]", 0.1, float(round(v_esc * 1.4, 2)), float(round(v_circ, 2)), step=0.05)

        ang = np.linspace(0, 2 * np.pi, 240)
        if v_test >= v_esc:
            st.success(f"🚀 **FUGA GRAVITAZIONALE!** Con {v_test:.2f} km/s il satellite esce dall'orbita per sempre.")
            e_hyp = (r_curr * v_test**2) / mu - 1.0
            p_hyp = r_curr * (1.0 + e_hyp)
            max_th = np.arccos(-1.0 / max(e_hyp, 1.05)) * 0.85
            th_traj = np.linspace(0, max_th, 80)
            r_traj = p_hyp / (1.0 + e_hyp * np.cos(th_traj))
            traj_col, traj_name = "#facc15", "Traiettoria di Fuga"
            lim = r_curr * 3.0
        elif v_test <= v_impact_thresh:
            st.error(f"💥 **IMPATTO SUL PIANETA!** Con {v_test:.2f} km/s il satellite collassa sulla superficie.")
            a_sub = 1.0 / (2.0 / r_curr - v_test**2 / mu)
            e_sub = abs(1.0 - r_curr / a_sub)
            th_s = np.linspace(0, np.pi, 120)
            r_s = a_sub * (1.0 - e_sub**2) / (1.0 + e_sub * np.cos(th_s))
            mask = r_s >= rc * 0.99
            th_traj, r_traj = th_s[mask], r_s[mask]
            traj_col, traj_name = "#f87171", "Traiettoria di Impatto"
            lim = r_curr * 1.4
        else:
            st.info("🛰️ **ORBITA STABILE** — Il satellite rimane legato gravitazionalmente al pianeta.")
            a_el = 1.0 / (2.0 / r_curr - v_test**2 / mu)
            e_el = abs(1.0 - r_curr / a_el)
            th_traj = np.linspace(0, 2 * np.pi, 80)
            r_traj = a_el * (1.0 - e_el**2) / (1.0 + e_el * np.cos(th_traj))
            traj_col, traj_name = "#00e5ff", "Orbita Chiusa"
            lim = max(r_traj) * 1.15

        tx, ty = r_traj * np.cos(th_traj), r_traj * np.sin(th_traj)
        frames = [go.Frame(data=[go.Scatter(x=[tx[i]], y=[ty[i]])], traces=[2]) for i in range(len(tx))]

        fig = go.Figure(
            data=[
                go.Scatter(x=rc * np.cos(ang), y=rc * np.sin(ang), fill="toself", fillcolor=c_col, line=dict(color="#38bdf8"), name=central_choice),
                go.Scatter(x=tx, y=ty, mode="lines", line=dict(color=traj_col, width=3), name=traj_name),
                go.Scatter(x=[tx[0]], y=[ty[0]], mode="markers", marker=dict(size=12, color="#ffffff", line=dict(color=traj_col, width=2)), name="Satellite"),
            ],
            frames=frames,
        )
        fig.update_layout(
            template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            height=540, updatemenus=plotly_anim_buttons(),
            xaxis=dict(range=[-lim, lim], scaleanchor="y", scaleratio=1, gridcolor="#1e293b"),
            yaxis=dict(range=[-lim, lim], gridcolor="#1e293b"),
        )
        st.plotly_chart(fig, use_container_width=True)

    # =========================================================================
    # PAGINA 4: PROBLEMA DEI TRE CORPI (RK4)
    # =========================================================================
    elif st.session_state.page == "🌌 Problema dei Tre Corpi":
        st.markdown('<div class="hero-title">🌌 Problema dei Tre Corpi (Dinamica Caotica)</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="physics-box"><b>💡 Cosa sta succedendo (Sistemi Caotici & RK4):</b> '
            'A differenza del problema a 2 corpi, con 3 masse simili non esiste una soluzione analitica chiusa: piccole variazioni nelle masse o nelle posizioni iniziali generano traiettorie completamente diverse (<b>caos deterministico</b>). '
            'Il simulatore risolve le equazioni di Newton passo dopo passo con il metodo numerico <b>Runge-Kutta 4 (RK4)</b>.</div>',
            unsafe_allow_html=True,
        )

        preset_3b = st.sidebar.selectbox(
            "Configurazione Iniziale",
            ["Figura a 8 (Stabile)", "Sistema Caotico (3 Stelle)", "Stella Binaria + Pianeta"],
        )
        m1 = st.sidebar.slider("Massa Corpo 1", 0.5, 3.0, 1.0, 0.1)
        m2 = st.sidebar.slider("Massa Corpo 2", 0.5, 3.0, 1.0, 0.1)
        m3 = st.sidebar.slider("Massa Corpo 3", 0.1, 3.0, 1.0 if preset_3b != "Stella Binaria + Pianeta" else 0.2, 0.1)
        steps = st.sidebar.slider("Durata simulazione (passi)", 150, 600, 300, 50)

        if preset_3b == "Figura a 8 (Stabile)":
            pos = np.array([[-0.97000436, 0.24308753], [0.97000436, -0.24308753], [0.0, 0.0]])
            vel = np.array([[0.46620368, 0.43236573], [0.46620368, 0.43236573], [-0.93240737, -0.86473146]])
        elif preset_3b == "Sistema Caotico (3 Stelle)":
            pos = np.array([[-1.0, 0.0], [1.0, 0.2], [0.1, 1.1]])
            vel = np.array([[0.2, 0.45], [-0.1, -0.4], [-0.15, 0.1]])
        else:
            pos = np.array([[-0.5, 0.0], [0.5, 0.0], [0.0, 2.2]])
            vel = np.array([[0.0, -0.6], [0.0, 0.6], [0.85, 0.0]])

        masses = np.array([m1, m2, m3])
        dt = 0.025

        def acc(p):
            a_out = np.zeros_like(p)
            for i in range(3):
                for j in range(3):
                    if i != j:
                        diff = p[j] - p[i]
                        dist = np.sqrt(np.sum(diff**2) + 0.02)
                        a_out[i] += masses[j] * diff / (dist**3)
            return a_out

        traj = np.zeros((steps, 3, 2))
        p_curr, v_curr = pos.copy(), vel.copy()
        for s in range(steps):
            traj[s] = p_curr
            k1v, k1p = acc(p_curr), v_curr
            k2v, k2p = acc(p_curr + 0.5 * dt * k1p), v_curr + 0.5 * dt * k1v
            k3v, k3p = acc(p_curr + 0.5 * dt * k2p), v_curr + 0.5 * dt * k2v
            k4v, k4p = acc(p_curr + dt * k3p), v_curr + dt * k3v
            p_curr += (dt / 6.0) * (k1p + 2 * k2p + 2 * k3p + k4p)
            v_curr += (dt / 6.0) * (k1v + 2 * k2v + 2 * k3v + k4v)

        colors = ["#00e5ff", "#fb923c", "#a78bfa"]
        stride = max(1, steps // 75)
        frames = []
        for idx in range(0, steps, stride):
            frames.append(
                go.Frame(
                    data=[
                        go.Scatter(x=traj[:idx+1, 0, 0], y=traj[:idx+1, 0, 1]),
                        go.Scatter(x=traj[:idx+1, 1, 0], y=traj[:idx+1, 1, 1]),
                        go.Scatter(x=traj[:idx+1, 2, 0], y=traj[:idx+1, 2, 1]),
                        go.Scatter(x=[traj[idx, 0, 0]], y=[traj[idx, 0, 1]]),
                        go.Scatter(x=[traj[idx, 1, 0]], y=[traj[idx, 1, 1]]),
                        go.Scatter(x=[traj[idx, 2, 0]], y=[traj[idx, 2, 1]]),
                    ],
                    traces=[0, 1, 2, 3, 4, 5],
                )
            )

        fig = go.Figure(
            data=[
                go.Scatter(x=traj[:, 0, 0], y=traj[:, 0, 1], mode="lines", line=dict(color=colors[0], width=2), name="Scia Corpo 1"),
                go.Scatter(x=traj[:, 1, 0], y=traj[:, 1, 1], mode="lines", line=dict(color=colors[1], width=2), name="Scia Corpo 2"),
                go.Scatter(x=traj[:, 2, 0], y=traj[:, 2, 1], mode="lines", line=dict(color=colors[2], width=2), name="Scia Corpo 3"),
                go.Scatter(x=[traj[0, 0, 0]], y=[traj[0, 0, 1]], mode="markers", marker=dict(size=12, color=colors[0]), name="Corpo 1"),
                go.Scatter(x=[traj[0, 1, 0]], y=[traj[0, 1, 1]], mode="markers", marker=dict(size=12, color=colors[1]), name="Corpo 2"),
                go.Scatter(x=[traj[0, 2, 0]], y=[traj[0, 2, 1]], mode="markers", marker=dict(size=12, color=colors[2]), name="Corpo 3"),
            ],
            frames=frames,
        )
        lim = max(2.5, float(np.max(np.abs(traj))) * 1.1)
        fig.update_layout(
            template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            height=600, updatemenus=plotly_anim_buttons(),
            xaxis=dict(range=[-lim, lim], scaleanchor="y", scaleratio=1, gridcolor="#1e293b"),
            yaxis=dict(range=[-lim, lim], gridcolor="#1e293b"),
        )
        st.plotly_chart(fig, use_container_width=True)

    # =========================================================================
    # PAGINA 5: RELATIVITÀ & BUCHI NERI (EFFETTO INTERSTELLAR)
    # =========================================================================
    elif st.session_state.page == "🕳️ Relatività & Buchi Neri":
        st.markdown('<div class="hero-title">🕳️ Relatività Generale & Buchi Neri</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="physics-box"><b>💡 Cosa sta succedendo (Metrica di Schwarzschild & Effetto Interstellar):</b> '
            'Vicino a un buco nero la gravità curva lo spazio-tempo in modo estremo: l\'orbita non si chiude come un\'ellisse di Newton, ma precede disegnando una <b>rosetta relativistica</b>, '
            'e il tempo scorre più lentamente rispetto alla Terra (<b>dilatazione temporale</b>: dτ/dt = (1 − R<sub>s</sub>/r) / E). '
            '<i>Nota: attorno a un buco nero rotante (Kerr, come Gargantua) orbite stabili ancora più vicine all\'orizzonte amplificano ulteriormente questo effetto!</i></div>',
            unsafe_allow_html=True,
        )

        bh_presets = {
            "Buco Nero Stellare (10 M☉)": 10.0,
            "Sagittarius A* (4.3 milioni M☉)": 4.3e6,
            "Gargantua (100 milioni M☉ — Interstellar)": 1.0e8,
            "Personalizzato": None,
        }
        bh_choice = st.sidebar.selectbox("Preset Buco Nero", list(bh_presets.keys()), index=2)
        if bh_presets[bh_choice] is not None:
            m_suns = bh_presets[bh_choice]
        else:
            m_suns = st.sidebar.number_input("Massa [Masse Solari M☉]", min_value=1.0, value=100.0, format="%.2e")

        m_bh_kg = m_suns * 1.989e30
        rs_km = (2.0 * G_KM * m_bh_kg) / (C_KM ** 2)

        rp_rs = st.sidebar.slider("Distanza Periapside [R_s]", 2.4, 20.0, 5.2, step=0.2)
        ecc_factor = st.sidebar.slider("Eccentricità Relativistica", 0.05, 0.85, 0.45, step=0.05)
        vel_mult = st.sidebar.slider("Moltiplicatore Velocità (<1 = cattura, >1 = fuga)", 0.70, 1.30, 1.00, step=0.02)
        n_revs = st.sidebar.slider("Numero di orbite simulate", 2, 10, 5, step=1)

        res = integrate_schwarzschild_orbit(rp_rs, ecc_factor, vel_mult, n_revs)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Raggio di Schwarzschild (R_s)", f"{rs_km:,.1f} km")
        c2.metric("1 ora a bordo (Periapside) =", f"{res['dt_dtau_p']:.3f} h sulla Terra")
        c3.metric("Precessione per Orbita", f"+{res['precession_deg']:.1f}°" if res["precession_deg"] > 0 else "N/A")
        if res["status"] == "capture":
            c4.metric("Esito Traiettoria", "🕳️ Cattura (Orizzonte)")
            st.error("🕳️ **INGHIOTTITO DAL BUCO NERO!** La sonda ha perso la barriera centrifuga e ha attraversato l'Orizzonte degli Eventi (1.0 R_s).")
        elif res["status"] == "escape":
            c4.metric("Esito Traiettoria", "🚀 Fuga Relativistica")
            st.success("🚀 **FUGA RELATIVISTICA!** Energia sufficiente per sfuggire all'attrazione del buco nero dopo una forte deflessione.")
        else:
            c4.metric("Esito Traiettoria", "✨ Orbita a Rosetta")

        # Coordinate traiettoria in unità R_s
        phi_arr, r_arr = res["phi"], res["r"]
        rx = r_arr * np.cos(phi_arr)
        ry = r_arr * np.sin(phi_arr)

        # Confronto con ellisse newtoniana classica (r_min, r_max)
        ang = np.linspace(0, 2 * np.pi, 200)
        e_newt = (res["r_max"] - res["r_min"]) / max(1e-6, res["r_max"] + res["r_min"])
        p_newt = res["r_min"] * (1.0 + e_newt)
        r_newt = p_newt / (1.0 + e_newt * np.cos(ang))

        # Animazione fluida Plotly (~80 frame, includendo sempre l'ultimo punto)
        stride = max(1, len(rx) // 80)
        frame_indices = list(range(0, len(rx), stride))
        if frame_indices[-1] != len(rx) - 1:
            frame_indices.append(len(rx) - 1)
        frames = [
            go.Frame(
                data=[
                    go.Scatter(x=rx[: i + 1], y=ry[: i + 1]),
                    go.Scatter(x=[rx[i]], y=[ry[i]]),
                ],
                traces=[4, 5],
            )
            for i in frame_indices
        ]

        fig = go.Figure(
            data=[
                # Orizzonte degli Eventi (1.0 R_s)
                go.Scatter(x=np.cos(ang), y=np.sin(ang), fill="toself", fillcolor="#020617", line=dict(color="#f97316", width=2.5), name="Orizzonte Eventi (1 R_s)"),
                # Sfera Fotonica (1.5 R_s)
                go.Scatter(x=1.5 * np.cos(ang), y=1.5 * np.sin(ang), mode="lines", line=dict(color="#fbbf24", width=1.5, dash="dot"), name="Sfera Fotonica (1.5 R_s)"),
                # ISCO (3.0 R_s)
                go.Scatter(x=3.0 * np.cos(ang), y=3.0 * np.sin(ang), mode="lines", line=dict(color="#38bdf8", width=1.2, dash="dash"), name="ISCO (3.0 R_s)"),
                # Ellisse Newtoniana di riferimento
                go.Scatter(x=r_newt * np.cos(ang), y=r_newt * np.sin(ang), mode="lines", line=dict(color="rgba(148, 163, 184, 0.35)", width=1.5, dash="dot"), name="Ellisse Newtoniana"),
                # Traiettoria Relativistica a Rosetta
                go.Scatter(x=rx, y=ry, mode="lines", line=dict(color="#c084fc", width=2.5), name="Orbita Relativistica (GR)"),
                # Sonda
                go.Scatter(x=[rx[0]], y=[ry[0]], mode="markers", marker=dict(size=11, color="#facc15", line=dict(color="#ffffff", width=1.5)), name="Sonda"),
            ],
            frames=frames,
        )

        max_coord = max(float(np.max(np.abs(rx))), float(np.max(np.abs(ry)))) * 1.12
        lim = min(max_coord, 45.0) if res["status"] == "escape" else max_coord
        fig.update_layout(
            template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            height=600, updatemenus=plotly_anim_buttons(),
            legend=dict(x=0.01, y=0.99, bgcolor="rgba(10, 15, 28, 0.8)"),
            xaxis=dict(range=[-lim, lim], title="X [R_s]", scaleanchor="y", scaleratio=1, gridcolor="#1e293b"),
            yaxis=dict(range=[-lim, lim], title="Y [R_s]", gridcolor="#1e293b"),
        )
        st.plotly_chart(fig, use_container_width=True)

        with st.expander("⏳ Confronto Orologi & Dettagli Relativistici"):
            d1, d2, d3 = st.columns(3)
            d1.write(f"**Massa Buco Nero:** {m_suns:,.2e} M☉")
            d1.write(f"**Energia Relativistica (E/mc²):** {res['E_rel']:.5f}")
            d2.write(f"**Periapside (r_min):** {res['r_min']:.2f} R_s ({res['r_min'] * rs_km:,.0f} km)")
            d2.write(f"**Dilatazione al Periapside:** {res['dt_dtau_p']:.4f}×")
            d3.write(f"**Apoapside (r_max):** {res['r_max']:.2f} R_s")
            d3.write(f"**Dilatazione all'Apoapside:** {res['dt_dtau_a']:.4f}×")

except Exception as exc:
    error_trace = traceback.format_exc()
    st.error(f"⚠️ Si è verificato un errore: {exc}")

elapsed_ms = (time.perf_counter() - t_start) * 1000.0
if debug_mode:
    st.divider()
    st.subheader("🛠️ Pannello Debug & Diagnostica")
    d1, d2 = st.columns(2)
    d1.metric("Tempo di calcolo", f"{elapsed_ms:.1f} ms")
    d2.metric("Stato Sistema", "ERRORE" if error_trace else "OK")
    if error_trace:
        st.code(error_trace, language="python")
