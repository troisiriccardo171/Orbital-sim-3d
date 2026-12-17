"""
Orbital Sim 3D — Mission Control Suite (Streamlit + Plotly)
===========================================================
Suite interattiva di meccanica orbitale con menu iniziale:
1. Simulatore Orbita 3D (2 corpi / 3 corpi + animazione)
2. Trasferimento di Hohmann (calcolo Δv e visualizzazione)
3. Velocità di Fuga & Traiettoria di Impatto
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
        background: radial-gradient(circle at 20% 20%, #10192b 0%, #070b14 75%);
        color: #e6edf3;
    }
    section[data-testid="stSidebar"] {
        background-color: #0b111e;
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
        font-size: 2.3rem;
        font-weight: 800;
        background: linear-gradient(90deg, #00e5ff, #38bdf8, #818cf8);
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
        background: linear-gradient(145deg, rgba(20, 30, 50, 0.85), rgba(10, 15, 28, 0.95));
        border: 1px solid rgba(56, 189, 248, 0.25);
        border-radius: 16px;
        padding: 22px;
        margin-bottom: 14px;
        box-shadow: 0 8px 28px rgba(0, 0, 0, 0.4);
    }
    .menu-card h3 {
        margin-top: 0;
        color: #38bdf8;
    }
    .menu-card p {
        color: #cbd5e1;
        font-size: 0.92rem;
        line-height: 1.5;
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
def build_sphere_mesh(radius: float, n_lat: int = 28, n_lon: int = 56):
    u = np.linspace(0, 2 * np.pi, n_lon)
    v = np.linspace(0, np.pi, n_lat)
    x = radius * np.outer(np.cos(u), np.sin(v))
    y = radius * np.outer(np.sin(u), np.sin(v))
    z = radius * np.outer(np.ones_like(u), np.cos(v))
    return x, y, z


def format_time(t_sec: float) -> str:
    if t_sec > 86400 * 2:
        return f"{t_sec / 86400.0:.1f} giorni"
    if t_sec > 3600:
        return f"{t_sec / 3600.0:.2f} ore"
    return f"{t_sec / 60.0:.1f} min"


# --- STATO NAVIGAZIONE ---
PAGES = [
    "🏠 Menu Iniziale",
    "🛰️ Simulatore Orbita 3D",
    "🚀 Trasferimento di Hohmann",
    "☄️ Velocità di Fuga & Impatto",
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

        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown(
                """
                <div class="menu-card">
                    <h3>🛰️ Simulatore Orbita 3D</h3>
                    <p>Visualizza orbite circolari ed ellittiche in 3D attorno a pianeti, stelle o buchi neri.
                    Include il principio di azione-reazione (baricentro comune), modalità a 3 corpi e animazione temporale.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if st.button("Apri Simulatore 3D", use_container_width=True, type="primary"):
                st.session_state.page = "🛰️ Simulatore Orbita 3D"
                st.rerun()

        with col2:
            st.markdown(
                """
                <div class="menu-card">
                    <h3>🚀 Trasferimento di Hohmann</h3>
                    <p>Calcola la manovra orbitale più efficiente per passare da un'orbita circolare a un'altra
                    (es. da LEO a GEO), con Δv₁, Δv₂, Δv totale e tempo di trasferimento.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if st.button("Apri Calcolatore Hohmann", use_container_width=True, type="primary"):
                st.session_state.page = "🚀 Trasferimento di Hohmann"
                st.rerun()

        with col3:
            st.markdown(
                """
                <div class="menu-card">
                    <h3>☄️ Velocità di Fuga & Impatto</h3>
                    <p>Scopri la velocità necessaria per sfuggire per sempre alla gravità di un pianeta
                    oppure la frenata (Δv retrogrado) che fa collassare il satellite sulla superficie.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if st.button("Apri Fuga & Impatto", use_container_width=True, type="primary"):
                st.session_state.page = "☄️ Velocità di Fuga & Impatto"
                st.rerun()

    # =========================================================================
    # PAGINA 1: SIMULATORE ORBITA 3D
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
        nu_deg = st.sidebar.slider("Posizione Satellite (ν) [°]", 0.0, 360.0, 45.0, step=1.0)

        st.sidebar.subheader("☀️ Terzo Corpo & Animazione")
        enable_3body = st.sidebar.toggle("Attiva Terzo Corpo (es. Sole)", value=False)
        if enable_3body:
            m_third = st.sidebar.number_input("Massa 3° Corpo [kg]", min_value=1.0, value=1.989e30, format="%.3e")
            r_third_orbit = st.sidebar.number_input("Distanza orbita 3° Corpo [km]", min_value=1000.0, value=5.0e5, format="%.1e")
        else:
            m_third, r_third_orbit = 1.989e30, 5.0e5

        animate_mode = st.sidebar.toggle("▶️ Avvia Animazione", value=False)
        anim_speed = st.sidebar.slider("Velocità animazione", 0.5, 10.0, 2.0, step=0.5)

        if "sim_nu" not in st.session_state:
            st.session_state.sim_nu = float(nu_deg)
        if "sim_nu3" not in st.session_state:
            st.session_state.sim_nu3 = 0.0

        st.markdown('<div class="hero-title">🛰️ Simulatore Orbita 3D</div>', unsafe_allow_html=True)
        params = compute_orbit(hp, ha, r_central, m_central, m_sat)
        a, e = params["a"], params["e"]

        theta = np.linspace(0, 2 * np.pi, 360)
        r_orb = a * (1.0 - e**2) / (1.0 + e * np.cos(theta))
        ox, oy, oz = perifocal_to_eci(r_orb * np.cos(theta), r_orb * np.sin(theta), inc, raan, argp)

        active_nu_deg = st.session_state.sim_nu if animate_mode else nu_deg
        nu = np.radians(active_nu_deg)
        r_pos = a * (1.0 - e**2) / (1.0 + e * np.cos(nu))
        rx_rel, ry_rel, rz_rel = perifocal_to_eci(r_pos * np.cos(nu), r_pos * np.sin(nu), inc, raan, argp)

        m_tot = max(1.0, float(m_central)) + max(0.0, float(m_sat))
        f_central = float(m_sat) / m_tot
        f_sat = float(m_central) / m_tot

        if enable_3body:
            mu_3 = G_KM * (m_third + m_tot)
            T_3 = 2.0 * np.pi * np.sqrt(r_third_orbit**3 / mu_3)
            nu3_rad = np.radians(st.session_state.sim_nu3)
            bx, by, bz = r_third_orbit * np.cos(nu3_rad), r_third_orbit * np.sin(nu3_rad), 0.0
        else:
            T_3 = None
            bx, by, bz = 0.0, 0.0, 0.0

        ox_sat, oy_sat, oz_sat = ox * f_sat + bx, oy * f_sat + by, oz * f_sat + bz
        ox_cen, oy_cen, oz_cen = -ox * f_central + bx, -oy * f_central + by, -oz * f_central + bz
        sx, sy, sz = rx_rel * f_sat + bx, ry_rel * f_sat + by, rz_rel * f_sat + bz
        cx, cy, cz = -rx_rel * f_central + bx, -ry_rel * f_central + by, -rz_rel * f_central + bz

        v_rel = np.sqrt(params["mu"] * (2.0 / r_pos - 1.0 / a))
        v_sat = v_rel * f_sat
        alt_sat = r_pos - r_central

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Tipo Orbita", "Circolare" if e < 0.01 else "Ellittica")
        c2.metric("Eccentricità (e)", f"{e:.4f}")
        c3.metric("Periodo (T)", format_time(params["T"]))
        c4.metric("Quota Satellite", f"{alt_sat:,.0f} km")
        c5.metric("Velocità Istantanea", f"{v_sat:,.2f} km/s")

        ex, ey, ez = build_sphere_mesh(r_central)
        fig = go.Figure()
        fig.add_trace(go.Surface(x=ex + cx, y=ey + cy, z=ez + cz, colorscale=[[0, central_color], [1, central_color]], showscale=False, opacity=0.96, name=central_choice, hoverinfo="skip"))
        fig.add_trace(go.Scatter3d(x=[bx], y=[by], z=[bz], mode="markers", marker=dict(size=6, color="#ffffff", symbol="cross"), name="Baricentro"))

        if enable_3body:
            t3_ang = np.linspace(0, 2 * np.pi, 240)
            fig.add_trace(go.Scatter3d(x=r_third_orbit * np.cos(t3_ang), y=r_third_orbit * np.sin(t3_ang), z=np.zeros_like(t3_ang), mode="lines", line=dict(color="rgba(251, 191, 36, 0.45)", width=3, dash="dash"), name="Orbita 3° Corpo"))
            fig.add_trace(go.Scatter3d(x=[0], y=[0], z=[0], mode="markers", marker=dict(size=18, color="#fbbf24", line=dict(color="#f59e0b", width=3)), name="3° Corpo"))

        fig.add_trace(go.Scatter3d(x=ox_sat, y=oy_sat, z=oz_sat, mode="lines", line=dict(color="#00e5ff", width=5), name="Orbita Satellite"))
        if f_central > 1e-4:
            fig.add_trace(go.Scatter3d(x=ox_cen, y=oy_cen, z=oz_cen, mode="lines", line=dict(color="#fb923c", width=3, dash="dash"), name="Orbita Corpo Centrale"))
        fig.add_trace(go.Scatter3d(x=[cx, sx], y=[cy, sy], z=[cz, sz], mode="lines", line=dict(color="rgba(250, 204, 21, 0.55)", width=3), name="Asse Azione-Reazione"))

        sat_marker_size = float(np.clip(8 + np.log10(max(r_sat_body, 0.01)) * 2.5, 7, 16))
        fig.add_trace(go.Scatter3d(x=[sx], y=[sy], z=[sz], mode="markers", marker=dict(size=sat_marker_size, color=sat_color, line=dict(color="#ffffff", width=1.5)), name=sat_choice))

        lim = (r_third_orbit + params["ra"]) * 1.1 if enable_3body else params["ra"] * 1.15
        fig.update_layout(
            template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            height=620, margin=dict(l=0, r=0, t=10, b=0),
            legend=dict(x=0.01, y=0.98, bgcolor="rgba(12, 18, 32, 0.8)"),
            scene=dict(
                xaxis=dict(range=[-lim, lim], title="X [km]", gridcolor="#1e293b", showbackground=False),
                yaxis=dict(range=[-lim, lim], title="Y [km]", gridcolor="#1e293b", showbackground=False),
                zaxis=dict(range=[-lim, lim], title="Z [km]", gridcolor="#1e293b", showbackground=False),
                aspectmode="cube",
            ),
        )
        st.plotly_chart(fig, use_container_width=True)

        if animate_mode:
            st.session_state.sim_nu = (st.session_state.sim_nu + 4.0 * anim_speed) % 360.0
            if enable_3body and T_3 is not None and T_3 > 0:
                ratio = min(max(params["T"] / T_3, 0.02), 2.0)
                st.session_state.sim_nu3 = (st.session_state.sim_nu3 + 4.0 * anim_speed * ratio) % 360.0
            time.sleep(0.06)
            st.rerun()

    # =========================================================================
    # PAGINA 2: TRASFERIMENTO DI HOHMANN
    # =========================================================================
    elif st.session_state.page == "🚀 Trasferimento di Hohmann":
        st.markdown('<div class="hero-title">🚀 Trasferimento Orbitale di Hohmann</div>', unsafe_allow_html=True)
        st.markdown('<div class="hero-sub">Calcola i due impulsi Δv₁ e Δv₂ per passare da un\'orbita circolare a un\'altra.</div>', unsafe_allow_html=True)

        central_choice = st.sidebar.selectbox("Pianeta / Corpo Centrale", list(CENTRAL_BODIES.keys())[:-1], index=0)
        mc, rc, c_col, _, _ = CENTRAL_BODIES[central_choice]
        mu = G_KM * mc

        h1 = st.sidebar.number_input("Quota Orbita Iniziale h₁ [km]", min_value=50.0, value=400.0, step=50.0)
        h2 = st.sidebar.number_input("Quota Orbita Finale h₂ [km]", min_value=50.0, value=35786.0, step=100.0)

        r1, r2 = rc + h1, rc + h2
        a_trans = 0.5 * (r1 + r2)
        v1 = np.sqrt(mu / r1)
        v2 = np.sqrt(mu / r2)
        v_trans_1 = np.sqrt(mu * (2.0 / r1 - 1.0 / a_trans))
        v_trans_2 = np.sqrt(mu * (2.0 / r2 - 1.0 / a_trans))

        dv1 = abs(v_trans_1 - v1)
        dv2 = abs(v2 - v_trans_2)
        dv_tot = dv1 + dv2
        t_trans = np.pi * np.sqrt(a_trans**3 / mu)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Δv₁ (Impulso Partenza)", f"{dv1:.3f} km/s")
        c2.metric("Δv₂ (Impulso Arrivo)", f"{dv2:.3f} km/s")
        c3.metric("Δv Totale", f"{dv_tot:.3f} km/s")
        c4.metric("Tempo di Trasferimento", format_time(t_trans))

        # Grafico 2D interattivo Plotly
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
    # PAGINA 3: VELOCITÀ DI FUGA & IMPATTO
    # =========================================================================
    elif st.session_state.page == "☄️ Velocità di Fuga & Impatto":
        st.markdown('<div class="hero-title">☄️ Velocità di Fuga & Traiettoria di Impatto</div>', unsafe_allow_html=True)
        st.markdown('<div class="hero-sub">Calcola la velocità per sfuggire alla gravità o per collassare sul pianeta.</div>', unsafe_allow_html=True)

        central_choice = st.sidebar.selectbox("Pianeta / Corpo Centrale", list(CENTRAL_BODIES.keys())[:-1], index=0)
        mc, rc, c_col, _, _ = CENTRAL_BODIES[central_choice]
        mu = G_KM * mc

        h_curr = st.sidebar.number_input("Quota attuale del Satellite [km]", min_value=50.0, value=500.0, step=50.0)
        r_curr = rc + h_curr
        v_circ = np.sqrt(mu / r_curr)
        v_esc = np.sqrt(2.0 * mu / r_curr)

        # Velocità massima all'apogeo per avere perigeo <= rc (impatto!)
        a_imp = 0.5 * (r_curr + rc)
        v_impact_thresh = np.sqrt(mu * (2.0 / r_curr - 1.0 / a_imp))
        dv_deorbit = v_circ - v_impact_thresh

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Velocità Circolare", f"{v_circ:.2f} km/s")
        c2.metric("Velocità di Fuga", f"{v_esc:.2f} km/s")
        c3.metric("Soglia Impatto", f"≤ {v_impact_thresh:.2f} km/s")
        c4.metric("Frenata per Impatto (Δv)", f"-{dv_deorbit:.2f} km/s")

        v_test = st.slider("Simula Velocità del Satellite [km/s]", 0.1, float(round(v_esc * 1.4, 2)), float(round(v_circ, 2)), step=0.05)

        ang = np.linspace(0, 2 * np.pi, 300)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=rc * np.cos(ang), y=rc * np.sin(ang), fill="toself", fillcolor=c_col, line=dict(color="#38bdf8"), name=central_choice))

        if v_test >= v_esc:
            st.success(f"🚀 **FUGA GRAVITAZIONALE!** Con {v_test:.2f} km/s (≥ {v_esc:.2f} km/s) il satellite esce dall'orbita per sempre.")
            e_hyp = (r_curr * v_test**2) / mu - 1.0
            p_hyp = r_curr * (1.0 + e_hyp)
            max_th = np.arccos(-1.0 / max(e_hyp, 1.05)) * 0.85
            th_h = np.linspace(-max_th, max_th, 250)
            r_h = p_hyp / (1.0 + e_hyp * np.cos(th_h))
            fig.add_trace(go.Scatter(x=r_h * np.cos(th_h), y=r_h * np.sin(th_h), mode="lines", line=dict(color="#facc15", width=3.5), name="Traiettoria di Fuga"))
            lim = r_curr * 3.0
        elif v_test <= v_impact_thresh:
            st.error(f"💥 **IMPATTO SUL PIANETA!** Con {v_test:.2f} km/s (≤ {v_impact_thresh:.2f} km/s) il perigeo scende sotto la superficie.")
            a_sub = 1.0 / (2.0 / r_curr - v_test**2 / mu)
            e_sub = 1.0 - r_curr / a_sub if a_sub < r_curr else (r_curr / a_sub - 1.0)
            th_s = np.linspace(0, np.pi, 200)
            r_s = a_sub * (1.0 - e_sub**2) / (1.0 + e_sub * np.cos(th_s))
            mask = r_s >= rc * 0.98
            fig.add_trace(go.Scatter(x=r_s[mask] * np.cos(th_s[mask]), y=r_s[mask] * np.sin(th_s[mask]), mode="lines", line=dict(color="#f87171", width=3.5), name="Traiettoria di Impatto"))
            lim = r_curr * 1.4
        else:
            st.info(f"🛰️ **ORBITA STABILE** — Il satellite rimane legato gravitazionalmente al pianeta.")
            a_el = 1.0 / (2.0 / r_curr - v_test**2 / mu)
            e_el = abs(1.0 - r_curr / a_el)
            r_el = a_el * (1.0 - e_el**2) / (1.0 + e_el * np.cos(ang))
            fig.add_trace(go.Scatter(x=r_el * np.cos(ang), y=r_el * np.sin(ang), mode="lines", line=dict(color="#00e5ff", width=3), name="Orbita Chiusa"))
            lim = max(r_el) * 1.15

        fig.update_layout(
            template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            height=540, xaxis=dict(range=[-lim, lim], scaleanchor="y", scaleratio=1, gridcolor="#1e293b"),
            yaxis=dict(range=[-lim, lim], gridcolor="#1e293b"),
        )
        st.plotly_chart(fig, use_container_width=True)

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
