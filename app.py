"""
Simulatore Orbitale 3D — Interfaccia Web (Streamlit + Plotly)
=============================================================
Visualizzazione 3D interattiva di orbite kepleriane circolari ed ellittiche
con tema aerospaziale, validazione parametri e pannello di debug integrato.
"""

import time
import traceback
import numpy as np
import plotly.graph_objects as go
import streamlit as st

# Costanti fisiche terrestri
R_EARTH = 6371.0          # Raggio medio terrestre [km]
MU_EARTH = 398600.4418    # Parametro gravitazionale standard [km^3 / s^2]

st.set_page_config(
    page_title="Orbital Sim 3D — Mission Control",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Stile CSS aerospaziale moderno (glassmorphism + accenti ciano)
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


def compute_orbit(hp_km: float, ha_km: float) -> dict:
    """Calcola i parametri orbitali principali con validazione di sicurezza."""
    hp_safe = max(100.0, float(hp_km))
    ha_safe = max(100.0, float(ha_km))

    rp = R_EARTH + min(hp_safe, ha_safe)
    ra = R_EARTH + max(hp_safe, ha_safe)
    a = 0.5 * (rp + ra)
    e = (ra - rp) / (ra + rp)
    e = min(max(e, 0.0), 0.9999)  # Evita singolarità paraboliche

    T = 2.0 * np.pi * np.sqrt(a**3 / MU_EARTH)
    vp = np.sqrt(MU_EARTH * (2.0 / rp - 1.0 / a))
    va = np.sqrt(MU_EARTH * (2.0 / ra - 1.0 / a))
    energy = -MU_EARTH / (2.0 * a)

    return {
        "rp": rp, "ra": ra,
        "hp": rp - R_EARTH, "ha": ra - R_EARTH,
        "a": a, "e": e, "T": T,
        "vp": vp, "va": va, "energy": energy,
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
def build_sphere_mesh(radius: float, n_lat: int = 32, n_lon: int = 64):
    """Genera e mette in cache la mesh 3D della Terra per evitare rallentamenti."""
    u = np.linspace(0, 2 * np.pi, n_lon)
    v = np.linspace(0, np.pi, n_lat)
    x = radius * np.outer(np.cos(u), np.sin(v))
    y = radius * np.outer(np.sin(u), np.sin(v))
    z = radius * np.outer(np.ones_like(u), np.cos(v))
    return x, y, z


# --- SIDEBAR: Controlli ---
st.sidebar.title("🛰️ Mission Control")

presets = {
    "Personalizzata": None,
    "ISS (LEO ~420 km, 51.6°)": (420.0, 420.0, 51.6, 0.0, 0.0),
    "GPS (MEO ~20200 km, 55°)": (20200.0, 20200.0, 55.0, 40.0, 0.0),
    "GEO (~35786 km, 0°)": (35786.0, 35786.0, 0.0, 0.0, 0.0),
    "Molniya (Ellittica, 63.4°)": (500.0, 39800.0, 63.4, 90.0, 270.0),
    "Orbita Polare (LEO, 90°)": (600.0, 600.0, 90.0, 0.0, 0.0),
}

selected_preset = st.sidebar.selectbox("Preset Missione", list(presets.keys()))
if presets[selected_preset] is not None:
    def_hp, def_ha, def_inc, def_raan, def_argp = presets[selected_preset]
else:
    def_hp, def_ha, def_inc, def_raan, def_argp = 420.0, 4500.0, 35.0, 30.0, 20.0

hp = st.sidebar.slider("Quota Perigeo [km]", 160.0, 36000.0, def_hp, step=20.0)
ha = st.sidebar.slider("Quota Apogeo [km]", 160.0, 40000.0, def_ha, step=20.0)
inc = st.sidebar.slider("Inclinazione i [°]", 0.0, 180.0, def_inc, step=0.5)
raan = st.sidebar.slider("Nodo Ascendente Ω [°]", 0.0, 360.0, def_raan, step=1.0)
argp = st.sidebar.slider("Argomento del Perigeo ω [°]", 0.0, 360.0, def_argp, step=1.0)
nu_deg = st.sidebar.slider("Posizione Satellite (ν) [°]", 0.0, 360.0, 45.0, step=1.0)

st.sidebar.divider()
debug_mode = st.sidebar.toggle("🛠️ Modalità Debug", value=False)

# --- HEADER ---
st.markdown('<div class="hero-title">🛰️ Orbital Sim 3D — Mission Control</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="hero-sub">Simulatore kepleriano interattivo per orbite circolari ed ellittiche nello spazio 3D (ECI)</div>',
    unsafe_allow_html=True,
)

# --- ESECUZIONE PROTETTA DA CRASH ---
t_start = time.perf_counter()
debug_warnings = []
error_trace = None

try:
    if hp > ha:
        debug_warnings.append("Nota: Perigeo > Apogeo impostato manualmente; i valori sono stati scambiati automaticamente.")

    params = compute_orbit(hp, ha)
    a, e = params["a"], params["e"]

    theta = np.linspace(0, 2 * np.pi, 360)
    r_orb = a * (1.0 - e**2) / (1.0 + e * np.cos(theta))
    ox_p, oy_p = r_orb * np.cos(theta), r_orb * np.sin(theta)
    ox, oy, oz = perifocal_to_eci(ox_p, oy_p, inc, raan, argp)

    # Posizione satellite
    nu = np.radians(nu_deg)
    r_sat = a * (1.0 - e**2) / (1.0 + e * np.cos(nu))
    sx, sy, sz = perifocal_to_eci(r_sat * np.cos(nu), r_sat * np.sin(nu), inc, raan, argp)
    v_sat = np.sqrt(MU_EARTH * (2.0 / r_sat - 1.0 / a))
    alt_sat = r_sat - R_EARTH

    # Perigeo e Apogeo
    px, py, pz = perifocal_to_eci(params["rp"], 0.0, inc, raan, argp)
    ax_pt, ay_pt, az_pt = perifocal_to_eci(-params["ra"], 0.0, inc, raan, argp)

    # Telemetria KPI
    c1, c2, c3, c4, c5 = st.columns(5)
    orb_type = "Circolare" if e < 0.01 else "Ellittica"
    c1.metric("Tipo Orbita", orb_type)
    c2.metric("Eccentricità (e)", f"{e:.4f}")
    c3.metric("Periodo (T)", f"{params['T'] / 60.0:.1f} min")
    c4.metric("Quota Satellite", f"{alt_sat:.0f} km")
    c5.metric("Velocità Istantanea", f"{v_sat:.2f} km/s")

    # Mesh Terra + Atmosfera
    ex, ey, ez = build_sphere_mesh(R_EARTH)
    ax_atm, ay_atm, az_atm = build_sphere_mesh(R_EARTH + 180.0, n_lat=24, n_lon=48)

    fig = go.Figure()

    # Terra 3D
    fig.add_trace(
        go.Surface(
            x=ex, y=ey, z=ez,
            colorscale=[[0, "#0a2e52"], [0.5, "#155e8a"], [1, "#38bdf8"]],
            showscale=False,
            opacity=0.95,
            name="Terra",
            hoverinfo="skip",
        )
    )

    # Alone atmosferico
    fig.add_trace(
        go.Surface(
            x=ax_atm, y=ay_atm, z=az_atm,
            colorscale=[[0, "#38bdf8"], [1, "#38bdf8"]],
            showscale=False,
            opacity=0.12,
            name="Atmosfera",
            hoverinfo="skip",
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

    # Traiettoria orbitale
    fig.add_trace(
        go.Scatter3d(
            x=ox, y=oy, z=oz,
            mode="lines",
            line=dict(color="#00e5ff", width=5),
            name="Orbita",
        )
    )

    # Vettore raggio dal centro Terra al satellite
    fig.add_trace(
        go.Scatter3d(
            x=[0, sx], y=[0, sy], z=[0, sz],
            mode="lines",
            line=dict(color="rgba(250, 204, 21, 0.55)", width=3),
            name="Vettore Raggio",
        )
    )

    # Perigeo e Apogeo
    fig.add_trace(
        go.Scatter3d(
            x=[px], y=[py], z=[pz],
            mode="markers",
            marker=dict(size=6, color="#34d399", symbol="diamond"),
            name=f"Perigeo ({params['hp']:.0f} km)",
        )
    )
    fig.add_trace(
        go.Scatter3d(
            x=[ax_pt], y=[ay_pt], z=[az_pt],
            mode="markers",
            marker=dict(size=6, color="#f87171", symbol="diamond"),
            name=f"Apogeo ({params['ha']:.0f} km)",
        )
    )

    # Satellite
    fig.add_trace(
        go.Scatter3d(
            x=[sx], y=[sy], z=[sz],
            mode="markers",
            marker=dict(size=9, color="#facc15", line=dict(color="#f97316", width=2)),
            name="Satellite",
        )
    )

    lim = params["ra"] * 1.15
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
        d1.write(f"**Semiasse maggiore (a):** {a:.1f} km")
        d1.write(f"**Energia specifica (ε):** {params['energy']:.2f} km²/s²")
        d2.write(f"**Raggio Perigeo (rp):** {params['rp']:.1f} km")
        d2.write(f"**Velocità al Perigeo:** {params['vp']:.2f} km/s")
        d3.write(f"**Raggio Apogeo (ra):** {params['ra']:.1f} km")
        d3.write(f"**Velocità all'Apogeo:** {params['va']:.2f} km/s")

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
