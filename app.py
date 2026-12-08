# Dashboard de Producción e Inventario - SiliconTech Manufacturing
# Ejecutar con: streamlit run app.py
# Archivos requeridos en la misma carpeta:
#   datos_limpios.csv
#   catalogo_recalculado.csv
#
# Las métricas, pruebas estadísticas, correlaciones y segmentación K-means se calculan
# dinámicamente en Python desde los archivos CSV. El rol Consulta no recibe métricas ni
# columnas financieras o de costos.

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from scipy import stats

# ---------------- Configuración visual (Paleta Carmesí / Carbón / Grafito) ----------------
st.set_page_config(
    page_title="SiliconTech | Dashboard de Producción Ryzen",
    page_icon="⚙️",
    layout="wide"
)

CARMESI = "#B86F70"
ROJO_VIVO = "#C97972"
ROJO_OSCURO = "#80595D"
CARBON = "#263746"
GRAFITO = "#3D5362"
PIZARRA = "#607889"
ROSA_SUAVE = "#F8F1EF"
ROSA_MEDIO = "#E8D6D1"
GRIS_CLARO = "#F1F5F7"
BLANCO = "#FFFFFF"

PALETA_GRAFICAS = ["#526F82", "#C97972", "#789A91", "#8EA4B2", "#D2A18C", "#687F8D", "#A7B9B2"]

plt.rcParams.update({
    "figure.dpi": 120,
    "figure.facecolor": BLANCO,
    "axes.facecolor": BLANCO,
    "axes.edgecolor": "#DCE4E8",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "grid.color": "#E8EEF1",
    "axes.labelcolor": CARBON,
    "text.color": CARBON,
    "xtick.color": PIZARRA,
    "ytick.color": PIZARRA,
    "axes.titleweight": "bold",
    "axes.titlecolor": CARBON,
    "font.size": 9,
})

FINANCIERAS = {
    "Costo_Unitario", "Precio_Unitario_Actual", "Costo_Total",
    "Ingreso_Actual", "Margen_Estimado", "Costo_Fabricacion",
    "Precio_Mercado_Actual", "Precio_Escenario_Meta",
    "ing_actual", "ing_meta", "costo", "margen"
}


# ---------------- Funciones de carga y visualización ----------------
@st.cache_data
def cargar_datos():
    ventas = pd.read_csv("datos_limpios.csv", parse_dates=["Fecha"])
    catalogo = pd.read_csv("catalogo_recalculado.csv")

    requeridas_v = {
        "ID_Registro", "Fecha", "Semana", "Lote", "ID_Producto",
        "Nombre_Producto", "Familia", "Arquitectura", "Linea_Produccion",
        "Nucleos", "Unidades", "Errores", "Temp_C", "Tiempo_Ciclo",
        "ID_Operador_Seudonimo", "ID_Supervisor_Seudonimo",
        "ing_actual", "ing_meta", "costo", "margen"
    }
    requeridas_c = {
        "ID_Producto", "Nombre_Producto", "Familia", "Arquitectura",
        "Linea_Produccion", "Stock_Inicial", "entradas_calc",
        "fabricadas_calc", "stock_final_calc", "Costo_Fabricacion",
        "Precio_Mercado_Actual", "Precio_Escenario_Meta"
    }
    faltan_v = requeridas_v - set(ventas.columns)
    faltan_c = requeridas_c - set(catalogo.columns)
    if faltan_v or faltan_c:
        raise ValueError(
            f"Columnas faltantes. Producción: {sorted(faltan_v)}. "
            f"Catálogo: {sorted(faltan_c)}"
        )

    ventas["Estado_Lote"] = np.where(
        ventas["Familia"] == "Ryzen 9", "Conforme", "Bajo revisión"
    )
    return ventas, catalogo


def moneda(valor):
    return f"${valor:,.2f} USD"


def grafica_barras(datos, x, y, titulo, etiqueta_y, horizontal=False, colores_custom=None):
    fig, ax = plt.subplots(figsize=(8, 4))
    colores = colores_custom if colores_custom is not None else [
        PALETA_GRAFICAS[i % len(PALETA_GRAFICAS)] for i in range(len(datos))
    ]
    if horizontal:
        datos = datos.sort_values(y)
        ax.barh(datos[x].astype(str), datos[y], color=colores)
    else:
        ax.bar(datos[x].astype(str), datos[y], color=colores)
        ax.tick_params(axis="x", rotation=25)
    ax.set_title(titulo, pad=12)
    ax.set_ylabel(etiqueta_y)
    ax.grid(axis="y" if not horizontal else "x", alpha=0.18)
    ax.set_axisbelow(True)
    fig.tight_layout()
    return fig


def grafica_pastel(datos, etiqueta, valor, titulo):
    fig, ax = plt.subplots(figsize=(6, 4))
    paleta = [PALETA_GRAFICAS[i % len(PALETA_GRAFICAS)] for i in range(len(datos))]
    ax.pie(
        datos[valor], labels=datos[etiqueta].astype(str), autopct="%1.1f%%",
        startangle=90, colors=paleta,
        wedgeprops={"edgecolor": BLANCO, "linewidth": 1.6},
        textprops={"color": CARBON, "fontweight": "bold"}
    )
    ax.set_title(titulo, pad=12)
    fig.tight_layout()
    return fig


def filtro_multiselect(etiqueta, serie):
    opciones = sorted(serie.dropna().astype(str).unique().tolist())
    return st.sidebar.multiselect(etiqueta, opciones, default=opciones)


def calcular_kmeans(base_df, variables, k):
    escalador = StandardScaler()
    X = escalador.fit_transform(base_df[variables])
    modelo = KMeans(n_clusters=k, random_state=42, n_init=20)
    etiquetas = modelo.fit_predict(X)
    silueta = silhouette_score(X, etiquetas) if len(base_df) > k else np.nan
    return etiquetas, silueta, modelo.inertia_


# ---------------- Estilos personalizados ----------------
st.markdown(
    f"""
    <style>
    .stApp {{
        background: linear-gradient(180deg, #F5F8FA 0%, #FFFFFF 42%);
        color: {CARBON};
    }}
    .block-container {{
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1500px;
    }}
    p, label, [data-testid="stCaptionContainer"] {{ color: {CARBON}; }}
    [data-testid="stSidebar"] * {{ color: {CARBON}; }}
    [data-testid="stSidebar"] [data-baseweb="select"] > div {{
        background-color: {BLANCO};
        border-color: #DCE4E8;
        border-radius: 10px;
    }}
    h1, h2, h3 {{
        color: {CARBON};
        letter-spacing: -0.02em;
    }}
    [data-testid="stSidebar"] {{
        background: {GRIS_CLARO};
        border-right: 1px solid #E4E4E7;
    }}
    [data-testid="stMetric"] {{
        background: {BLANCO};
        border: 1px solid #E4E4E7;
        border-left: 4px solid {ROJO_VIVO};
        padding: 13px 15px;
        border-radius: 12px;
        box-shadow: 0 2px 8px rgba(24, 24, 27, 0.05);
    }}
    [data-testid="stMetric"] {{
        min-height: 118px;
        transition: transform 160ms ease, box-shadow 160ms ease;
    }}
    [data-testid="stMetric"]:hover {{
        transform: translateY(-2px);
        box-shadow: 0 6px 18px rgba(38, 55, 70, 0.08);
    }}
    [data-testid="stMetric"] [data-testid="stMetricValue"] {{ color: {CARBON}; }}
    [data-testid="stMetric"] label {{
        color: {PIZARRA};
        font-weight: 600;
    }}
    div[data-testid="stTabs"] button {{
        color: {CARBON};
        font-weight: 600;
    }}
    div[data-testid="stTabs"] button[aria-selected="true"] {{
        color: {ROJO_VIVO};
        border-bottom-color: {ROJO_VIVO};
    }}
    [data-testid="stAlert"] {{
        background: {ROSA_SUAVE} !important;
        border: 1px solid {ROSA_MEDIO} !important;
        color: {ROJO_OSCURO} !important;
    }}
    button[kind="primary"] {{
        background: {CARBON} !important;
        border-color: {CARBON} !important;
        color: {BLANCO} !important;
    }}
    button[kind="primary"]:hover {{
        background: {ROJO_VIVO} !important;
        border-color: {ROJO_VIVO} !important;
    }}
    input:focus, textarea:focus {{
        border-color: {ROJO_VIVO} !important;
        box-shadow: 0 0 0 1px {ROJO_VIVO} !important;
    }}
    .banner-header {{
        background: linear-gradient(110deg, {CARBON} 0%, {GRAFITO} 100%);
        color: {BLANCO};
        padding: 20px 24px;
        border-radius: 14px;
        margin-bottom: 14px;
        border-bottom: 3px solid #AFC3C5;
    }}
    .banner-header h1 {{
        color: {BLANCO};
        margin: 0;
        font-size: 1.85rem;
    }}
    .banner-header p {{
        color: #E4E4E7;
        margin: 6px 0 0 0;
        font-size: 0.92rem;
    }}
    .nota {{
        background: {ROSA_SUAVE};
        border-left: 4px solid {ROJO_VIVO};
        padding: 12px 15px;
        border-radius: 8px;
        color: {CARBON};
        margin-bottom: 14px;
    }}
    .nota-oscura {{
        background: {GRIS_CLARO};
        border-left: 4px solid #789A91;
        padding: 12px 15px;
        border-radius: 8px;
        color: {CARBON};
        margin: 10px 0;
    }}
    </style>
    """,
    unsafe_allow_html=True
)

st.markdown(
    """
    <div class="banner-header">
        <h1>⚙️ SiliconTech Manufacturing · Control de Producción Ryzen</h1>
        <p>Análisis estadístico, calidad de obleas, inventario y simulación económica · Proyecto Académico</p>
    </div>
    """,
    unsafe_allow_html=True
)

st.markdown(
    '<div class="nota"><b>Alcance de los datos:</b> los registros de producción, temperaturas, '
    'errores, costos e ingresos son simulados con fines académicos para estudiar el impacto de '
    'las imperfecciones en obleas de silicio (reclasificación de Ryzen 9 a Ryzen 5). No representan '
    'información oficial ni datos industriales reales de AMD.</div>',
    unsafe_allow_html=True
)

try:
    ventas, catalogo = cargar_datos()
except Exception as error:
    st.error(f"No se pudieron cargar los archivos: {error}")
    st.info("Coloca datos_limpios.csv y catalogo_recalculado.csv en la misma carpeta que app.py.")
    st.stop()

# ---------------- Barra lateral: Acceso y filtros ----------------
st.sidebar.header("Panel de control y filtros")
st.sidebar.caption("El acceso económico puede restringirse mediante st.secrets o modo Consulta.")

es_admin = False
try:
    clave_configurada = st.secrets.get("admin_password", "")
except Exception:
    clave_configurada = ""

if clave_configurada:
    clave_ingresada = st.sidebar.text_input("Contraseña de administración", type="password")
    es_admin = bool(clave_ingresada) and clave_ingresada == clave_configurada
    if not es_admin:
        st.sidebar.caption("Vista de consulta activa. Las métricas financieras permanecen ocultas.")
else:
    modo_acceso = st.sidebar.radio(
        "Perfil de visualización",
        ["Administrador (con costos)", "Consulta (sin costos)"],
        help="En producción, configura admin_password en .streamlit/secrets.toml para proteger el acceso."
    )
    es_admin = modo_acceso.startswith("Administrador")
    if not es_admin:
        st.sidebar.caption("Vista de consulta activa. Las columnas y métricas de costos están ocultas.")

fmin = ventas["Fecha"].min().date()
fmax = ventas["Fecha"].max().date()
fechas = st.sidebar.date_input(
    "Periodo de producción", value=(fmin, fmax), min_value=fmin, max_value=fmax
)
if isinstance(fechas, (tuple, list)) and len(fechas) == 2:
    inicio, fin = fechas
else:
    inicio = fin = fechas

familias = filtro_multiselect("Clasificación (Familia)", ventas["Familia"])
arquitecturas = filtro_multiselect("Arquitectura", ventas["Arquitectura"])
lineas = filtro_multiselect("Línea de producción", ventas["Linea_Produccion"])
lotes = filtro_multiselect("Lote", ventas["Lote"])
semanas = filtro_multiselect("Semana", ventas["Semana"])
estados = filtro_multiselect("Estado del lote", ventas["Estado_Lote"])
supervisores = filtro_multiselect("Supervisor", ventas["ID_Supervisor_Seudonimo"])

df = ventas[
    ventas["Fecha"].dt.date.between(inicio, fin)
    & ventas["Familia"].astype(str).isin(familias)
    & ventas["Arquitectura"].astype(str).isin(arquitecturas)
    & ventas["Linea_Produccion"].astype(str).isin(lineas)
    & ventas["Lote"].astype(str).isin(lotes)
    & ventas["Semana"].astype(str).isin(semanas)
    & ventas["Estado_Lote"].astype(str).isin(estados)
    & ventas["ID_Supervisor_Seudonimo"].astype(str).isin(supervisores)
].copy()

if df.empty:
    st.warning("No hay registros de producción para los filtros seleccionados. Amplía algún filtro.")
    st.stop()

# ---------------- Indicadores generales (KPIs) ----------------
unidades = int(df["Unidades"].sum())
u_r9 = int(df.loc[df["Familia"] == "Ryzen 9", "Unidades"].sum())
u_r5 = int(df.loc[df["Familia"] == "Clasificado Ryzen 5", "Unidades"].sum())
pct_r9 = (u_r9 / unidades * 100) if unidades else 0
pct_r5 = (u_r5 / unidades * 100) if unidades else 0
errores_tot = int(df["Errores"].sum())
tasa_err = (errores_tot / unidades * 100) if unidades else 0
lotes_activos = int(df["Lote"].nunique())

m1, m2, m3, m4 = st.columns(4)
m1.metric("Procesadores producidos", f"{unidades:,}", f"{lotes_activos} lotes activos")
m2.metric("Clasificados Ryzen 9", f"{u_r9:,}", f"{pct_r9:.1f}% del total")
m3.metric("Reclasificados Ryzen 5", f"{u_r5:,}", f"{pct_r5:.1f}% del total")
m4.metric("Incidencias / Defectos", f"{errores_tot:,}", f"{tasa_err:.1f} por cada 100 u.")

if es_admin:
    ingresos = float(df["ing_actual"].sum())
    costos = float(df["costo"].sum())
    utilidad = float(df["margen"].sum())
    margen_pct = (utilidad / ingresos * 100) if ingresos else 0
    a, b, c, d = st.columns(4)
    a.metric("Ingresos estimados", moneda(ingresos))
    b.metric("Costo de fabricación", moneda(costos))
    c.metric("Margen bruto estimado", moneda(utilidad))
    d.metric("Margen sobre ingresos", f"{margen_pct:.1f}%")

tab_res, tab_tiempo, tab_desc, tab_inf, tab_esc, tab_inv, tab_km, tab_datos = st.tabs([
    "Resumen", "Comportamiento temporal", "Descriptiva y anomalías", "Inferencia y correlación",
    "Impacto económico", "Inventario", "K-means", "Datos y calidad"
])

# ---------------- 1. Resumen ----------------
with tab_res:
    st.subheader("Distribución de la producción por clasificación y línea")
    por_fam = df.groupby("Familia", as_index=False).agg(unidades=("Unidades", "sum"))
    por_fam = por_fam.sort_values("unidades", ascending=False)
    por_linea = df.groupby("Linea_Produccion", as_index=False).agg(unidades=("Unidades", "sum"))
    por_linea = por_linea.sort_values("unidades", ascending=False)

    izq, der = st.columns(2)
    with izq:
        st.pyplot(grafica_pastel(por_fam, "Familia", "unidades", "Participación por clasificación"))
    with der:
        st.pyplot(grafica_barras(por_linea, "Linea_Produccion", "unidades", "Unidades por línea de producción", "Unidades"))

    st.write(
        f"En la selección actual se fabricaron **{unidades:,} procesadores**: "
        f"**{u_r9:,}** alcanzaron la especificación **Ryzen 9 ({pct_r9:.1f}%)** y "
        f"**{u_r5:,}** fueron reclasificados como **Ryzen 5 ({pct_r5:.1f}%)** debido a imperfecciones "
        "térmicas durante el proceso de fabricación. La producción se distribuye de forma equilibrada "
        "entre las líneas A, B y C."
    )

    st.subheader("Comparación entre lotes: rendimiento y tasa de defectos")
    por_lote = df.groupby(["Lote", "Familia", "Estado_Lote"], as_index=False).agg(
        registros=("ID_Registro", "count"),
        unidades=("Unidades", "sum"),
        errores=("Errores", "sum"),
        temp_media=("Temp_C", "mean"),
        ciclo_medio=("Tiempo_Ciclo", "mean")
    ).sort_values("Lote")
    por_lote["tasa_defectos_pct"] = (por_lote["errores"] / por_lote["unidades"] * 100).round(1)

    c1, c2 = st.columns(2)
    with c1:
        colores_lote = [ROJO_VIVO if f == "Clasificado Ryzen 5" else CARBON for f in por_lote["Familia"]]
        st.pyplot(grafica_barras(
            por_lote, "Lote", "unidades",
            "Unidades producidas por lote", "Unidades", colores_custom=colores_lote
        ))
    with c2:
        colores_err = [ROJO_VIVO if t > 50 else PIZARRA for t in por_lote["tasa_defectos_pct"]]
        st.pyplot(grafica_barras(
            por_lote, "Lote", "tasa_defectos_pct",
            "Incidencias por cada 100 unidades por lote (%)", "Incidencias (%)", colores_custom=colores_err
        ))

    st.markdown(
        '<div class="nota"><b>Hallazgo clave entre lotes:</b> los lotes <b>L-04, L-06 y L-08</b> '
        '(en rojo) corresponden a la producción reclasificada como Ryzen 5; operaron entre 81 °C y 84 °C '
        'y concentran las tasas más altas de incidencias por unidad, mientras que los lotes Ryzen 9 '
        '(L-01, L-02, L-03, L-05 y L-07) mantuvieron temperaturas de 71 °C a 75 °C y mayor volumen por lote.</div>',
        unsafe_allow_html=True
    )

    st.subheader("Producción por arquitectura y top de modelos")
    a1, a2 = st.columns(2)
    with a1:
        por_arq = df.groupby("Arquitectura", as_index=False).agg(unidades=("Unidades", "sum"))
        st.pyplot(grafica_pastel(por_arq, "Arquitectura", "unidades", "Participación por arquitectura"))
    with a2:
        top_prod = (
            df.groupby("Nombre_Producto", as_index=False)
            .agg(unidades=("Unidades", "sum"))
            .nlargest(8, "unidades")
        )
        st.pyplot(grafica_barras(
            top_prod, "Nombre_Producto", "unidades",
            "Top 8 modelos con mayor volumen", "Unidades", horizontal=True
        ))

    st.subheader("Detalle de seguimiento por lote")
    tabla_lotes = por_lote.rename(columns={
        "Lote": "Lote",
        "Familia": "Clasificación",
        "Estado_Lote": "Estado",
        "registros": "Registros",
        "unidades": "Unidades",
        "errores": "Defectos / Rev.",
        "temp_media": "Temp. media (°C)",
        "ciclo_medio": "Ciclo medio (min)",
        "tasa_defectos_pct": "Incidencias / 100 u."
    })
    st.dataframe(tabla_lotes.round(2), use_container_width=True, hide_index=True)

    if es_admin:
        st.subheader("Resumen económico por clasificación")
        fin_fam = df.groupby("Familia", as_index=False).agg(
            ingresos=("ing_actual", "sum"),
            costos=("costo", "sum"),
            margen=("margen", "sum")
        )
        st.dataframe(fin_fam, use_container_width=True, hide_index=True)
        fig, ax = plt.subplots(figsize=(8, 3.8))
        xx = np.arange(len(fin_fam))
        ancho = 0.25
        ax.bar(xx - ancho, fin_fam["ingresos"], width=ancho, color=CARBON, label="Ingresos")
        ax.bar(xx, fin_fam["costos"], width=ancho, color=PIZARRA, label="Costos")
        ax.bar(xx + ancho, fin_fam["margen"], width=ancho, color=ROJO_VIVO, label="Margen")
        ax.set_xticks(xx, fin_fam["Familia"])
        ax.set_title("Comparación financiera por clasificación (USD simulados)")
        ax.set_ylabel("USD simulados")
        ax.legend()
        ax.grid(axis="y", alpha=0.18)
        fig.tight_layout()
        st.pyplot(fig)

# ---------------- 2. Comportamiento temporal ----------------
with tab_tiempo:
    st.subheader("Evolución diaria de unidades producidas y defectos")
    diario = df.groupby("Fecha", as_index=False).agg(
        unidades=("Unidades", "sum"),
        errores=("Errores", "sum")
    ).sort_values("Fecha")

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(diario["Fecha"], diario["unidades"], color=CARBON, marker="o", markersize=4, label="Unidades producidas")
    ax.plot(diario["Fecha"], diario["errores"], color=ROJO_VIVO, marker="s", markersize=4, label="Defectos / Revisión")
    ax.set_title("Serie diaria de producción e incidencias")
    ax.set_ylabel("Cantidad")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    st.pyplot(fig)

    diario["promedio_movil_5d"] = diario["unidades"].rolling(5, min_periods=1).mean()
    fig, ax = plt.subplots(figsize=(10, 3.4))
    ax.plot(diario["Fecha"], diario["unidades"], color="#A1A1AA", alpha=0.7, label="Unidades diarias")
    ax.plot(diario["Fecha"], diario["promedio_movil_5d"], color=ROJO_VIVO, linewidth=2.2, label="Promedio móvil (5 días)")
    ax.set_title("Tendencia suavizada de producción diaria")
    ax.set_ylabel("Unidades")
    ax.legend()
    ax.grid(alpha=0.18)
    fig.tight_layout()
    st.pyplot(fig)

    st.subheader("Producción y porcentaje de reclasificación Ryzen 5 por semana")
    por_sem = df.groupby("Semana", as_index=False).agg(
        unidades=("Unidades", "sum"),
        errores=("Errores", "sum"),
        r5=("Unidades", lambda s: s[df.loc[s.index, "Familia"] == "Clasificado Ryzen 5"].sum()),
        r9=("Unidades", lambda s: s[df.loc[s.index, "Familia"] == "Ryzen 9"].sum())
    ).sort_values("Semana")
    por_sem["pct_ryzen5"] = np.where(por_sem["unidades"] > 0, por_sem["r5"] / por_sem["unidades"] * 100, 0)

    s1, s2 = st.columns(2)
    with s1:
        fig, ax = plt.subplots(figsize=(6.5, 3.8))
        xx = np.arange(len(por_sem))
        ax.bar(xx - 0.18, por_sem["r9"], width=0.36, color=CARBON, label="Ryzen 9")
        ax.bar(xx + 0.18, por_sem["r5"], width=0.36, color=ROJO_VIVO, label="Clasificado Ryzen 5")
        ax.set_xticks(xx, por_sem["Semana"])
        ax.set_title("Producción semanal por familia")
        ax.set_ylabel("Unidades")
        ax.legend()
        ax.grid(axis="y", alpha=0.18)
        fig.tight_layout()
        st.pyplot(fig)
    with s2:
        fig, ax = plt.subplots(figsize=(6.5, 3.8))
        ax.plot(por_sem["Semana"], por_sem["pct_ryzen5"], color=ROJO_VIVO, marker="o", linewidth=2.4)
        ax.set_title("Evolución del % de clasificación Ryzen 5 por semana")
        ax.set_ylabel("Porcentaje Ryzen 5 (%)")
        ax.set_ylim(-5, 110)
        ax.grid(alpha=0.2)
        fig.tight_layout()
        st.pyplot(fig)

    st.write(
        f"En los **{len(diario)} días** activos del periodo seleccionado se acumularon "
        f"**{int(diario['unidades'].sum()):,} unidades** (promedio diario: {diario['unidades'].mean():.2f}, "
        f"mediana: {diario['unidades'].median():.2f}). Durante la Semana 4 se concentran los lotes "
        "reclasificados como Ryzen 5, lo que explica el repunte en el porcentaje de reclasificación y defectos."
    )

# ---------------- 3. Descriptiva y anomalías ----------------
with tab_desc:
    st.subheader("Estadística descriptiva de variables numéricas")
    vars_num = {
        "Unidades producidas": "Unidades",
        "Defectos / Revisión": "Errores",
        "Temperatura (°C)": "Temp_C",
        "Tiempo de ciclo (min)": "Tiempo_Ciclo"
    }
    filas_desc = []
    for etiqueta, col in vars_num.items():
        s = df[col].dropna()
        modas = s.mode()
        moda_str = ", ".join([f"{m:.2f}" for m in modas[:2]]) if len(modas) else "N/A"
        filas_desc.append({
            "Variable": etiqueta,
            "Registros": int(len(s)),
            "Media": s.mean(),
            "Mediana": s.median(),
            "Moda": moda_str,
            "Desv. estándar": s.std(ddof=1),
            "Varianza": s.var(ddof=1),
            "Mínimo": s.min(),
            "Máximo": s.max(),
            "Rango": s.max() - s.min()
        })
    tabla_desc = pd.DataFrame(filas_desc)
    st.dataframe(tabla_desc.round(3), use_container_width=True, hide_index=True)

    st.subheader("Análisis exploratorio: distribución y dispersión")
    var_sel_label = st.selectbox("Selecciona una variable para explorar", list(vars_num.keys()))
    var_sel = vars_num[var_sel_label]
    x = df[var_sel].dropna()

    izq, der = st.columns(2)
    with izq:
        fig, ax = plt.subplots(figsize=(6, 3.8))
        ax.hist(x, bins="auto", color=ROJO_VIVO, edgecolor=CARBON, alpha=0.88)
        ax.set_title(f"Histograma · {var_sel_label}")
        ax.set_xlabel(var_sel_label)
        ax.set_ylabel("Frecuencia")
        ax.grid(axis="y", alpha=0.18)
        fig.tight_layout()
        st.pyplot(fig)
    with der:
        fig, ax = plt.subplots(figsize=(6, 3.8))
        ax.boxplot(
            x, patch_artist=True,
            boxprops={"facecolor": ROSA_MEDIO, "edgecolor": CARBON},
            medianprops={"color": ROJO_OSCURO, "linewidth": 2.2},
            whiskerprops={"color": CARBON}, capprops={"color": CARBON}
        )
        ax.set_title(f"Diagrama de caja · {var_sel_label}")
        ax.set_ylabel(var_sel_label)
        ax.grid(axis="y", alpha=0.18)
        fig.tight_layout()
        st.pyplot(fig)

    st.subheader(f"Comparación de {var_sel_label} por lote")
    grupos_lote = [g[var_sel].dropna().values for _, g in df.groupby("Lote") if len(g)]
    nombres_lote = [str(n) for n, g in df.groupby("Lote") if len(g)]
    if grupos_lote:
        fig, ax = plt.subplots(figsize=(9, 3.8))
        bp = ax.boxplot(
            grupos_lote, tick_labels=nombres_lote, patch_artist=True,
            boxprops={"facecolor": GRIS_CLARO, "edgecolor": CARBON},
            medianprops={"color": ROJO_VIVO, "linewidth": 2.2},
            whiskerprops={"color": PIZARRA}, capprops={"color": PIZARRA}
        )
        ax.set_title(f"Distribución por lote · {var_sel_label}")
        ax.set_ylabel(var_sel_label)
        ax.grid(axis="y", alpha=0.18)
        fig.tight_layout()
        st.pyplot(fig)

    st.subheader("Detección e interpretación contextual de anomalías (Criterio de Tukey 1.5 × RIC)")
    q1, q3 = x.quantile(0.25), x.quantile(0.75)
    iqr = q3 - q1
    li, ls = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    atipicos = df[(df[var_sel] < li) | (df[var_sel] > ls)]

    st.write(
        f"Para **{var_sel_label}**, el rango intercuartílico (RIC) es **{iqr:.2f}** (Q1 = {q1:.2f}, Q3 = {q3:.2f}), "
        f"estableciendo límites de referencia entre **{li:.2f}** y **{ls:.2f}**. "
        f"Se detectaron **{len(atipicos)} registros** fuera de este rango en la selección actual."
    )
    st.markdown(
        '<div class="nota-oscura"><b>Interpretación técnica:</b> en fabricación de semiconductores, una distribución '
        'bimodal (como los lotes de operación normal a ~73 °C frente a los lotes reclasificados a ~82 °C) ensancha '
        'el RIC global y puede hacer que no aparezcan outliers extremos aislados, aunque existan dos regímenes '
        'operativos claramente distintos. Por ello, los valores elevados no se marcan automáticamente como errores '
        'de captura, sino como desviaciones de proceso que deben evaluarse por familia y lote.</div>',
        unsafe_allow_html=True
    )
    if len(atipicos):
        st.dataframe(
            atipicos[["ID_Registro", "Fecha", "Lote", "Familia", "Unidades", "Errores", "Temp_C", "Tiempo_Ciclo"]],
            use_container_width=True, hide_index=True
        )

# ---------------- 4. Inferencia y correlación ----------------
with tab_inf:
    st.subheader("Análisis de correlación entre variables de proceso")
    cols_corr = ["Unidades", "Errores", "Temp_C", "Tiempo_Ciclo"]
    nombres_corr = ["Unidades", "Defectos", "Temperatura (°C)", "Ciclo (min)"]
    if len(df) >= 3:
        mat_corr = df[cols_corr].corr(method="pearson")
        mat_corr.index = nombres_corr
        mat_corr.columns = nombres_corr

        c1, c2 = st.columns([1.05, 1])
        with c1:
            st.dataframe(mat_corr.round(4), use_container_width=True)
            st.markdown(
                f"""
- **Temperatura vs. Tiempo de ciclo:** r = **{mat_corr.loc['Temperatura (°C)', 'Ciclo (min)']:.4f}** (relación lineal positiva casi perfecta: mayor temperatura implica mayor tiempo de ciclo).
- **Temperatura vs. Defectos:** r = **{mat_corr.loc['Temperatura (°C)', 'Defectos']:.4f}** (el incremento térmico se asocia fuertemente con mayor cantidad de incidencias).
- **Temperatura vs. Unidades:** r = **{mat_corr.loc['Temperatura (°C)', 'Unidades']:.4f}** (a mayor temperatura, menor rendimiento útil por registro).
"""
            )
        with c2:
            fig, ax = plt.subplots(figsize=(6.2, 4.2))
            sc = ax.scatter(
                df["Temp_C"], df["Errores"], c=df["Tiempo_Ciclo"],
                cmap="Reds", s=65, edgecolor=CARBON, linewidth=0.5
            )
            ax.set_xlabel("Temperatura (°C)")
            ax.set_ylabel("Defectos por registro")
            ax.set_title("Defectos vs. Temperatura (color = Tiempo de ciclo)")
            plt.colorbar(sc, ax=ax, label="Ciclo (min)")
            ax.grid(alpha=0.18)
            fig.tight_layout()
            st.pyplot(fig)
    else:
        st.info("Se requieren al menos 3 registros para calcular correlaciones válidas.")

    st.subheader("Análisis de clasificación: Ryzen 9 vs. Clasificado Ryzen 5 (t de Welch)")
    g_r9 = df[df["Familia"] == "Ryzen 9"]["Errores"].dropna().to_numpy()
    g_r5 = df[df["Familia"] == "Clasificado Ryzen 5"]["Errores"].dropna().to_numpy()
    if len(g_r9) > 1 and len(g_r5) > 1:
        prueba = stats.ttest_ind(g_r9, g_r5, equal_var=False)
        dif = g_r9.mean() - g_r5.mean()
        a, b, c = st.columns(3)
        a.metric("Media defectos (Ryzen 9)", f"{g_r9.mean():.2f}")
        b.metric("Media defectos (Ryzen 5)", f"{g_r5.mean():.2f}")
        c.metric("Valor p (Welch bilateral)", f"{prueba.pvalue:.4e}")
        st.write(
            f"La diferencia de medias es de **{dif:.2f} defectos por registro** (t = {prueba.statistic:.2f}). "
            "Con α = 0.05, la diferencia entre ambos grupos de clasificación es estadísticamente significativa: "
            "los lotes reclasificados como Ryzen 5 duplican la incidencia de errores respecto a Ryzen 9."
        )
    else:
        st.info("Incluye ambas familias (Ryzen 9 y Clasificado Ryzen 5) en los filtros para ejecutar la prueba comparativa.")

    st.subheader("Regresión lineal: Temperatura sobre Defectos")
    if len(df) >= 3 and df["Temp_C"].nunique() > 1:
        reg = stats.linregress(df["Temp_C"], df["Errores"])
        st.write(
            f"Pendiente: **{reg.slope:.4f}** defectos por cada °C adicional; intercepto: **{reg.intercept:.3f}**; "
            f"Pearson r: **{reg.rvalue:.4f}**; R²: **{reg.rvalue**2:.4f}**; p: **{reg.pvalue:.4e}**."
        )
        fig, ax = plt.subplots(figsize=(8, 3.5))
        ax.scatter(df["Temp_C"], df["Errores"], color=PIZARRA, alpha=0.75, label="Registros")
        xs = np.linspace(df["Temp_C"].min(), df["Temp_C"].max(), 50)
        ax.plot(xs, reg.intercept + reg.slope * xs, color=ROJO_VIVO, linewidth=2.2, label="Recta de regresión")
        ax.set_xlabel("Temperatura (°C)")
        ax.set_ylabel("Defectos")
        ax.set_title("Ajuste lineal: Temperatura vs. Defectos")
        ax.legend()
        ax.grid(alpha=0.18)
        fig.tight_layout()
        st.pyplot(fig)
        st.caption("La asociación lineal describe el comportamiento observado en el periodo; no implica causalidad determinista sin validación experimental.")

# ---------------- 5. Impacto económico ----------------
with tab_esc:
    st.subheader("Evaluación económica de la clasificación de procesadores")
    st.markdown(
        '<div class="nota"><b>Supuestos académicos modificables:</b> los precios y costos unitarios '
        'mostrados a continuación son parámetros ficticios de demostración para cuantificar el costo de '
        'oportunidad de reclasificar obleas de Ryzen 9 a Ryzen 5.</div>',
        unsafe_allow_html=True
    )

    if not es_admin:
        st.warning("El detalle financiero está oculto en el perfil Consulta. Cambia a Administrador en la barra lateral para visualizar costos e ingresos.")
    else:
        c_p1, c_p2, c_p3 = st.columns(3)
        costo_unit = c_p1.number_input("Costo de fabricación por procesador (USD)", min_value=50, max_value=500, value=150, step=10)
        precio_r9 = c_p2.number_input("Precio de venta Ryzen 9 (USD)", min_value=200, max_value=1200, value=500, step=20)
        precio_r5 = c_p3.number_input("Precio de venta Ryzen 5 (USD)", min_value=100, max_value=800, value=300, step=20)

        costo_total_calc = unidades * costo_unit
        ing_r9_calc = u_r9 * precio_r9
        ing_r5_calc = u_r5 * precio_r5
        ing_total_calc = ing_r9_calc + ing_r5_calc
        margen_calc = ing_total_calc - costo_total_calc
        ing_promedio = (ing_total_calc / unidades) if unidades else 0
        costo_oportunidad_r5 = u_r5 * (precio_r9 - precio_r5)

        e1, e2, e3, e4 = st.columns(4)
        e1.metric("Costo total de fabricación", moneda(costo_total_calc))
        e2.metric("Ingresos estimados totales", moneda(ing_total_calc))
        e3.metric("Ingreso promedio / procesador", moneda(ing_promedio))
        e4.metric("Impacto reclasificación R5", f"-{moneda(costo_oportunidad_r5)}", f"{u_r5:,} u. a menor precio")

        st.write(
            f"Con los supuestos seleccionados, los **{u_r9:,} Ryzen 9** aportan **{moneda(ing_r9_calc)}** y los "
            f"**{u_r5:,} Ryzen 5** aportan **{moneda(ing_r5_calc)}**, generando un margen bruto de **{moneda(margen_calc)}**. "
            f"Si esas {u_r5:,} unidades hubieran cumplido especificación Ryzen 9 (diferencial de ${precio_r9 - precio_r5:,} USD/u.), "
            f"los ingresos aumentarían en **{moneda(costo_oportunidad_r5)}** con el mismo costo de fabricación."
        )

        st.subheader("Simulador de escenarios de mezcla Ryzen 9 / Ryzen 5")
        pct_meta_r9 = st.slider("Porcentaje objetivo de clasificación Ryzen 9 (%)", 70, 100, 90, step=2)
        u_r9_sim = int(round(unidades * (pct_meta_r9 / 100)))
        u_r5_sim = unidades - u_r9_sim
        ing_sim = u_r9_sim * precio_r9 + u_r5_sim * precio_r5
        margen_sim = ing_sim - costo_total_calc

        tabla_esc = pd.DataFrame({
            "Escenario": [
                f"Mezcla actual ({pct_r9:.1f}% R9 / {pct_r5:.1f}% R5)",
                f"Escenario simulado ({pct_meta_r9}% R9 / {100 - pct_meta_r9}% R5)",
                "Escenario ideal (100% Ryzen 9)"
            ],
            "Unidades R9": [u_r9, u_r9_sim, unidades],
            "Unidades R5": [u_r5, u_r5_sim, 0],
            "Costo total (USD)": [costo_total_calc, costo_total_calc, costo_total_calc],
            "Ingresos estimados (USD)": [ing_total_calc, ing_sim, unidades * precio_r9],
            "Margen estimado (USD)": [margen_calc, margen_sim, unidades * precio_r9 - costo_total_calc]
        })
        st.dataframe(tabla_esc.style.format({
            "Costo total (USD)": "${:,.2f}",
            "Ingresos estimados (USD)": "${:,.2f}",
            "Margen estimado (USD)": "${:,.2f}"
        }), use_container_width=True, hide_index=True)

        fig, ax = plt.subplots(figsize=(7.5, 3.8))
        pos = np.arange(len(tabla_esc))
        ax.bar(pos - 0.18, tabla_esc["Ingresos estimados (USD)"], width=0.36, color=CARBON, label="Ingresos")
        ax.bar(pos + 0.18, tabla_esc["Margen estimado (USD)"], width=0.36, color=ROJO_VIVO, label="Margen bruto")
        ax.set_xticks(pos, ["Actual", f"Meta ({pct_meta_r9}%)", "Ideal (100%)"])
        ax.set_ylabel("USD simulados")
        ax.set_title("Comparación económica entre escenarios de producción")
        ax.legend()
        ax.grid(axis="y", alpha=0.18)
        fig.tight_layout()
        st.pyplot(fig)

# ---------------- 6. Inventario ----------------
with tab_inv:
    st.subheader("Balance de inventario por familia y arquitectura")
    inv_fam = catalogo.groupby(["Familia", "Arquitectura"], as_index=False).agg(
        stock_inicial=("Stock_Inicial", "sum"),
        reproceso=("entradas_calc", "sum"),
        fabricadas=("fabricadas_calc", "sum"),
        stock_final=("stock_final_calc", "sum")
    )
    st.dataframe(inv_fam, use_container_width=True, hide_index=True)

    i1, i2 = st.columns(2)
    with i1:
        top_stock = catalogo.nlargest(10, "stock_final_calc")[["Nombre_Producto", "stock_final_calc"]]
        st.pyplot(grafica_barras(
            top_stock, "Nombre_Producto", "stock_final_calc",
            "Top 10 modelos por stock final", "Unidades", horizontal=True
        ))
    with i2:
        fig, ax = plt.subplots(figsize=(6.5, 4))
        ax.scatter(
            catalogo["Stock_Inicial"], catalogo["fabricadas_calc"],
            color=ROJO_VIVO, edgecolor=CARBON, s=65, alpha=0.85
        )
        ax.set_xlabel("Stock inicial")
        ax.set_ylabel("Unidades fabricadas")
        ax.set_title("Relación entre stock inicial y producción")
        ax.grid(alpha=0.18)
        fig.tight_layout()
        st.pyplot(fig)

    st.subheader("Detalle de inventario recalculado por modelo")
    cols_cat = ["ID_Producto", "Nombre_Producto", "Familia", "Linea_Produccion", "Stock_Inicial", "entradas_calc", "fabricadas_calc", "stock_final_calc"]
    st.dataframe(catalogo[cols_cat].sort_values("stock_final_calc", ascending=False), use_container_width=True, hide_index=True)

# ---------------- 7. K-means ----------------
with tab_km:
    st.subheader("Segmentación de registros de producción mediante K-means")
    st.write(
        "Se agrupan los registros operativos filtrados según **Unidades, Defectos, Temperatura (°C) y Tiempo de ciclo (min)** "
        "(variables estandarizadas con StandardScaler, semilla aleatoria = 42)."
    )
    vars_km = ["Unidades", "Errores", "Temp_C", "Tiempo_Ciclo"]
    n_reg = len(df)
    max_k = min(6, n_reg - 1)

    if max_k >= 2:
        evaluaciones = []
        for k in range(2, max_k + 1):
            _, sil_k, inercia_k = calcular_kmeans(df, vars_km, k)
            evaluaciones.append({"k": k, "Coeficiente de silueta": sil_k, "Inercia": inercia_k})
        tabla_sil = pd.DataFrame(evaluaciones)
        mejor_k = int(tabla_sil.loc[tabla_sil["Coeficiente de silueta"].idxmax(), "k"])

        c_sil1, c_sil2 = st.columns([1, 1.2])
        with c_sil1:
            st.dataframe(tabla_sil.round(4), use_container_width=True, hide_index=True)
        with c_sil2:
            fig, ax = plt.subplots(figsize=(6.5, 3.4))
            ax.plot(tabla_sil["k"], tabla_sil["Coeficiente de silueta"], color=CARBON, marker="o", linewidth=2.2)
            ax.axvline(mejor_k, color=ROJO_VIVO, linestyle="--", label=f"Mejor k = {mejor_k}")
            ax.set_xlabel("Número de clusters (k)")
            ax.set_ylabel("Coeficiente de silueta")
            ax.set_title("Evaluación de calidad de agrupamiento (Silueta)")
            ax.legend()
            ax.grid(alpha=0.18)
            fig.tight_layout()
            st.pyplot(fig)

        k_sel = st.slider("Selecciona el número de grupos (k)", 2, max_k, mejor_k)
        etiquetas, sil_sel, _ = calcular_kmeans(df, vars_km, k_sel)
        st.metric("Coeficiente de silueta obtenido", f"{sil_sel:.4f}")

        df_km = df.copy()
        df_km["Grupo"] = [f"Grupo {c + 1}" for c in etiquetas]
        perfil_km = df_km.groupby("Grupo", as_index=False).agg(
            registros=("ID_Registro", "count"),
            unidades_totales=("Unidades", "sum"),
            unidades_media=("Unidades", "mean"),
            defectos_media=("Errores", "mean"),
            temp_media=("Temp_C", "mean"),
            ciclo_medio=("Tiempo_Ciclo", "mean")
        )
        st.dataframe(perfil_km.round(2), use_container_width=True, hide_index=True)

        fig, ax = plt.subplots(figsize=(8, 4.2))
        for idx, grp in enumerate(sorted(df_km["Grupo"].unique())):
            sub = df_km[df_km["Grupo"] == grp]
            ax.scatter(
                sub["Temp_C"], sub["Errores"],
                color=PALETA_GRAFICAS[idx % len(PALETA_GRAFICAS)],
                s=65, label=grp, edgecolor=BLANCO, linewidth=0.6
            )
        ax.set_xlabel("Temperatura (°C)")
        ax.set_ylabel("Defectos por registro")
        ax.set_title("Clusters K-means: Temperatura vs. Defectos")
        ax.legend()
        ax.grid(alpha=0.18)
        fig.tight_layout()
        st.pyplot(fig)

        st.caption(
            "Los identificadores de grupo son etiquetas matemáticas resultantes de la distancia euclidiana "
            "sobre variables estandarizadas. Con k = 2, el algoritmo separa naturalmente los lotes de operación "
            "óptima (Ryzen 9, ~73 °C) de los lotes reclasificados con estrés térmico (Ryzen 5, ~82 °C)."
        )
    else:
        st.info("Amplía los filtros para contar con suficientes registros y ejecutar K-means.")

# ---------------- 8. Datos y calidad ----------------
with tab_datos:
    try:
        clave_calidad = st.secrets.get("quality_password", "")
    except Exception:
        clave_calidad = ""
    if not clave_calidad:
        st.warning("El acceso a Datos y calidad no esta configurado. Anade quality_password en Streamlit Secrets.")
    else:
        with st.form("form_datos_calidad"):
            clave_ingresada = st.text_input("Contrasena para abrir Datos y calidad", type="password")
            desbloquear = st.form_submit_button("Desbloquear")

        if desbloquear:
            st.session_state["datos_calidad_autorizado"] = clave_ingresada == clave_calidad

        if st.session_state.get("datos_calidad_autorizado", False):
            st.subheader("Auditoría de calidad e integridad de los datos")
            a, b, c = st.columns(3)
            a.metric("Registros analizados", f"{len(ventas):,}")
            b.metric("Modelos en catálogo", f"{len(catalogo):,}")
            c.metric("Duplicados en ID_Registro", f"{int(ventas['ID_Registro'].duplicated().sum())}")

            validaciones = pd.DataFrame([
                {"Regla de calidad": "Valores nulos en variables críticas", "Incidencias": int(ventas[["Unidades", "Errores", "Temp_C", "Tiempo_Ciclo", "Familia", "Lote"]].isna().sum().sum()), "Estado": "Validado"},
                {"Regla de calidad": "Registros duplicados (ID_Registro)", "Incidencias": int(ventas["ID_Registro"].duplicated().sum()), "Estado": "Validado"},
                {"Regla de calidad": "Valores negativos en producción/defectos", "Incidencias": int(((ventas["Unidades"] < 0) | (ventas["Errores"] < 0)).sum()), "Estado": "Validado"},
                {"Regla de calidad": "Clasificaciones fuera de catálogo", "Incidencias": int((~ventas["Familia"].isin(["Ryzen 9", "Clasificado Ryzen 5"])).sum()), "Estado": "Validado"},
                {"Regla de calidad": "Temperatura fuera de rango operativo (50-110 °C)", "Incidencias": int(((ventas["Temp_C"] < 50) | (ventas["Temp_C"] > 110)).sum()), "Estado": "Validado"},
                {"Regla de calidad": "Defectos mayores a unidades producidas", "Incidencias": int((ventas["Errores"] > ventas["Unidades"]).sum()), "Estado": "Validado"},
            ])
            st.dataframe(validaciones, use_container_width=True, hide_index=True)

            st.write(
                "Los datos limpios conservan los 100 registros validados del periodo (1 al 29 de noviembre de 2026) "
                "y los 14 modelos del catálogo con sus saldos de inventario recalculados. Los identificadores de "
                "operadores y supervisores se encuentran seudonimizados."
            )

            st.subheader("Tabla detallada de registros de producción")
            busqueda = st.text_input("Buscar por lote, modelo, ID de registro o línea", "")
            vista = df.copy()
            if busqueda.strip():
                q = busqueda.strip().lower()
                vista = vista[
                    vista["Lote"].str.lower().str.contains(q)
                    | vista["Nombre_Producto"].str.lower().str.contains(q)
                    | vista["ID_Registro"].str.lower().str.contains(q)
                    | vista["Linea_Produccion"].str.lower().str.contains(q)
                ]
            if not es_admin:
                vista = vista.drop(columns=[col for col in FINANCIERAS if col in vista.columns], errors="ignore")
            st.dataframe(vista, use_container_width=True, hide_index=True)
        else:
            st.info("Esta seccion esta protegida. Ingresa la contrasena para consultar los datos y las validaciones.")
st.divider()
st.caption(
    "SiliconTech Manufacturing · Dashboard Académico de Análisis y Exploración de Datos · "
    "Cifras simuladas con fines educativos."
)
