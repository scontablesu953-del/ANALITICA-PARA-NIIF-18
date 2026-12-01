"""
Dashboard EDA – NIIF 18 (Presentación e Información a Revelar en los Estados Financieros)
Simulación aplicada a entidades de los Grupos 2 y 3 en Colombia, por sector económico.

IMPORTANTE: los datos son ALEATORIOS (sintéticos) y tienen fines académicos.
En Colombia, la NIIF 18 se está incorporando al marco técnico del Grupo 1 (DUR 2420 de 2015).
Para los Grupos 2 (NIIF para las PYMES) y 3 (NIF Microempresas) este tablero es un
ejercicio de simulación de cómo se verían sus estados con la estructura de NIIF 18.

Ejecutar localmente:  streamlit run app.py
"""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="NIIF 18 · Grupos 2 y 3 · EDA",
    page_icon="📊",
    layout="wide",
)

# ---------------------------------------------------------------------------
# 1. PARÁMETROS SECTORIALES
#    Rangos expresados como proporción de los ingresos ordinarios.
#    "actividad_principal": según NIIF 18, si la actividad principal de la
#    entidad es invertir en activos o financiar clientes, ciertos ingresos y
#    gastos que normalmente irían a Inversión/Financiación se clasifican en
#    la categoría OPERATIVA.
# ---------------------------------------------------------------------------
SECTORES = {
    "Agropecuario": dict(
        ciiu="A", p_g3=0.45, mb=(0.15, 0.32), gv=(0.02, 0.05), ga=(0.05, 0.09),
        da=(0.04, 0.09), emp=(0.12, 0.22), inv=(0.000, 0.010), rot=(0.6, 1.1),
        deuda=(0.30, 0.60), actividad_principal="General",
        presentacion=("Naturaleza", "Función", "Mixta"), pres_p=(0.5, 0.3, 0.2),
        nota=("Los cambios en el valor razonable de activos biológicos y productos agrícolas "
              "se presentan en la categoría OPERATIVA. Es común presentar gastos por naturaleza "
              "(insumos, mano de obra, depreciación de plantaciones)."),
    ),
    "Manufactura": dict(
        ciiu="C", p_g3=0.25, mb=(0.22, 0.38), gv=(0.05, 0.09), ga=(0.06, 0.10),
        da=(0.03, 0.07), emp=(0.10, 0.18), inv=(0.000, 0.012), rot=(0.9, 1.4),
        deuda=(0.35, 0.60), actividad_principal="General",
        presentacion=("Función", "Mixta", "Naturaleza"), pres_p=(0.6, 0.25, 0.15),
        nota=("Si presenta gastos por FUNCIÓN (costo de ventas), NIIF 18 exige revelar en una "
              "nota única la depreciación, amortización, beneficios a empleados y deterioro "
              "incluidos en cada partida funcional."),
    ),
    "Construcción": dict(
        ciiu="F", p_g3=0.30, mb=(0.12, 0.25), gv=(0.01, 0.03), ga=(0.05, 0.09),
        da=(0.02, 0.05), emp=(0.15, 0.25), inv=(0.000, 0.015), rot=(0.5, 0.9),
        deuda=(0.45, 0.75), actividad_principal="General",
        presentacion=("Función", "Mixta", "Naturaleza"), pres_p=(0.5, 0.3, 0.2),
        nota=("Los intereses de créditos constructor no capitalizados van a FINANCIACIÓN. "
              "Los rendimientos de encargos fiduciarios con excedentes de liquidez van a INVERSIÓN."),
    ),
    "Comercio": dict(
        ciiu="G", p_g3=0.50, mb=(0.18, 0.30), gv=(0.06, 0.11), ga=(0.04, 0.08),
        da=(0.01, 0.03), emp=(0.06, 0.12), inv=(0.000, 0.008), rot=(1.5, 2.6),
        deuda=(0.40, 0.70), actividad_principal="General",
        presentacion=("Función", "Mixta", "Naturaleza"), pres_p=(0.55, 0.3, 0.15),
        nota=("La diferencia en cambio de proveedores del exterior se clasifica en la misma "
              "categoría que la partida que la origina: OPERATIVA. La de un préstamo en dólares, "
              "en FINANCIACIÓN."),
    ),
    "Transporte y logística": dict(
        ciiu="H", p_g3=0.35, mb=(0.15, 0.28), gv=(0.01, 0.03), ga=(0.05, 0.09),
        da=(0.07, 0.14), emp=(0.15, 0.25), inv=(0.000, 0.008), rot=(0.7, 1.2),
        deuda=(0.45, 0.75), actividad_principal="General",
        presentacion=("Naturaleza", "Mixta", "Función"), pres_p=(0.45, 0.35, 0.2),
        nota=("Alta depreciación de flota: el EBITDA ajustado suele usarse como Medida de "
              "Rendimiento Definida por la Gerencia (MPM), que exige conciliación con el subtotal "
              "NIIF más cercano. Intereses de arrendamientos de flota → FINANCIACIÓN."),
    ),
    "Alojamiento y comida": dict(
        ciiu="I", p_g3=0.60, mb=(0.35, 0.55), gv=(0.03, 0.06), ga=(0.10, 0.16),
        da=(0.04, 0.08), emp=(0.20, 0.32), inv=(0.000, 0.005), rot=(0.6, 1.1),
        deuda=(0.35, 0.65), actividad_principal="General",
        presentacion=("Naturaleza", "Mixta", "Función"), pres_p=(0.5, 0.3, 0.2),
        nota=("Las propinas y servicios recaudados para terceros no son ingresos. Los gastos "
              "de cierre temporal o reestructuración pueden revelarse como partidas inusuales."),
    ),
    "Información y comunicaciones": dict(
        ciiu="J", p_g3=0.30, mb=(0.40, 0.65), gv=(0.06, 0.12), ga=(0.10, 0.16),
        da=(0.05, 0.12), emp=(0.25, 0.40), inv=(0.000, 0.015), rot=(0.7, 1.3),
        deuda=(0.25, 0.50), actividad_principal="General",
        presentacion=("Mixta", "Naturaleza", "Función"), pres_p=(0.4, 0.4, 0.2),
        nota=("La amortización de software desarrollado y licencias es operativa; suele "
              "ajustarse en MPM tipo 'EBITDA' o 'resultado operativo ajustado'."),
    ),
    "Actividades profesionales": dict(
        ciiu="M", p_g3=0.55, mb=(0.45, 0.70), gv=(0.03, 0.07), ga=(0.15, 0.25),
        da=(0.01, 0.03), emp=(0.35, 0.55), inv=(0.000, 0.010), rot=(1.0, 1.8),
        deuda=(0.20, 0.45), actividad_principal="General",
        presentacion=("Naturaleza", "Mixta", "Función"), pres_p=(0.6, 0.3, 0.1),
        nota=("Los beneficios a empleados dominan la estructura de gastos; la presentación por "
              "NATURALEZA suele dar información más útil (NIIF 18, principios de agregación)."),
    ),
    "Salud": dict(
        ciiu="Q", p_g3=0.35, mb=(0.20, 0.35), gv=(0.01, 0.03), ga=(0.08, 0.13),
        da=(0.03, 0.06), emp=(0.30, 0.45), inv=(0.000, 0.008), rot=(0.8, 1.4),
        deuda=(0.40, 0.70), actividad_principal="General",
        presentacion=("Función", "Mixta", "Naturaleza"), pres_p=(0.45, 0.35, 0.2),
        nota=("El deterioro de cartera con EPS y ADRES es OPERATIVO y suele ser material: "
              "debe desagregarse si no es similar a las demás partidas."),
    ),
    "Educación": dict(
        ciiu="P", p_g3=0.40, mb=(0.30, 0.50), gv=(0.02, 0.05), ga=(0.12, 0.20),
        da=(0.03, 0.07), emp=(0.40, 0.55), inv=(0.000, 0.012), rot=(0.5, 1.0),
        deuda=(0.20, 0.45), actividad_principal="General",
        presentacion=("Naturaleza", "Función", "Mixta"), pres_p=(0.5, 0.3, 0.2),
        nota=("Matrículas cobradas por anticipado son ingreso diferido. Rendimientos de "
              "excedentes en fiducias (común en ESAL) se clasifican en INVERSIÓN."),
    ),
    "Inmobiliario (renta)": dict(
        ciiu="L", p_g3=0.30, mb=(0.55, 0.75), gv=(0.01, 0.03), ga=(0.08, 0.14),
        da=(0.02, 0.05), emp=(0.05, 0.10), inv=(0.10, 0.25), rot=(0.10, 0.25),
        deuda=(0.30, 0.60), actividad_principal="Invertir en activos",
        presentacion=("Naturaleza", "Función", "Mixta"), pres_p=(0.5, 0.3, 0.2),
        nota=("Actividad principal = INVERTIR EN ACTIVOS: los arrendamientos y cambios en "
              "valor razonable de propiedades de inversión se clasifican en la categoría "
              "OPERATIVA, no en Inversión."),
    ),
    "Financiero solidario": dict(
        ciiu="K", p_g3=0.15, mb=(0.50, 0.70), gv=(0.02, 0.04), ga=(0.12, 0.20),
        da=(0.01, 0.03), emp=(0.12, 0.20), inv=(0.02, 0.06), rot=(0.12, 0.22),
        deuda=(0.65, 0.85), actividad_principal="Financiar clientes",
        presentacion=("Función", "Naturaleza", "Mixta"), pres_p=(0.5, 0.3, 0.2),
        nota=("Cooperativas de ahorro y crédito y fondos de empleados: actividad principal = "
              "FINANCIAR CLIENTES. Intereses de cartera y de depósitos de asociados son "
              "OPERATIVOS. Ojo: excepciones locales para cartera y aportes sociales."),
    ),
}

SECTOR_LIST = list(SECTORES.keys())

COLS_MONETARIAS = [
    "ingresos_ordinarios", "costo_ventas", "utilidad_bruta", "gastos_ventas",
    "gastos_administracion", "deterioro_cartera", "otros_operativos_neto",
    "partidas_inusuales", "resultado_operativo", "ingresos_inversion",
    "resultado_inversion", "resultado_antes_financiacion_impuestos",
    "gastos_financiacion", "utilidad_antes_impuestos", "impuesto_ganancias",
    "operaciones_discontinuadas", "utilidad_neta", "depreciacion_amortizacion",
    "beneficios_empleados", "ebitda_ajustado_mpm", "activos_totales",
    "pasivos_totales", "patrimonio", "intereses_pagados_flujo",
    "dividendos_recibidos_flujo",
]

RATIOS = [
    "margen_bruto", "margen_operativo", "margen_antes_fin_imp", "margen_neto",
    "roa", "roe", "endeudamiento", "cobertura_intereses",
]

DEPARTAMENTOS = ["Bogotá D.C.", "Antioquia", "Valle del Cauca", "Atlántico", "Santander",
                 "Cundinamarca", "Bolívar", "Risaralda", "Caldas", "Norte de Santander",
                 "Tolima", "Meta", "Huila", "Nariño", "Boyacá"]
P_DEPTO = np.array([28, 16, 11, 7, 6, 6, 4, 3, 3, 3, 3, 3, 2, 2, 3], dtype=float)
P_DEPTO = P_DEPTO / P_DEPTO.sum()


# ---------------------------------------------------------------------------
# 2. GENERADOR DE DATOS ALEATORIOS
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner="Generando datos sintéticos…")
def generar_datos(n_empresas: int, semilla: int, pct_nulos: float, pct_atipicos: float) -> pd.DataFrame:
    rng = np.random.default_rng(semilla)
    u = lambda r: rng.uniform(*r)  # noqa: E731
    filas = []

    for i in range(1, n_empresas + 1):
        sector = rng.choice(SECTOR_LIST)
        p = SECTORES[sector]
        grupo = "Grupo 3" if rng.random() < p["p_g3"] else "Grupo 2"
        marco = "NIF Microempresas (Anexo 3)" if grupo == "Grupo 3" else "NIIF para las PYMES (Anexo 2)"
        depto = rng.choice(DEPARTAMENTOS, p=P_DEPTO)

        # Escala (millones de COP)
        if grupo == "Grupo 2":
            ingresos_base = float(np.clip(rng.lognormal(np.log(9000), 0.85), 1200, 150000))
            empleados = int(rng.integers(11, 200))
        else:
            ingresos_base = float(np.clip(rng.lognormal(np.log(450), 0.6), 40, 1500))
            empleados = int(rng.integers(1, 11))

        presentacion = rng.choice(p["presentacion"], p=p["pres_p"])
        regimen = "Ordinario"
        if grupo == "Grupo 3" and rng.random() < 0.45:
            regimen = "Simple (RST)"
        usa_mpm = rng.random() < (0.60 if grupo == "Grupo 2" else 0.15)
        tiene_disc = grupo == "Grupo 2" and rng.random() < 0.05

        # Estructura relativamente estable entre años
        mb, gv, ga, da_r, emp_r = u(p["mb"]), u(p["gv"]), u(p["ga"]), u(p["da"]), u(p["emp"])
        inv_r, rot, deuda_r = u(p["inv"]), u(p["rot"]), u(p["deuda"])
        tasa_interes = u((0.10, 0.17))

        ingresos = ingresos_base
        for anio in (2025, 2026):
            if anio == 2026:
                ingresos *= 1 + rng.normal(0.06, 0.09)
                mb = float(np.clip(mb + rng.normal(0, 0.02), 0.05, 0.9))

            ingresos_ord = ingresos
            costo = ingresos_ord * (1 - mb)
            ub = ingresos_ord - costo
            g_ventas = ingresos_ord * gv
            g_admin = ingresos_ord * ga
            deterioro = ingresos_ord * u((0.002, 0.03 if sector == "Salud" else 0.012))
            otros_op = ingresos_ord * rng.normal(0.0, 0.006)
            inusual = -ingresos_ord * u((0.005, 0.04)) if rng.random() < 0.12 else 0.0
            dep_amort = ingresos_ord * da_r
            benef_emp = ingresos_ord * emp_r

            activos = ingresos_ord / rot
            pasivos = activos * deuda_r
            patrimonio = activos - pasivos
            deuda_fin = pasivos * u((0.35, 0.65))

            ingresos_inv = ingresos_ord * inv_r + activos * u((0.0, 0.01))
            gastos_fin = deuda_fin * tasa_interes

            # ---- Clasificación NIIF 18 según actividad principal ----
            res_op = ub - g_ventas - g_admin - deterioro + otros_op + inusual
            if p["actividad_principal"] == "Invertir en activos":
                res_op += ingresos_inv          # ingresos de propiedades de inversión → operativa
                res_inv = 0.0
                gastos_fin_clasif = gastos_fin  # préstamos de la entidad → financiación
            elif p["actividad_principal"] == "Financiar clientes":
                res_op += ingresos_inv          # rendimientos/intereses de cartera → operativa
                res_inv = 0.0
                res_op -= gastos_fin * 0.7      # intereses de depósitos de asociados → operativa
                gastos_fin_clasif = gastos_fin * 0.3
            else:
                res_inv = ingresos_inv - ingresos_inv * u((0.0, 0.1))
                gastos_fin_clasif = gastos_fin

            rafi = res_op + res_inv            # Resultado antes de financiación e impuestos
            uai = rafi - gastos_fin_clasif

            if regimen == "Simple (RST)":
                impuesto = ingresos_ord * u((0.012, 0.059))  # tarifa simulada sobre ingresos
            else:
                impuesto = max(uai, 0) * 0.35                 # tarifa general (simplificada)

            disc = ingresos_ord * rng.normal(-0.01, 0.01) if tiene_disc else 0.0
            utilidad_neta = uai - impuesto + disc
            ebitda_aj = res_op + dep_amort - inusual if usa_mpm else np.nan

            filas.append(dict(
                id_empresa=f"EMP-{i:04d}", anio=anio, sector=sector, ciiu_seccion=p["ciiu"],
                grupo=grupo, marco_tecnico=marco, departamento=depto, empleados=empleados,
                regimen_tributario=regimen, actividad_principal_niif18=p["actividad_principal"],
                presentacion_gastos=presentacion, usa_mpm=bool(usa_mpm),
                ingresos_ordinarios=ingresos_ord, costo_ventas=costo, utilidad_bruta=ub,
                gastos_ventas=g_ventas, gastos_administracion=g_admin,
                deterioro_cartera=deterioro, otros_operativos_neto=otros_op,
                partidas_inusuales=inusual, resultado_operativo=res_op,
                ingresos_inversion=ingresos_inv, resultado_inversion=res_inv,
                resultado_antes_financiacion_impuestos=rafi,
                gastos_financiacion=gastos_fin_clasif, utilidad_antes_impuestos=uai,
                impuesto_ganancias=impuesto, operaciones_discontinuadas=disc,
                utilidad_neta=utilidad_neta, depreciacion_amortizacion=dep_amort,
                beneficios_empleados=benef_emp, ebitda_ajustado_mpm=ebitda_aj,
                activos_totales=activos, pasivos_totales=pasivos, patrimonio=patrimonio,
                intereses_pagados_flujo=gastos_fin,           # NIIF 18 → flujo de FINANCIACIÓN
                dividendos_recibidos_flujo=res_inv * 0.4,     # NIIF 18 → flujo de INVERSIÓN
            ))

    df = pd.DataFrame(filas)

    # ---- Atípicos (escala) ----
    n_at = int(len(df) * pct_atipicos / 100)
    if n_at:
        idx = rng.choice(df.index, n_at, replace=False)
        factor = rng.uniform(4, 10, n_at)
        cols = [c for c in COLS_MONETARIAS if c != "ebitda_ajustado_mpm"]
        df.loc[idx, cols] = df.loc[idx, cols].mul(factor, axis=0)
        df.loc[idx, "ebitda_ajustado_mpm"] = df.loc[idx, "ebitda_ajustado_mpm"] * factor

    # ---- Ratios ----
    df = calcular_ratios(df)

    # ---- Faltantes (simulan información no reportada) ----
    for col in ["empleados", "beneficios_empleados", "depreciacion_amortizacion", "departamento", "deterioro_cartera"]:
        mask = rng.random(len(df)) < pct_nulos / 100
        df.loc[mask, col] = np.nan

    return df


def calcular_ratios(df: pd.DataFrame) -> pd.DataFrame:
    ing = df["ingresos_ordinarios"].replace(0, np.nan)
    df["margen_bruto"] = df["utilidad_bruta"] / ing
    df["margen_operativo"] = df["resultado_operativo"] / ing
    df["margen_antes_fin_imp"] = df["resultado_antes_financiacion_impuestos"] / ing
    df["margen_neto"] = df["utilidad_neta"] / ing
    df["roa"] = df["utilidad_neta"] / df["activos_totales"]
    df["roe"] = df["utilidad_neta"] / df["patrimonio"].replace(0, np.nan)
    df["endeudamiento"] = df["pasivos_totales"] / df["activos_totales"]
    df["cobertura_intereses"] = (
        df["resultado_antes_financiacion_impuestos"] / df["gastos_financiacion"].replace(0, np.nan)
    )
    return df


def fmt_mm(x: float) -> str:
    return f"$ {x:,.0f} M"


# ---------------------------------------------------------------------------
# 3. BARRA LATERAL
# ---------------------------------------------------------------------------
st.sidebar.header("⚙️ Parámetros de simulación")
n_empresas = st.sidebar.slider("Número de empresas", 50, 2000, 400, step=50)
semilla = st.sidebar.number_input("Semilla aleatoria", 0, 99999, 2026, step=1)
pct_nulos = st.sidebar.slider("% de datos faltantes", 0.0, 20.0, 5.0, step=0.5)
pct_atipicos = st.sidebar.slider("% de empresas atípicas", 0.0, 10.0, 2.0, step=0.5)

df_full = generar_datos(n_empresas, int(semilla), pct_nulos, pct_atipicos)

st.sidebar.header("🔎 Filtros")
f_grupo = st.sidebar.multiselect("Grupo", ["Grupo 2", "Grupo 3"], default=["Grupo 2", "Grupo 3"])
f_sector = st.sidebar.multiselect("Sector", SECTOR_LIST, default=SECTOR_LIST)
f_anio = st.sidebar.radio("Año", [2026, 2025], horizontal=True)

df_ambos = df_full[df_full["grupo"].isin(f_grupo) & df_full["sector"].isin(f_sector)]
df = df_ambos[df_ambos["anio"] == f_anio]

st.sidebar.caption("Cifras en millones de pesos colombianos (COP). Datos 100 % sintéticos.")

# ---------------------------------------------------------------------------
# 4. ENCABEZADO
# ---------------------------------------------------------------------------
st.title("📊 NIIF 18 en Colombia · Simulación para Grupos 2 y 3")
st.markdown(
    "Análisis exploratorio de datos (EDA) sobre estados de resultados **sintéticos** "
    "estructurados con las categorías de la NIIF 18: **Operación, Inversión, Financiación, "
    "Impuesto a las ganancias y Operaciones discontinuadas**, con los nuevos subtotales "
    "obligatorios y las Medidas de Rendimiento Definidas por la Gerencia (MPM)."
)
st.info(
    "**Nota normativa:** la NIIF 18 se está incorporando al marco técnico del **Grupo 1** "
    "(DUR 2420 de 2015). Los Grupos 2 (NIIF para las PYMES) y 3 (NIF Microempresas) no están "
    "obligados a aplicarla; este tablero es un ejercicio académico de simulación.",
    icon="⚖️",
)

if df.empty:
    st.warning("No hay datos con los filtros seleccionados.")
    st.stop()

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Empresas", f"{df['id_empresa'].nunique():,}")
k2.metric("Ingresos totales", fmt_mm(df["ingresos_ordinarios"].sum()))
k3.metric("Resultado operativo", fmt_mm(df["resultado_operativo"].sum()))
k4.metric("Margen operativo mediano", f"{df['margen_operativo'].median():.1%}")
k5.metric("Empresas que usan MPM", f"{df['usa_mpm'].mean():.0%}")

tabs = st.tabs([
    "🗂️ Datos", "🧹 Calidad", "📈 Univariado", "🏭 Por sector",
    "🧾 Estructura NIIF 18", "🔗 Correlaciones y atípicos", "📐 MPM y revelaciones",
    "📚 Aplicación sectorial",
])

# ---- TAB 1: Datos ----------------------------------------------------------
with tabs[0]:
    st.subheader("Conjunto de datos generado")
    st.dataframe(df, width="stretch", height=420)
    c1, c2 = st.columns(2)
    c1.download_button("⬇️ Descargar CSV (año filtrado)", df.to_csv(index=False).encode("utf-8-sig"),
                       f"niif18_g2g3_{f_anio}.csv", "text/csv")
    c2.download_button("⬇️ Descargar CSV (2025 y 2026)", df_ambos.to_csv(index=False).encode("utf-8-sig"),
                       "niif18_g2g3_comparativo.csv", "text/csv")
    st.markdown("**Distribución de empresas por grupo y sector**")
    conteo = df.groupby(["sector", "grupo"]).size().reset_index(name="empresas")
    fig = px.bar(conteo, x="sector", y="empresas", color="grupo", barmode="group")
    fig.update_layout(xaxis_title=None, legend_title=None)
    st.plotly_chart(fig, width="stretch")

# ---- TAB 2: Calidad --------------------------------------------------------
with tabs[1]:
    st.subheader("Calidad de los datos")
    c1, c2, c3 = st.columns(3)
    c1.metric("Filas", f"{len(df):,}")
    c2.metric("Columnas", df.shape[1])
    c3.metric("Duplicados", int(df.duplicated(subset=["id_empresa", "anio"]).sum()))

    nulos = df.isna().sum().reset_index()
    nulos.columns = ["variable", "faltantes"]
    nulos["% faltantes"] = nulos["faltantes"] / len(df) * 100
    nulos = nulos[nulos["faltantes"] > 0].sort_values("faltantes", ascending=False)
    if nulos.empty:
        st.success("No hay valores faltantes.")
    else:
        fig = px.bar(nulos, x="variable", y="% faltantes", text_auto=".1f")
        fig.update_layout(xaxis_title=None)
        st.plotly_chart(fig, width="stretch")
        st.caption("`ebitda_ajustado_mpm` es nulo de forma estructural cuando la entidad no usa MPM.")

    st.markdown("**Tipos de datos**")
    st.dataframe(df.dtypes.astype(str).rename("tipo").to_frame().T, width="stretch")
    st.markdown("**Estadística descriptiva (variables numéricas)**")
    st.dataframe(df.describe().T.style.format("{:,.2f}"), width="stretch")
    st.markdown("**Variables categóricas**")
    cat_cols = ["sector", "grupo", "marco_tecnico", "departamento", "regimen_tributario",
                "actividad_principal_niif18", "presentacion_gastos"]
    st.dataframe(df[cat_cols].describe().T, width="stretch")

# ---- TAB 3: Univariado -----------------------------------------------------
with tabs[2]:
    st.subheader("Distribución de variables")
    opciones = COLS_MONETARIAS + RATIOS + ["empleados"]
    var = st.selectbox("Variable", opciones, index=opciones.index("margen_operativo"))
    log_x = st.checkbox("Escala logarítmica (solo valores positivos)", value=var in COLS_MONETARIAS)
    datos = df[[var, "grupo", "sector"]].dropna()
    if log_x:
        datos = datos[datos[var] > 0]
    c1, c2 = st.columns(2)
    fig = px.histogram(datos, x=var, color="grupo", nbins=50, marginal="box",
                       barmode="overlay", opacity=0.7, log_x=log_x)
    c1.plotly_chart(fig, width="stretch")
    fig = px.violin(datos, y=var, x="grupo", color="grupo", box=True, points="outliers", log_y=log_x)
    c2.plotly_chart(fig, width="stretch")
    s = df[var].dropna()
    st.dataframe(pd.DataFrame({
        "media": [s.mean()], "mediana": [s.median()], "desv. est.": [s.std()],
        "asimetría": [s.skew()], "curtosis": [s.kurt()], "mín": [s.min()], "máx": [s.max()],
    }).style.format("{:,.4f}"), width="stretch")

# ---- TAB 4: Por sector -----------------------------------------------------
with tabs[3]:
    st.subheader("Comparación sectorial")
    ratio = st.selectbox("Indicador", RATIOS, index=1, key="ratio_sector")
    c1, c2 = st.columns(2)
    med = df.groupby(["sector", "grupo"])[ratio].median().reset_index()
    fig = px.bar(med, x=ratio, y="sector", color="grupo", barmode="group", orientation="h",
                 title=f"Mediana de {ratio} por sector")
    fig.update_layout(yaxis_title=None, xaxis_tickformat=".0%" if ratio != "cobertura_intereses" else None)
    c1.plotly_chart(fig, width="stretch")
    fig = px.box(df, x=ratio, y="sector", color="grupo", points=False, title=f"Dispersión de {ratio}")
    fig.update_layout(yaxis_title=None)
    c2.plotly_chart(fig, width="stretch")

    st.markdown("**Participación en ingresos**")
    tm = df.groupby(["grupo", "sector"])["ingresos_ordinarios"].sum().reset_index()
    fig = px.treemap(tm, path=["grupo", "sector"], values="ingresos_ordinarios")
    st.plotly_chart(fig, width="stretch")

    st.markdown("**Crecimiento de ingresos 2025 → 2026 por sector (mediana)**")
    pv = df_ambos.pivot_table(index=["id_empresa", "sector"], columns="anio",
                              values="ingresos_ordinarios").reset_index()
    if {2025, 2026}.issubset(pv.columns):
        pv["crecimiento"] = pv[2026] / pv[2025] - 1
        cr = pv.groupby("sector")["crecimiento"].median().sort_values().reset_index()
        fig = px.bar(cr, x="crecimiento", y="sector", orientation="h", text_auto=".1%")
        fig.update_layout(xaxis_tickformat=".0%", yaxis_title=None)
        st.plotly_chart(fig, width="stretch")

# ---- TAB 5: Estructura NIIF 18 ---------------------------------------------
with tabs[4]:
    st.subheader("Estado de resultados agregado con estructura NIIF 18")
    c1, c2 = st.columns(2)
    sec_sel = c1.selectbox("Sector", ["Todos"] + f_sector)
    grp_sel = c2.selectbox("Grupo", ["Todos"] + f_grupo)
    d = df.copy()
    if sec_sel != "Todos":
        d = d[d["sector"] == sec_sel]
    if grp_sel != "Todos":
        d = d[d["grupo"] == grp_sel]

    if d.empty:
        st.warning("Sin datos para esa combinación.")
    else:
        s = d[COLS_MONETARIAS].sum()
        otros_op = (s["resultado_operativo"] - s["utilidad_bruta"] + s["gastos_ventas"]
                    + s["gastos_administracion"] + s["deterioro_cartera"])
        pasos = [
            ("Ingresos ordinarios", s["ingresos_ordinarios"], "absolute"),
            ("Costo de ventas", -s["costo_ventas"], "relative"),
            ("Gastos de ventas", -s["gastos_ventas"], "relative"),
            ("Gastos de administración", -s["gastos_administracion"], "relative"),
            ("Deterioro de cartera", -s["deterioro_cartera"], "relative"),
            ("Otros operativos e inusuales", otros_op, "relative"),
            ("RESULTADO OPERATIVO", s["resultado_operativo"], "total"),
            ("Categoría inversión", s["resultado_inversion"], "relative"),
            ("RESULTADO ANTES DE FINANCIACIÓN E IMPUESTOS", s["resultado_antes_financiacion_impuestos"], "total"),
            ("Categoría financiación", -s["gastos_financiacion"], "relative"),
            ("Impuesto a las ganancias", -s["impuesto_ganancias"], "relative"),
            ("Operaciones discontinuadas", s["operaciones_discontinuadas"], "relative"),
            ("RESULTADO DEL PERIODO", s["utilidad_neta"], "total"),
        ]
        fig = go.Figure(go.Waterfall(
            x=[p[0] for p in pasos], y=[p[1] for p in pasos], measure=[p[2] for p in pasos],
            texttemplate="%{y:,.0f}", textposition="outside",
        ))
        fig.update_layout(height=520, yaxis_title="Millones COP", showlegend=False)
        st.plotly_chart(fig, width="stretch")

        tabla = pd.DataFrame({"Partida": [p[0] for p in pasos], "Millones COP": [p[1] for p in pasos]})
        tabla["% de ingresos"] = tabla["Millones COP"] / s["ingresos_ordinarios"]
        st.dataframe(tabla.style.format({"Millones COP": "{:,.0f}", "% de ingresos": "{:.1%}"}),
                     width="stretch", hide_index=True)

    st.markdown("**Peso de cada categoría NIIF 18 sobre ingresos, por sector**")
    cat = df.groupby("sector")[["ingresos_ordinarios", "resultado_operativo", "resultado_inversion",
                                "gastos_financiacion", "impuesto_ganancias"]].sum()
    cat_pct = pd.DataFrame({
        "Operación": cat["resultado_operativo"] / cat["ingresos_ordinarios"],
        "Inversión": cat["resultado_inversion"] / cat["ingresos_ordinarios"],
        "Financiación": -cat["gastos_financiacion"] / cat["ingresos_ordinarios"],
        "Impuesto": -cat["impuesto_ganancias"] / cat["ingresos_ordinarios"],
    }).reset_index().melt(id_vars="sector", var_name="categoría", value_name="% ingresos")
    fig = px.bar(cat_pct, x="sector", y="% ingresos", color="categoría", barmode="relative")
    fig.update_layout(yaxis_tickformat=".0%", xaxis_title=None)
    st.plotly_chart(fig, width="stretch")
    st.caption("En 'Inmobiliario (renta)' y 'Financiero solidario' la categoría de inversión es cero: "
               "por su actividad principal, esos ingresos se clasifican en la categoría operativa.")

# ---- TAB 6: Correlaciones y atípicos ---------------------------------------
with tabs[5]:
    st.subheader("Correlaciones")
    metodo = st.radio("Método", ["spearman", "pearson"], horizontal=True)
    vars_corr = ["ingresos_ordinarios", "activos_totales", "empleados", "beneficios_empleados",
                 "depreciacion_amortizacion"] + RATIOS
    corr = df[vars_corr].corr(method=metodo)
    fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1, aspect="auto")
    fig.update_layout(height=600)
    st.plotly_chart(fig, width="stretch")

    st.markdown("**Relación entre variables**")
    c1, c2 = st.columns(2)
    xv = c1.selectbox("Eje X", COLS_MONETARIAS + RATIOS, index=COLS_MONETARIAS.index("activos_totales"))
    yv = c2.selectbox("Eje Y", COLS_MONETARIAS + RATIOS, index=COLS_MONETARIAS.index("ingresos_ordinarios"))
    sc = df[(df[xv] > 0) & (df[yv] > 0)] if (xv in COLS_MONETARIAS and yv in COLS_MONETARIAS) else df
    fig = px.scatter(sc, x=xv, y=yv, color="sector", symbol="grupo", hover_data=["id_empresa"],
                     log_x=xv in COLS_MONETARIAS, log_y=yv in COLS_MONETARIAS, opacity=0.75)
    fig.update_layout(height=520)
    st.plotly_chart(fig, width="stretch")

    st.subheader("Detección de atípicos (regla IQR por sector)")
    var_out = st.selectbox("Variable", RATIOS + COLS_MONETARIAS, key="out")

    def marcar_iqr(g: pd.DataFrame) -> pd.Series:
        q1, q3 = g[var_out].quantile([0.25, 0.75])
        iqr = q3 - q1
        return (g[var_out] < q1 - 1.5 * iqr) | (g[var_out] > q3 + 1.5 * iqr)

    flags = df.groupby("sector", group_keys=False)[[var_out]].apply(marcar_iqr)
    atip = df.loc[flags[flags].index, ["id_empresa", "sector", "grupo", var_out,
                                        "ingresos_ordinarios", "activos_totales"]]
    st.metric("Registros atípicos", f"{len(atip)} ({len(atip) / len(df):.1%})")
    st.dataframe(atip.sort_values(var_out, ascending=False), width="stretch", hide_index=True)

# ---- TAB 7: MPM y revelaciones ---------------------------------------------
with tabs[6]:
    st.subheader("Medidas de Rendimiento Definidas por la Gerencia (MPM)")
    st.markdown(
        "NIIF 18 exige que las MPM comunicadas al público se revelen en **una sola nota**, "
        "con su **conciliación** frente al subtotal NIIF más directamente comparable, el efecto "
        "fiscal y el efecto en participaciones no controladoras de cada partida conciliatoria."
    )
    c1, c2 = st.columns(2)
    uso = df.groupby(["sector", "grupo"])["usa_mpm"].mean().reset_index()
    fig = px.bar(uso, x="sector", y="usa_mpm", color="grupo", barmode="group", title="% de entidades con MPM")
    fig.update_layout(yaxis_tickformat=".0%", xaxis_title=None, yaxis_title=None)
    c1.plotly_chart(fig, width="stretch")
    pres = df.groupby(["presentacion_gastos", "sector"]).size().reset_index(name="n")
    fig = px.bar(pres, x="sector", y="n", color="presentacion_gastos",
                 title="Presentación de gastos operativos", barmode="stack")
    fig.update_layout(xaxis_title=None, yaxis_title="Entidades")
    c2.plotly_chart(fig, width="stretch")

    st.markdown("**Conciliación ilustrativa: Resultado operativo → EBITDA ajustado (MPM)**")
    mpm = df[df["usa_mpm"]]
    if mpm.empty:
        st.info("Ninguna entidad del filtro usa MPM.")
    else:
        emp_sel = st.selectbox("Entidad", sorted(mpm["id_empresa"].unique()))
        r = mpm[mpm["id_empresa"] == emp_sel].iloc[0]
        da_val = r["depreciacion_amortizacion"]
        da_val = (r["ebitda_ajustado_mpm"] - r["resultado_operativo"] + r["partidas_inusuales"]
                  if pd.isna(da_val) else da_val)
        conc = pd.DataFrame({
            "Concepto": ["Resultado operativo (subtotal NIIF 18)", "(+) Depreciación y amortización",
                         "(+) Partidas inusuales ajustadas", "EBITDA ajustado (MPM)",
                         "Efecto fiscal de los ajustes (35 %)"],
            "Millones COP": [r["resultado_operativo"], da_val, -r["partidas_inusuales"],
                             r["ebitda_ajustado_mpm"], -(da_val - r["partidas_inusuales"]) * 0.35],
        })
        st.caption(f"{r['sector']} · {r['grupo']} · {r['marco_tecnico']} · Año {int(r['anio'])}")
        st.dataframe(conc.style.format({"Millones COP": "{:,.1f}"}), width="stretch", hide_index=True)

    st.markdown("**Nota de gastos por naturaleza (entidades que presentan por función o mixta)**")
    fn = df[df["presentacion_gastos"] != "Naturaleza"]
    if not fn.empty:
        nat = fn.groupby("sector")[["depreciacion_amortizacion", "beneficios_empleados",
                                    "deterioro_cartera", "ingresos_ordinarios"]].sum()
        nat_pct = nat.drop(columns="ingresos_ordinarios").div(nat["ingresos_ordinarios"], axis=0)
        st.dataframe(nat_pct.style.format("{:.1%}"), width="stretch")

# ---- TAB 8: Aplicación sectorial -------------------------------------------
with tabs[7]:
    st.subheader("Aplicación de NIIF 18 por sector")
    guia = pd.DataFrame([
        {"Sector": k, "CIIU": v["ciiu"], "Actividad principal (NIIF 18)": v["actividad_principal"],
         "Presentación de gastos predominante": v["presentacion"][0], "Aplicación práctica": v["nota"]}
        for k, v in SECTORES.items() if k in f_sector
    ])
    st.dataframe(guia, width="stretch", hide_index=True,
                 column_config={"Aplicación práctica": st.column_config.TextColumn(width="large")})

    st.markdown("""
**Cambios clave de NIIF 18 (frente a NIC 1 / Sección 5 de PYMES):**
- Cinco categorías en el estado de resultados: operación, inversión, financiación, impuesto a las ganancias y operaciones discontinuadas.
- Dos subtotales obligatorios: **resultado operativo** y **resultado antes de financiación e impuestos**.
- Revelación de **MPM** en una nota única, con conciliación.
- Principios reforzados de **agregación y desagregación**; se limita el uso de "otros".
- Estado de flujos (NIC 7 modificada): el punto de partida del método indirecto es el resultado operativo; intereses pagados → financiación y dividendos/intereses recibidos → inversión (salvo actividades principales específicas).
""")

st.divider()
st.caption("Elaborado con fines académicos. Datos sintéticos generados aleatoriamente; no representan entidades reales.")
