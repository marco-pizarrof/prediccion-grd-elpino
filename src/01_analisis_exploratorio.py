# -*- coding: utf-8 -*-
# =============================================================================
# 01_analisis_exploratorio.py   (EDA = Exploratory Data Analysis)
# -----------------------------------------------------------------------------
# OBJETIVO: conocer los datos ANTES de entrenar modelos. Respondemos:
#   1) COMPLETITUD : ¿cuántos datos faltan y dónde?
#   2) CORRECTITUD : ¿los valores son válidos? (códigos existen en catálogos,
#                    edades posibles, coherencia sexo/diagnóstico, duplicados)
#   3) OUTLIERS    : ¿hay valores atípicos? (edad, n° de diagnósticos/procedimientos)
#   4) ESTADÍSTICAS DESCRIPTIVAS y GRÁFICOS de las variables relevantes.
#   5) DESBALANCE de clases (GRD y severidad) -> decide cómo entrenar.
#
# CÓMO EJECUTAR:
#   - Todo de una vez (Terminal):  python src/01_analisis_exploratorio.py
#   - Por partes (VS Code / PyCharm): cada bloque que empieza con "# %%" es una
#     CELDA. Haz clic en "Run Cell" (o Shift+Enter) para ejecutar solo ese trozo
#     y ver el resultado abajo/al lado.
# Resultados: resultados/figuras/eda_*.png  y  resultados/tablas/eda_*.csv
# =============================================================================

# %% [1] Importar librerías y nuestro módulo de utilidades
import os                                  # manejo de rutas
import sys                                 # acceso a configuración del intérprete de Python
sys.path.append(os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else "src")
# ^ agrega la carpeta src a la "lista de lugares" donde Python busca módulos,
#   así "import utilidades" funciona aunque ejecutemos desde otra carpeta.
#   ("__file__" no existe dentro de un notebook; por eso el if ... else).

import numpy as np                         # cálculo numérico
import pandas as pd                        # tablas
import matplotlib.pyplot as plt            # gráficos
import seaborn as sns                      # gráficos estadísticos
import utilidades as u                     # NUESTRAS funciones (utilidades.py)

pd.set_option("display.width", 160)        # ancho al imprimir tablas en pantalla
pd.set_option("display.max_columns", 20)   # máximo de columnas a mostrar

# %% [2] Cargar el dataset (SIN limpiar todavía: queremos ver los problemas reales)
df = u.contar_codigos(u.cargar_dataset())  # lee el CSV y agrega n_diag y n_proc
print("Filas (egresos hospitalarios):", df.shape[0])   # shape[0] = número de filas
print("Columnas:", df.shape[1])                        # shape[1] = número de columnas
print(df[["Diag01", "Diag02", "Proced01", "Edad", "Sexo", "GRD", "GRD_desc"]].head())
# head() muestra las 5 primeras filas

# %% [3] Tipos de variables (¿qué es cada columna?)
# - Diag01..Diag35 : CATEGÓRICA NOMINAL (código CIE-10; no tiene orden)
# - Proced01..30   : CATEGÓRICA NOMINAL (código CIE-9-CM)
# - Edad           : NUMÉRICA DISCRETA (años enteros)
# - Sexo           : CATEGÓRICA BINARIA (Mujer/Hombre)
# - GRD            : CATEGÓRICA NOMINAL -> VARIABLE OBJETIVO (lo que queremos predecir)
# - Severidad      : CATEGÓRICA ORDINAL (1 < 2 < 3) -> segunda variable objetivo
tipos = pd.DataFrame({
    "Variable": ["Diag01..Diag35", "Proced01..Proced30", "Edad", "Sexo", "GRD", "Severidad (dígito 6 del GRD)"],
    "Tipo": ["Categórica nominal (CIE-10)", "Categórica nominal (CIE-9-CM)", "Numérica discreta",
             "Categórica binaria", "Categórica nominal (objetivo A)", "Categórica ordinal (objetivo B)"],
    "Valores distintos": [
        pd.unique(df[u.COLS_DIAG].values.ravel()).size - 1,  # ravel aplana la tabla a 1 lista; -1 por el NaN
        pd.unique(df[u.COLS_PROC].values.ravel()).size - 1,
        df["Edad"].nunique(), df["Sexo"].nunique(), df["GRD"].nunique(), df["Severidad"].nunique()],
})
print(tipos)
tipos.to_csv(os.path.join(u.CARPETA_TABLAS, "eda_tipos_variables.csv"), index=False)

# %% [4] COMPLETITUD: porcentaje de datos presentes en cada columna
# notna() da True donde HAY dato; mean() de True/False = proporción de True.
compl_diag = df[u.COLS_DIAG].notna().mean() * 100
compl_proc = df[u.COLS_PROC].notna().mean() * 100
print("Completitud Diag01:", compl_diag["Diag01"], "% | Diag02:", round(compl_diag["Diag02"], 1),
      "% | Diag10:", round(compl_diag["Diag10"], 1), "% | Diag35:", round(compl_diag["Diag35"], 2), "%")
print("Completitud Proced01:", compl_proc["Proced01"], "% | Proced30:", round(compl_proc["Proced30"], 2), "%")
print("Edad faltante:", df["Edad"].isna().sum(), "| Sexo faltante:", (df["Sexo"] == "").sum(),
      "| GRD faltante:", df["GRD"].isna().sum())

fig, ax = plt.subplots(figsize=(11, 4))
ax.plot(range(1, u.N_DIAG + 1), compl_diag.values, marker="o", label="Diagnósticos (Diag01..35)",
        color=u.COLOR_PRINCIPAL)
ax.plot(range(1, u.N_PROC + 1), compl_proc.values, marker="s", label="Procedimientos (Proced01..30)",
        color=u.COLOR_SECUNDARIO)
ax.set_xlabel("Posición de la columna (1 = principal)")
ax.set_ylabel("% de egresos con dato")
ax.set_title("Completitud por posición: las columnas finales están casi vacías (es estructural, no un error)")
ax.legend()
u.guardar_figura(fig, "eda_01_completitud")
plt.show()
# INTERPRETACIÓN: Diag01, Proced01, Edad, Sexo y GRD están 100% completos.
# Los "faltantes" en Diag02..35 / Proced02..30 NO son errores: un paciente
# simplemente no tiene 35 diagnósticos. Por eso NO imputamos, sino que usamos
# una representación de "bolsa de códigos" donde la ausencia = 0.

# Tabla de completitud resumida
tabla_compl = pd.DataFrame({
    "Columna": ["Diag01 (principal)", "Diag02", "Diag05", "Diag10", "Diag20", "Diag35",
                "Proced01 (principal)", "Proced05", "Proced10", "Proced20", "Proced30", "Edad", "Sexo", "GRD"],
    "% completo": [compl_diag["Diag01"], compl_diag["Diag02"], compl_diag["Diag05"], compl_diag["Diag10"],
                   compl_diag["Diag20"], compl_diag["Diag35"], compl_proc["Proced01"], compl_proc["Proced05"],
                   compl_proc["Proced10"], compl_proc["Proced20"], compl_proc["Proced30"],
                   df["Edad"].notna().mean() * 100, (df["Sexo"] != "").mean() * 100, df["GRD"].notna().mean() * 100],
}).round(2)
tabla_compl.to_csv(os.path.join(u.CARPETA_TABLAS, "eda_completitud.csv"), index=False)
print(tabla_compl)

# %% [5] CORRECTITUD: ¿los valores son válidos?
# 5.1 ¿Los códigos existen en los catálogos oficiales CIE-10, CIE-9 e IR-GRD?
cie10 = pd.read_excel(os.path.join(u.CARPETA_DATOS, "CIE-10.xlsx"), dtype=str)
cie9 = pd.read_excel(os.path.join(u.CARPETA_DATOS, "CIE-9.xlsx"), dtype=str)
codigos_cie10 = set(cie10["Código"].str.strip())     # set = conjunto (búsqueda muy rápida)
codigos_cie9 = set(cie9["Código"].str.strip())
precios = u.cargar_precios_grd()                     # tabla IR-GRD con precios FONASA

diag_usados = set(pd.unique(df[u.COLS_DIAG].values.ravel())) - {None}
diag_usados = {d for d in diag_usados if isinstance(d, str)}   # quitamos NaN
proc_usados = {p for p in pd.unique(df[u.COLS_PROC].values.ravel()) if isinstance(p, str)}
diag_invalidos = sorted(diag_usados - codigos_cie10)  # resta de conjuntos = los que NO están
proc_invalidos = sorted(proc_usados - codigos_cie9)
grd_invalidos = sorted(set(df["GRD"]) - set(precios.index))

# 5.2 Reglas de coherencia clínica
edad_imposible = (df["Edad"] > u.EDAD_MAXIMA_PLAUSIBLE).sum()           # edades > 105
hombre_embarazo = ((df["CDM"] == "14") & (df["Sexo"] == "Hombre")).sum()  # CDM 14 = embarazo
neonato_mayor = ((df["CDM"] == "15") & (df["Edad"] > 0)).sum()          # CDM 15 = recién nacido
# 5.3 Duplicados: filas completamente idénticas
cols_clave = u.COLS_DIAG + u.COLS_PROC + ["Edad", "Sexo", "GRD"]
duplicados = df.duplicated(subset=cols_clave).sum()
# 5.4 Código repetido dentro del MISMO paciente
proc_repetido = df[u.COLS_PROC].apply(lambda fila: fila.dropna().duplicated().any(), axis=1).sum()
diag_repetido = df[u.COLS_DIAG].apply(lambda fila: fila.dropna().duplicated().any(), axis=1).sum()

tabla_correct = pd.DataFrame([
    ["Diagnósticos no encontrados en catálogo CIE-10", len(diag_invalidos), ", ".join(diag_invalidos),
     "Códigos COVID (U08/U09) posteriores a la versión 2013 del catálogo: válidos, se mantienen"],
    ["Procedimientos no encontrados en catálogo CIE-9-CM", len(proc_invalidos), ", ".join(proc_invalidos) or "-", "OK"],
    ["GRD no encontrados en tabla IR-GRD v3.1", len(grd_invalidos), ", ".join(grd_invalidos) or "-", "OK"],
    ["Edad > 105 años (imposible/improbable)", int(edad_imposible),
     ", ".join(map(str, sorted(df.loc[df["Edad"] > 105, "Edad"].astype(int)))), "Se reemplaza por la mediana de su CDM"],
    ["Hombres con GRD de embarazo (CDM 14)", int(hombre_embarazo), "-", "OK"],
    ["Neonatos (CDM 15) con edad > 0", int(neonato_mayor), "-", "OK"],
    ["Filas duplicadas exactas", int(duplicados), "-", "Se mantienen: perfiles clínicos frecuentes (ej. parto normal)"],
    ["Egresos con un procedimiento repetido", int(proc_repetido), "-", "Válido (ej. sesiones repetidas); binario 0/1"],
    ["Egresos con un diagnóstico repetido", int(diag_repetido), "-", "OK"],
], columns=["Verificación", "Casos", "Detalle", "Decisión"])
print(tabla_correct.to_string())
tabla_correct.to_csv(os.path.join(u.CARPETA_TABLAS, "eda_correctitud.csv"), index=False)

# %% [6] ESTADÍSTICAS DESCRIPTIVAS de las variables numéricas
# describe() entrega: count (n), mean (media), std (desviación estándar),
# min, 25% (Q1), 50% (mediana), 75% (Q3), max.
desc = df[["Edad", "n_diag", "n_proc"]].describe().T   # .T = transponer (filas <-> columnas)
desc["asimetría"] = df[["Edad", "n_diag", "n_proc"]].skew()   # skew > 0 = cola a la derecha
desc = desc.round(2)
print(desc)
desc.to_csv(os.path.join(u.CARPETA_TABLAS, "eda_descriptivas.csv"))
print("\nSexo:\n", df["Sexo"].value_counts(normalize=True).round(3))   # normalize -> proporciones
print("\nClase de GRD:\n", df["Clase_GRD"].value_counts(normalize=True).round(3))

# %% [7] OUTLIERS con la regla del rango intercuartílico (IQR)
# IQR = Q3 - Q1. Un valor es outlier si está fuera de [Q1 - 1.5*IQR , Q3 + 1.5*IQR].
filas = []
for var in ["Edad", "n_diag", "n_proc"]:
    q1, q3 = df[var].quantile([0.25, 0.75])     # cuartiles 1 y 3
    iqr = q3 - q1
    lim_inf, lim_sup = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    n_out = ((df[var] < lim_inf) | (df[var] > lim_sup)).sum()   # | = "o" lógico
    filas.append([var, q1, q3, iqr, lim_inf, lim_sup, n_out, round(100 * n_out / len(df), 2)])
tabla_out = pd.DataFrame(filas, columns=["Variable", "Q1", "Q3", "IQR", "Límite inf.", "Límite sup.",
                                         "N° outliers", "% outliers"])
print(tabla_out)
tabla_out.to_csv(os.path.join(u.CARPETA_TABLAS, "eda_outliers.csv"), index=False)

fig, axes = plt.subplots(2, 3, figsize=(15, 7))
for k, (var, titulo) in enumerate([("Edad", "Edad (años)"), ("n_diag", "N° de diagnósticos por egreso"),
                                   ("n_proc", "N° de procedimientos por egreso")]):
    sns.histplot(df[var], bins=40, ax=axes[0, k], color=u.COLOR_PRINCIPAL)   # histograma
    axes[0, k].set_title(titulo)
    sns.boxplot(x=df[var], ax=axes[1, k], color=u.COLOR_SECUNDARIO)          # diagrama de caja
    axes[1, k].set_xlabel(titulo + " — puntos = outliers (regla IQR)")
fig.suptitle("Distribución y outliers de las variables numéricas")
fig.tight_layout()
u.guardar_figura(fig, "eda_02_numericas_outliers")
plt.show()
# INTERPRETACIÓN: la edad no tiene outliers por IQR salvo el valor 121 (error),
# pero hay un pico en 0 años (recién nacidos, CDM 15) que es real.
# n_diag y n_proc tienen outliers "altos" (pacientes muy complejos, UCI, ECMO):
# son clínicamente válidos y justamente indican severidad mayor -> se MANTIENEN.

# %% [8] Edad por sexo y por CDM
fig, axes = plt.subplots(1, 2, figsize=(15, 4.5), gridspec_kw={"width_ratios": [1, 2]})
sns.histplot(data=df, x="Edad", hue="Sexo", bins=40, ax=axes[0], multiple="stack")
axes[0].set_title("Edad por sexo (pico en 20-40 años: obstetricia)")
orden = df.groupby("CDM")["Edad"].median().sort_values().index        # CDM ordenadas por mediana
sns.boxplot(data=df, x="CDM", y="Edad", order=orden, ax=axes[1], color="#9ecae1", fliersize=2)
axes[1].set_title("Edad según Categoría Diagnóstica Mayor (CDM)")
fig.tight_layout()
u.guardar_figura(fig, "eda_03_edad_sexo_cdm")
plt.show()

# %% [9] DESBALANCE DE CLASES (variable objetivo GRD) -> "cola larga"
conteo_grd = df["GRD"].value_counts()            # casos por GRD, de mayor a menor
print("N° de GRD distintos:", len(conteo_grd))
print("GRD con 1 solo caso:", (conteo_grd == 1).sum())
print("GRD con < 10 casos:", (conteo_grd < u.MIN_CASOS_GRD).sum())
cobertura = conteo_grd.cumsum() / conteo_grd.sum() * 100   # cumsum = suma acumulada
print("Los 229 GRD con >=10 casos cubren:", round(conteo_grd[conteo_grd >= 10].sum() / len(df) * 100, 1), "%")
print("Razón de desbalance (clase mayor / clase menor):", conteo_grd.max(), "/", conteo_grd.min())

fig, axes = plt.subplots(1, 2, figsize=(15, 4.5))
axes[0].plot(np.arange(1, len(conteo_grd) + 1), conteo_grd.values, color=u.COLOR_PRINCIPAL)
axes[0].set_yscale("log")                         # escala logarítmica en Y para ver la cola
axes[0].axhline(u.MIN_CASOS_GRD, color="red", ls="--", label=f"Umbral {u.MIN_CASOS_GRD} casos")
axes[0].set_xlabel("Ranking del GRD (1 = más frecuente)")
axes[0].set_ylabel("N° de egresos (escala log)")
axes[0].set_title("Distribución de cola larga (long-tail) de los 526 GRD")
axes[0].legend()
axes[1].plot(np.arange(1, len(conteo_grd) + 1), cobertura.values, color=u.COLOR_SECUNDARIO)
axes[1].axvline((conteo_grd >= u.MIN_CASOS_GRD).sum(), color="red", ls="--",
                label="229 GRD (≥10 casos) = 92.4% de egresos")
axes[1].set_xlabel("N° de GRD considerados")
axes[1].set_ylabel("% acumulado de egresos")
axes[1].set_title("Cobertura acumulada")
axes[1].legend()
fig.tight_layout()
u.guardar_figura(fig, "eda_04_grd_cola_larga")
plt.show()

# Top 20 GRD
top = conteo_grd.head(20)
desc_grd = df.drop_duplicates("GRD").set_index("GRD")["GRD_desc"]
fig, ax = plt.subplots(figsize=(10, 7))
etiquetas = [f"{g} {desc_grd[g][:45]}" for g in top.index]
ax.barh(etiquetas[::-1], top.values[::-1], color=u.COLOR_PRINCIPAL)   # [::-1] invierte el orden
ax.set_xlabel("N° de egresos")
ax.set_title("Los 20 GRD más frecuentes (dominan obstetricia y neonatología)")
u.guardar_figura(fig, "eda_05_top20_grd")
plt.show()
top_tabla = pd.DataFrame({"GRD": top.index, "Descripción": [desc_grd[g] for g in top.index],
                          "Casos": top.values, "%": (top.values / len(df) * 100).round(2),
                          "Precio FONASA 2016": [precios.get(g, np.nan) for g in top.index]})
top_tabla.to_csv(os.path.join(u.CARPETA_TABLAS, "eda_top20_grd.csv"), index=False)

# %% [10] CDM, tipo de GRD y SEVERIDAD
fig, axes = plt.subplots(1, 3, figsize=(17, 4.8), gridspec_kw={"width_ratios": [2.2, 1, 1]})
cdm = df["CDM"].value_counts()
axes[0].bar([f"{c}" for c in cdm.index], cdm.values, color=u.COLOR_PRINCIPAL)
axes[0].set_title("Egresos por CDM (14 = embarazo/parto, 04 = respiratorio, ...)")
axes[0].set_xlabel("CDM")
sev = df["Severidad"].value_counts().sort_index()
axes[1].bar([u.NOMBRES_SEVERIDAD[s] for s in sev.index], sev.values,
            color=["#9ecae1", "#4292c6", "#08519c"])
for i, v in enumerate(sev.values):               # escribimos el % sobre cada barra
    axes[1].text(i, v, f"{v / len(df) * 100:.1f}%", ha="center", va="bottom")
axes[1].set_title("Severidad (objetivo B): desbalance moderado")
clase = df["Clase_GRD"].value_counts()
axes[2].pie(clase.values, labels=clase.index, autopct="%1.1f%%", colors=["#9ecae1", u.COLOR_SECUNDARIO])
axes[2].set_title("GRD médico vs quirúrgico")
fig.tight_layout()
u.guardar_figura(fig, "eda_06_cdm_severidad")
plt.show()

# %% [11] RELACIÓN de las variables de entrada con las salidas (justifica las features)
# (a) Severidad vs n° de diagnósticos: más comorbilidades -> mayor severidad
fig, axes = plt.subplots(1, 3, figsize=(17, 4.5))
sns.boxplot(data=df, x="Severidad", y="n_diag", order=["1", "2", "3"], ax=axes[0], color="#9ecae1", fliersize=1)
axes[0].set_xticks([0, 1, 2], [u.NOMBRES_SEVERIDAD[s] for s in "123"])
axes[0].set_title("N° de diagnósticos según severidad")
sns.boxplot(data=df, x="Severidad", y="n_proc", order=["1", "2", "3"], ax=axes[1], color="#fdae6b", fliersize=1)
axes[1].set_xticks([0, 1, 2], [u.NOMBRES_SEVERIDAD[s] for s in "123"])
axes[1].set_title("N° de procedimientos según severidad")
sns.boxplot(data=df, x="Severidad", y="Edad", order=["1", "2", "3"], ax=axes[2], color="#a1d99b", fliersize=1)
axes[2].set_xticks([0, 1, 2], [u.NOMBRES_SEVERIDAD[s] for s in "123"])
axes[2].set_title("Edad según severidad")
fig.tight_layout()
u.guardar_figura(fig, "eda_07_relacion_severidad")
plt.show()
print(df.groupby("Severidad")[["n_diag", "n_proc", "Edad"]].median())

# (b) ¿Cuánto determina el diagnóstico principal al GRD?
# Para cada Diag01 vemos cuál es su GRD más frecuente. Si predijéramos SIEMPRE ese
# GRD (una "regla" simple), ¿cuántos acertaríamos? Esto mide el poder del Diag01.
def acierto_regla(columna_entrada, columna_salida):
    tabla = pd.crosstab(df[columna_entrada], df[columna_salida])   # tabla de contingencia
    return tabla.max(axis=1).sum() / len(df)                       # suma de los máximos por fila
reglas = pd.DataFrame([
    ["Solo Diag01 -> GRD", acierto_regla("Diag01", "GRD")],
    ["Solo Proced01 -> GRD", acierto_regla("Proced01", "GRD")],
    ["Diag01 -> CDM", acierto_regla("Diag01", "CDM")],
    ["Diag01 -> GRD base (sin severidad)", acierto_regla("Diag01", "GRD_base")],
    ["Diag01 + Proced01 -> GRD base", (pd.crosstab([df["Diag01"], df["Proced01"]], df["GRD_base"]).max(axis=1).sum() / len(df))],
    ["Diag01 -> Severidad", acierto_regla("Diag01", "Severidad")],
    ["n_diag -> Severidad", acierto_regla("n_diag", "Severidad")],
], columns=["Regla (cota optimista, sobre todo el dataset)", "Acierto"]).round(3)
print(reglas)
reglas.to_csv(os.path.join(u.CARPETA_TABLAS, "eda_poder_reglas.csv"), index=False)
# INTERPRETACIÓN: el diagnóstico principal explica gran parte de la CDM y del GRD
# base, pero NO la severidad. La severidad depende de los diagnósticos SECUNDARIOS
# (comorbilidades y complicaciones: CC/MCC). Por eso la entrada del modelo debe
# incluir TODOS los diagnósticos y procedimientos, y no solo el principal.

# %% [12] Diagnósticos y procedimientos más frecuentes (vocabulario)
todos_diag = pd.Series(df[u.COLS_DIAG].values.ravel()).dropna()
todos_proc = pd.Series(df[u.COLS_PROC].values.ravel()).dropna()
print("Vocabulario: diagnósticos distintos =", todos_diag.nunique(), "| procedimientos distintos =", todos_proc.nunique())
frec_diag = todos_diag.value_counts()
print("Diagnósticos que aparecen < 3 veces:", (frec_diag < 3).sum(), "de", len(frec_diag))
fig, axes = plt.subplots(1, 2, figsize=(15, 5))
frec_diag.head(15)[::-1].plot.barh(ax=axes[0], color=u.COLOR_PRINCIPAL)
axes[0].set_title("15 diagnósticos CIE-10 más frecuentes (cualquier posición)")
todos_proc.value_counts().head(15)[::-1].plot.barh(ax=axes[1], color=u.COLOR_SECUNDARIO)
axes[1].set_title("15 procedimientos CIE-9-CM más frecuentes")
fig.tight_layout()
u.guardar_figura(fig, "eda_08_codigos_frecuentes")
plt.show()

print("\n>>> Análisis exploratorio terminado. Revisa resultados/figuras y resultados/tablas.")
