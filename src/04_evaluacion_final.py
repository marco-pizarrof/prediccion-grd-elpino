# -*- coding: utf-8 -*-
# =============================================================================
# 04_evaluacion_final.py
# -----------------------------------------------------------------------------
# OBJETIVO: comparar en el conjunto de PRUEBA (test, nunca visto) los mejores
# modelos de cada familia, elegir el modelo final y analizar su desempeño:
#   1) Tabla y gráfico comparativo de métricas (test) + intervalos de confianza
#   2) Matriz de confusión, curvas ROC y Precisión-Recall
#   3) Análisis de errores (¿se equivoca solo en la severidad?)
#   4) Efecto de la cola larga: F1 por clase vs n° de casos de entrenamiento
#   5) Impacto económico del error (precios FONASA de cada GRD)
#   6) Explicabilidad: qué códigos pesan más en las decisiones
#   7) Ejemplo de predicción para un paciente
#   8) Guardar el modelo final listo para usar (predecir.py)
#
# REGLA DE ORO: el modelo final se elige con la VALIDACIÓN, no con el test.
# El test solo informa el desempeño esperado en datos nuevos.
# Ejecutar: python src/04_evaluacion_final.py   (requiere haber corrido 02 y 03)
# =============================================================================

# %% [1] Importaciones
import os, sys, json
sys.path.append(os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else "src")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from tensorflow import keras
from sklearn.metrics import f1_score, roc_curve, auc, confusion_matrix, top_k_accuracy_score
from sklearn.preprocessing import label_binarize
import utilidades as u

u.fijar_semillas()

# %% [2] Datos y modelos
datos = u.obtener_datos()
grd_clases = datos["grd_clases"]
Xte = datos["X_test"]
df_test = datos["df_test"]
TAREAS = {
    "A": dict(X=Xte[datos["mA_test"]], y=datos["yA_test"], K=len(grd_clases),
              etiquetas=grd_clases, nombre="GRD completo (229 clases)"),
    "B": dict(X=Xte, y=datos["yB_test"], K=3, etiquetas=["Menor", "Moderada", "Mayor"],
              nombre="Severidad (3 clases)"),
}
NOMBRE_LINDO = {"LogReg": "Regresión Logística", "RandomForest": "Random Forest",
                "HistGB": "Gradient Boosting (HGB)", "MLP": "Red Neuronal MLP"}


def cargar_modelos(tarea):
    """Devuelve {familia: modelo} con los mejores modelos guardados por los scripts 02 y 03."""
    modelos = {}
    for familia in ["LogReg", "RandomForest", "HistGB"]:
        ruta = os.path.join(u.CARPETA_MODELOS, f"mejor_{familia}_tarea{tarea}.joblib")
        if os.path.exists(ruta):
            modelos[familia] = joblib.load(ruta)
    ruta = os.path.join(u.CARPETA_MODELOS, f"mejor_MLP_tarea{tarea}.keras")
    if os.path.exists(ruta):
        modelos["MLP"] = keras.models.load_model(ruta)
    return modelos


def probabilidades(modelo, X, K):
    """Matriz de probabilidades (n x K) para cualquier tipo de modelo."""
    if isinstance(modelo, keras.Model):                 # red neuronal de Keras
        return modelo.predict(X.toarray(), verbose=0)
    Xin = X.toarray() if modelo.__class__.__name__.startswith("Hist") else X
    p = modelo.predict_proba(Xin)
    completa = np.zeros((X.shape[0], K))
    completa[:, modelo.classes_] = p
    return completa


# F1-macro en VALIDACIÓN de cada familia (para elegir el modelo final sin mirar el test)
val_ml = pd.read_csv(os.path.join(u.CARPETA_TABLAS, "ml_resultados_validacion.csv"))
val_nn = pd.read_csv(os.path.join(u.CARPETA_TABLAS, "nn_resultados_validacion.csv"))
f1_val = {}
for tarea in TAREAS:
    for fam in ["LogReg", "RandomForest", "HistGB"]:
        sub = val_ml[(val_ml["tarea"] == tarea) & (val_ml["familia"] == fam)]
        if len(sub):
            f1_val[(fam, tarea)] = sub["f1_macro"].max()
    sub = val_nn[(val_nn["tarea"] == tarea) & (val_nn["modelo"].str.startswith("MLP"))]
    f1_val[("MLP", tarea)] = sub["f1_macro"].max()


# %% [3] Evaluación en TEST de todos los modelos + intervalo de confianza bootstrap
def bootstrap_f1(y, pred, n=1000, semilla=u.SEMILLA):
    """Intervalo de confianza 95% del F1-macro remuestreando el test con reemplazo."""
    rng = np.random.default_rng(semilla)
    valores = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))        # índices al azar CON reemplazo
        valores.append(f1_score(y[idx], pred[idx], average="macro", zero_division=0))
    return np.percentile(valores, [2.5, 97.5])         # percentiles 2.5 y 97.5


filas, PROBS, MODELOS = [], {}, {}
for tarea, t in TAREAS.items():
    MODELOS[tarea] = cargar_modelos(tarea)
    for fam, modelo in MODELOS[tarea].items():
        prob = probabilidades(modelo, t["X"], t["K"])
        pred = prob.argmax(axis=1)
        PROBS[(fam, tarea)] = prob
        m = u.calcular_metricas(t["y"], pred, prob, clases=np.arange(t["K"]), nombre=NOMBRE_LINDO[fam])
        li, ls = bootstrap_f1(t["y"], pred, n=300 if tarea == "A" else 1000)
        m.update({"tarea": tarea, "familia": fam, "f1_macro_IC95": f"[{li:.3f}, {ls:.3f}]",
                  "f1_macro_validacion": f1_val.get((fam, tarea))})
        filas.append(m)
    # Dummy (línea base) para la tabla
    mayoritaria = np.bincount(datos["yA_train"] if tarea == "A" else datos["yB_train"]).argmax()
    pred = np.full_like(t["y"], mayoritaria)
    m = u.calcular_metricas(t["y"], pred, nombre="Dummy (clase mayoritaria)")
    m.update({"tarea": tarea, "familia": "Dummy"})
    filas.append(m)

tabla = pd.DataFrame(filas)
cols = ["tarea", "modelo", "f1_macro_validacion", "accuracy", "balanced_accuracy", "precision_macro",
        "recall_macro", "f1_macro", "f1_macro_IC95", "f1_weighted", "top3_accuracy",
        "roc_auc_ovr_macro", "log_loss"]
tabla = tabla[[c for c in cols if c in tabla.columns]].round(4)
tabla.to_csv(os.path.join(u.CARPETA_TABLAS, "final_comparacion_test.csv"), index=False)
print(tabla.to_string())

# Modelo final de cada tarea = el de mayor F1-macro en VALIDACIÓN
FINAL = {t: max([f for (f, tt) in f1_val if tt == t and f in MODELOS[t]], key=lambda f: f1_val[(f, t)])
         for t in TAREAS}
print("\nModelo final elegido por validación:", {t: NOMBRE_LINDO[f] for t, f in FINAL.items()})

# %% [4] Gráfico comparativo de modelos (test)
fig, axes = plt.subplots(1, 2, figsize=(15, 4.8))
metricas = ["accuracy", "balanced_accuracy", "precision_macro", "recall_macro", "f1_macro"]
for ax, tarea in zip(axes, ["A", "B"]):
    sub = tabla[tabla["tarea"] == tarea].set_index("modelo")[metricas]
    sub.plot.bar(ax=ax, width=0.8, colormap="Blues_r", edgecolor="black", linewidth=0.3)
    ax.set_title(f"Tarea {tarea}: {TAREAS[tarea]['nombre']} — conjunto de prueba")
    ax.set_ylim(0, 1.05)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=20, ha="right")
    ax.legend(fontsize=8, loc="lower right")
    ax.set_xlabel("")
fig.tight_layout()
u.guardar_figura(fig, "final_01_comparacion_modelos")
plt.show()

# %% [5] TAREA B: matriz de confusión + ROC + PR del modelo final
fam = FINAL["B"]
probB = PROBS[(fam, "B")]
predB = probB.argmax(axis=1)
u.graficar_matriz_confusion(TAREAS["B"]["y"], predB, TAREAS["B"]["etiquetas"],
                            f"Severidad — {NOMBRE_LINDO[fam]} (test)\nfila normalizada = recall por clase",
                            "final_02_confusion_severidad")
plt.show()
u.graficar_roc_pr(TAREAS["B"]["y"], probB, TAREAS["B"]["etiquetas"],
                  f"Severidad — {NOMBRE_LINDO[fam]} (test)", "final_03_roc_pr_severidad")
plt.show()

# ROC micro-promedio de TODOS los modelos (Tarea B) para comparar curvas
fig, ax = plt.subplots(figsize=(6, 5))
Yb = label_binarize(TAREAS["B"]["y"], classes=[0, 1, 2])
for f in MODELOS["B"]:
    fpr, tpr, _ = roc_curve(Yb.ravel(), PROBS[(f, "B")].ravel())   # micro: junta todas las clases
    ax.plot(fpr, tpr, lw=2, label=f"{NOMBRE_LINDO[f]} (AUC={auc(fpr, tpr):.3f})")
ax.plot([0, 1], [0, 1], "k--", label="Azar")
ax.set_xlabel("FPR"); ax.set_ylabel("TPR")
ax.set_title("Severidad: ROC micro-promedio por modelo (test)")
ax.legend(fontsize=8)
u.guardar_figura(fig, "final_04_roc_modelos_severidad")
plt.show()

# %% [6] TAREA A: análisis del modelo final para el GRD completo
fam = FINAL["A"]
probA = PROBS[(fam, "A")]
yA = TAREAS["A"]["y"]
predA = probA.argmax(axis=1)
grd = np.array(grd_clases)
desc = pd.concat([datos["df_train"], datos["df_val"], df_test]).drop_duplicates("GRD").set_index("GRD")["GRD_desc"]

# 6.1 Matriz de confusión restringida a los 12 GRD más frecuentes del test
top = pd.Series(yA).value_counts().head(12).index.to_numpy()
mask = np.isin(yA, top)
mapa = {c: i for i, c in enumerate(top)}
y_top = np.array([mapa[c] for c in yA[mask]])
pred_top = np.array([mapa.get(c, len(top)) for c in predA[mask]])       # "otro" si predice fuera del top
etq = [f"{grd[c]}" for c in top] + ["Otro GRD"]
cm = confusion_matrix(y_top, pred_top, labels=range(len(top) + 1))[: len(top)]
cmn = cm / cm.sum(axis=1, keepdims=True)
fig, ax = plt.subplots(figsize=(12, 8))
sns.heatmap(cmn, annot=cm, fmt="d", cmap="Blues", xticklabels=etq,
            yticklabels=[f"{grd[c]} {desc[grd[c]][:28]}" for c in top], ax=ax, vmin=0, vmax=1)
ax.set_xlabel("GRD predicho"); ax.set_ylabel("GRD real")
ax.set_title(f"GRD (12 más frecuentes) — {NOMBRE_LINDO[fam]} (test). Color = proporción de la fila; número = casos")
u.guardar_figura(fig, "final_05_confusion_grd_top12")
plt.show()

# 6.2 Tipo de error: ¿acierta el GRD base y solo falla la severidad?
errores = predA != yA
base_real = np.array([g[:5] for g in grd[yA]])
base_pred = np.array([g[:5] for g in grd[predA]])
cdm_real, cdm_pred = np.array([g[:2] for g in grd[yA]]), np.array([g[:2] for g in grd[predA]])
tipos_error = pd.DataFrame({
    "Tipo de resultado": ["Acierto exacto", "Error solo en severidad (mismo GRD base)",
                          "Error de GRD base, misma CDM", "Error de CDM"],
    "Casos": [int((~errores).sum()), int((errores & (base_real == base_pred)).sum()),
              int((errores & (base_real != base_pred) & (cdm_real == cdm_pred)).sum()),
              int((errores & (cdm_real != cdm_pred)).sum())]})
tipos_error["%"] = (tipos_error["Casos"] / len(yA) * 100).round(2)
print(tipos_error)
tipos_error.to_csv(os.path.join(u.CARPETA_TABLAS, "final_tipos_error_grd.csv"), index=False)

# 6.3 Top-k accuracy: ¿la respuesta correcta está entre las k sugerencias?
ks = list(range(1, 11))
topk = {f: [top_k_accuracy_score(yA, PROBS[(f, "A")], k=k, labels=np.arange(len(grd))) for k in ks]
        for f in MODELOS["A"]}
# 6.4 Cola larga: F1 de cada clase vs n° de casos de entrenamiento
f1_clase = f1_score(yA, predA, average=None, labels=np.arange(len(grd)), zero_division=0)
soporte = np.bincount(datos["yA_train"], minlength=len(grd))
fig, axes = plt.subplots(1, 2, figsize=(15, 4.8))
for f, v in topk.items():
    axes[0].plot(ks, v, "o-", label=NOMBRE_LINDO[f])
axes[0].set_xlabel("k (n° de GRD sugeridos)"); axes[0].set_ylabel("Top-k accuracy")
axes[0].set_title("Tarea A: ¿el GRD correcto está entre los k más probables?")
axes[0].legend()
axes[1].scatter(soporte, f1_clase, alpha=0.6, color=u.COLOR_PRINCIPAL)
axes[1].set_xscale("log")
grupos = pd.cut(soporte, [0, 15, 30, 60, 1e4], labels=["≤15", "16-30", "31-60", ">60"])
med = pd.Series(f1_clase).groupby(grupos).mean()
for g, v in med.items():
    print(f"F1 medio de GRD con {g} casos de entrenamiento: {v:.3f}")
axes[1].set_xlabel("Casos de entrenamiento del GRD (escala log)")
axes[1].set_ylabel("F1 de ese GRD (test)")
axes[1].set_title("Efecto de la cola larga: menos ejemplos -> menor F1")
fig.tight_layout()
u.guardar_figura(fig, "final_06_topk_y_cola_larga")
plt.show()
pd.DataFrame({"grupo_casos_train": med.index.astype(str), "f1_medio": med.values.round(3)}).to_csv(
    os.path.join(u.CARPETA_TABLAS, "final_f1_por_frecuencia.csv"), index=False)

# 6.5 ROC macro/micro de la Tarea A (229 curvas resumidas)
Ya = label_binarize(yA, classes=np.arange(len(grd)))
fpr_mi, tpr_mi, _ = roc_curve(Ya.ravel(), probA.ravel())
print("Tarea A AUC micro:", round(auc(fpr_mi, tpr_mi), 4))

# %% [7] IMPACTO ECONÓMICO del error (precio FONASA 2016 de cada GRD)
precios = u.cargar_precios_grd()
p_real = precios.reindex(grd[yA]).to_numpy()
p_pred = precios.reindex(grd[predA]).to_numpy()
economia = pd.DataFrame([{
    "Facturación real (test)": np.nansum(p_real),
    "Facturación según modelo": np.nansum(p_pred),
    "Error absoluto total": np.nansum(np.abs(p_pred - p_real)),
    "Error absoluto % de la facturación": np.nansum(np.abs(p_pred - p_real)) / np.nansum(p_real) * 100,
    "Diferencia neta %": (np.nansum(p_pred) - np.nansum(p_real)) / np.nansum(p_real) * 100,
    "Error medio por egreso mal clasificado": np.nanmean(np.abs(p_pred - p_real)[errores]),
}]).round(2)
print(economia.T)
economia.T.to_csv(os.path.join(u.CARPETA_TABLAS, "final_impacto_economico.csv"), header=["valor"])

# %% [8] EXPLICABILIDAD: ¿qué códigos empujan hacia severidad Mayor? (Regresión Logística)
cie10 = pd.read_excel(os.path.join(u.CARPETA_DATOS, "CIE-10.xlsx"), dtype=str)
cie9 = pd.read_excel(os.path.join(u.CARPETA_DATOS, "CIE-9.xlsx"), dtype=str)
nombres_cie = {**dict(zip(cie9["Código"].str.strip(), cie9["Descripción"])),
               **dict(zip(cie10["Código"].str.strip(), cie10["Descripción"])),
               **dict(zip(cie10["Código"].str.strip().str[:3], cie10["Categoría"]))}


def describir(token):
    """'D_N17.9' -> 'D_N17.9 Insuficiencia renal aguda...' (descripción del catálogo)."""
    if "_" not in token or token in u.ConstructorVariables.NOMBRES_NUMERICAS:
        return token
    cod = token.split("_", 1)[1]
    return f"{token}  {str(nombres_cie.get(cod, ''))[:55]}"


nombres = np.array(datos["nombres_variables"])
logreg_B = MODELOS["B"]["LogReg"]
coef_mayor = logreg_B.coef_[2] - logreg_B.coef_[0]      # "Mayor" vs "Menor" (log-odds)
orden = np.argsort(coef_mayor)
top_pos, top_neg = orden[-15:], orden[:10]
fig, ax = plt.subplots(figsize=(10, 8))
idx = np.concatenate([top_neg, top_pos])
ax.barh([describir(n) for n in nombres[idx]], coef_mayor[idx],
        color=[u.COLOR_PRINCIPAL if c < 0 else "#c0392b" for c in coef_mayor[idx]])
ax.axvline(0, color="black", lw=0.8)
ax.set_xlabel("Coeficiente (log-odds): rojo = empuja a severidad MAYOR, azul = a MENOR")
ax.set_title("Explicabilidad (Regresión Logística, Tarea B): códigos más influyentes")
u.guardar_figura(fig, "final_07_explicabilidad_severidad")
plt.show()

# Importancia de variables según Random Forest (Tarea A)
# (el archivo del Random Forest pesa ~1 GB y no se sube a GitHub; si no está, se omite este gráfico)
if "RandomForest" in MODELOS["A"]:
    rf_A = MODELOS["A"]["RandomForest"]
    imp = pd.Series(rf_A.feature_importances_, index=nombres).sort_values(ascending=False).head(20)
    imp.to_csv(os.path.join(u.CARPETA_TABLAS, "final_importancia_rf_grd.csv"))
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh([describir(n) for n in imp.index[::-1]], imp.values[::-1], color=u.COLOR_SECUNDARIO)
    ax.set_xlabel("Importancia (reducción media de impureza Gini)")
    ax.set_title("Random Forest (Tarea A): 20 variables más importantes para predecir el GRD")
    u.guardar_figura(fig, "final_08_importancia_rf_grd")
    plt.show()

# %% [9] EJEMPLO DE PREDICCIÓN para un paciente del test
idx_test = np.where(datos["mA_test"])[0]
i = 7                                                    # un paciente cualquiera del test
fila = df_test.iloc[idx_test[i]]
print("\n=== EJEMPLO DE PREDICCIÓN ===")
print("Edad:", int(fila["Edad"]), "| Sexo:", fila["Sexo"])
print("Diagnósticos:", [c for c in fila[u.COLS_DIAG] if isinstance(c, str)])
print("Procedimientos:", [c for c in fila[u.COLS_PROC] if isinstance(c, str)][:10], "...")
print("GRD real:", fila["GRD"], "-", fila["GRD_desc"])
p = probA[i]
top3 = np.argsort(p)[::-1][:3]
ejemplo = pd.DataFrame({"GRD sugerido": grd[top3], "Descripción": [desc[g] for g in grd[top3]],
                        "Probabilidad": p[top3].round(4)})
print(ejemplo.to_string(index=False))
ejemplo.to_csv(os.path.join(u.CARPETA_TABLAS, "final_ejemplo_prediccion.csv"), index=False)
with open(os.path.join(u.CARPETA_TABLAS, "final_ejemplo_paciente.json"), "w", encoding="utf-8") as f:
    json.dump({"edad": int(fila["Edad"]), "sexo": fila["Sexo"],
               "diagnosticos": [c for c in fila[u.COLS_DIAG] if isinstance(c, str)],
               "procedimientos": [c for c in fila[u.COLS_PROC] if isinstance(c, str)],
               "grd_real": fila["GRD"], "grd_real_desc": fila["GRD_desc"]}, f, ensure_ascii=False, indent=1)

# %% [10] Desempeño "de punta a punta" en TODO el test (incluye GRD raros, que el modelo no conoce)
total = len(df_test)
aciertos = (predA == yA).sum()          # los GRD raros cuentan automáticamente como error
print(f"\nAccuracy sobre el 100% del test (GRD raros = error): {aciertos / total:.4f}  "
      f"({datos['mA_test'].sum()} de {total} egresos pertenecen a los 229 GRD modelados)")

# %% [11] Guardar el MODELO FINAL listo para producción
final = {"tarea_A_familia": FINAL["A"], "tarea_B_familia": FINAL["B"], "grd_clases": grd_clases,
         "constructor": datos["constructor"], "descripciones": desc.to_dict()}
joblib.dump(final, os.path.join(u.CARPETA_MODELOS, "modelo_final_metadatos.joblib"))
resumen = {"final": {t: NOMBRE_LINDO[f] for t, f in FINAL.items()},
           "accuracy_end_to_end_A": float(aciertos / total),
           "auc_micro_A": float(auc(fpr_mi, tpr_mi)),
           "topk_final_A": {int(k): float(v) for k, v in zip(ks, topk[FINAL["A"]])}}
u.guardar_json(resumen, "final_resumen.json")
print(resumen)
print("\n>>> Evaluación final terminada.")

# %% [12] GRÁFICO DE DECISIÓN: todos los modelos con todas sus métricas (test)
# Cada fila es un modelo y cada columna una métrica. El color va de claro (peor)
# a oscuro (mejor) DENTRO de cada columna, para comparar los modelos de un vistazo.
# La primera columna es el F1-macro de VALIDACIÓN: es la que decide el modelo final.
comp = pd.read_csv(os.path.join(u.CARPETA_TABLAS, "final_comparacion_test.csv"))

CARACTERISTICAS = {                                        # tipo de modelo e interpretabilidad
    "Regresión Logística": "ML lineal · interpretable",
    "Random Forest": "ML ensemble de árboles · interpretabilidad media",
    "Gradient Boosting (HGB)": "ML ensemble de árboles · interpretabilidad media",
    "Red Neuronal MLP": "Deep learning · caja negra",
    "Dummy (clase mayoritaria)": "Línea base · no aprende",
}
COLUMNAS = [("f1_macro_validacion", "F1-macro\nVALIDACIÓN\n(decide)"), ("accuracy", "Accuracy"),
            ("precision_macro", "Precision\nmacro"), ("recall_macro", "Recall\nmacro"),
            ("f1_macro", "F1-macro\ntest"), ("balanced_accuracy", "Balanced\naccuracy"),
            ("top3_accuracy", "Top-3"), ("roc_auc_ovr_macro", "ROC-AUC"), ("log_loss", "Log-loss\n(menor = mejor)")]
MOTIVO = {
    "A": "Elegida la MLP: mejor en TODAS las métricas y su IC 95% del F1 no se traslapa con los demás modelos.",
    "B": "Elegida la Regresión Logística: mejor F1 en validación; empata con MLP y Boosting en test, "
         "pero es la más simple e interpretable.",
}

fig, axes = plt.subplots(2, 1, figsize=(15, 10.5), gridspec_kw={"height_ratios": [4, 5]})
for ax, tarea, titulo in [(axes[0], "A", "TAREA A · GRD completo (229 clases)"),
                          (axes[1], "B", "TAREA B · Severidad (3 clases)")]:
    t = comp[comp.tarea == tarea].copy()
    t["orden"] = t.f1_macro_validacion.fillna(-1)          # el Dummy (sin validación) queda al final
    t = t.sort_values("orden", ascending=False).reset_index(drop=True)
    cols = [(c, n) for c, n in COLUMNAS if t[c].notna().any()]   # la Tarea B no tiene top-3
    valores = t[[c for c, _ in cols]].to_numpy(dtype=float)
    # Normalizamos cada columna a [0, 1] (1 = mejor) solo para el COLOR; el texto muestra el valor real
    color = np.full(valores.shape, np.nan)
    es_dummy = t.modelo.str.startswith("Dummy").to_numpy()   # la línea base no entra en la escala de color
    for j, (c, _) in enumerate(cols):
        v = valores[:, j]
        lo, hi = np.nanmin(v[~es_dummy]), np.nanmax(v[~es_dummy])
        color[:, j] = (v - lo) / (hi - lo) if hi > lo else 1.0
        if c == "log_loss":                                 # en log-loss, menor es mejor
            color[:, j] = 1 - color[:, j]
        color[es_dummy, j] = np.nan                         # Dummy en gris claro: solo referencia
    mapa = plt.get_cmap("Blues").copy()
    mapa.set_bad("#f2f2f2")                                 # celdas sin color (Dummy) en gris muy claro
    ax.imshow(np.ma.masked_invalid(color), cmap=mapa, vmin=-0.25, vmax=1.1, aspect="auto")
    for i in range(valores.shape[0]):
        for j in range(valores.shape[1]):
            v = valores[i, j]
            texto = "–" if np.isnan(v) else f"{v + 1e-9:.3f}"      # 1e-9: redondeo 0,9095 -> 0,910 como en el paper
            ax.text(j, i, texto, ha="center", va="center", fontsize=10,
                    color="white" if (not np.isnan(color[i, j]) and color[i, j] > 0.6) else "#191919")
    elegido = NOMBRE_LINDO[FINAL[tarea]]
    etiquetas = []
    for i, m in enumerate(t.modelo):
        marca = "[ELEGIDO]  " if m == elegido else ""
        etiquetas.append(f"{marca}{m}\n{CARACTERISTICAS.get(m, '')}")
        if m == elegido:                                    # recuadro alrededor de la fila elegida
            ax.add_patch(plt.Rectangle((-0.5, i - 0.5), len(cols), 1, fill=False, edgecolor="#e07b39", linewidth=3))
    ax.set_yticks(range(len(t)))
    ax.set_yticklabels(etiquetas, fontsize=10)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([n for _, n in cols], fontsize=9.5)
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(titulo, fontsize=13, loc="left", pad=48)
    ax.set_xlabel(MOTIVO[tarea], fontsize=10.5, color="#404040")
    ax.grid(False)
fig.suptitle("Comparación de TODOS los modelos en el conjunto de prueba (color más oscuro = mejor en esa métrica)",
             fontsize=13, x=0.01, ha="left")
fig.tight_layout()
u.guardar_figura(fig, "final_09_decision_modelos")
plt.show()
