# -*- coding: utf-8 -*-
# =============================================================================
# 02_modelos_clasicos.py   (Machine Learning "clásico" con scikit-learn)
# -----------------------------------------------------------------------------
# OBJETIVO: entrenar y comparar varias técnicas de aprendizaje automático para
#   Tarea A: predecir el GRD completo (229 clases, cola larga)
#   Tarea B: predecir la severidad del GRD (3 clases: Menor, Moderada, Mayor)
#
# MODELOS:
#   0) Dummy (línea base: predice siempre la clase más frecuente)
#   1) Regresión Logística multinomial (softmax)  -> modelo lineal, interpretable
#   2) Random Forest                             -> conjunto (ensemble) de árboles
#   3) Histogram Gradient Boosting (solo Tarea B) -> árboles secuenciales (boosting)
#
# Para cada modelo se prueban varios HIPERPARÁMETROS y se elige el mejor según
# el F1-macro en el conjunto de VALIDACIÓN (búsqueda en grilla / grid search).
# Además se comparan TÉCNICAS PARA DESBALANCE: class_weight, oversampling,
# undersampling, SMOTE y SMOTE+Tomek.
#
# Ejecutar: python src/02_modelos_clasicos.py   (o celda por celda con "# %%")
# Tiempo aproximado: 10-20 minutos en un Mac M1.
# =============================================================================

# %% [1] Importaciones
import os, sys, time                       # time: medir cuánto demora cada entrenamiento
sys.path.append(os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else "src")
import warnings                            # para silenciar avisos que no son errores
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib                              # guardar modelos entrenados en disco
from sklearn.dummy import DummyClassifier                 # modelo "tonto" de referencia
from sklearn.linear_model import LogisticRegression       # regresión logística
from sklearn.ensemble import RandomForestClassifier       # bosque aleatorio
from sklearn.ensemble import HistGradientBoostingClassifier  # gradient boosting rápido
from imblearn.over_sampling import RandomOverSampler, SMOTE  # técnicas de sobre-muestreo
from imblearn.under_sampling import RandomUnderSampler       # sub-muestreo
from imblearn.combine import SMOTETomek                      # SMOTE + limpieza con Tomek links
import utilidades as u

u.fijar_semillas()                         # reproducibilidad

# %% [2] Cargar datos preparados (X = variables, y = etiquetas)
datos = u.obtener_datos()                  # usa la caché si ya existe
Xtr, Xva = datos["X_train"], datos["X_val"]
print("X_train:", Xtr.shape, "| X_val:", Xva.shape, "(filas = egresos, columnas = variables)")

# Tarea A: solo filas cuyo GRD tiene >= 10 casos (máscara mA_)
XA_tr, yA_tr = Xtr[datos["mA_train"]], datos["yA_train"]
XA_va, yA_va = Xva[datos["mA_val"]], datos["yA_val"]
# Tarea B: todas las filas
XB_tr, yB_tr = Xtr, datos["yB_train"]
XB_va, yB_va = Xva, datos["yB_val"]
print("Tarea A ->", XA_tr.shape[0], "train /", XA_va.shape[0], "val,", len(datos["grd_clases"]), "clases")
print("Tarea B ->", XB_tr.shape[0], "train /", XB_va.shape[0], "val, 3 clases", np.bincount(yB_tr))

resultados = []                            # aquí guardaremos una fila por experimento


def evaluar(modelo, X, y, nombre, tarea, extra=None, segundos=None):
    """Predice sobre validación, calcula métricas y las agrega a la lista 'resultados'."""
    prob = modelo.predict_proba(X)                  # probabilidad de cada clase (filas suman 1)
    # Las clases que el modelo conoce pueden ser menos que el total (si alguna no estaba en train)
    K = len(datos["grd_clases"]) if tarea == "A" else 3
    prob_completa = np.zeros((X.shape[0], K))
    prob_completa[:, modelo.classes_] = prob        # ubicamos cada columna en su clase
    pred = prob_completa.argmax(axis=1)             # clase predicha = la de mayor probabilidad
    m = u.calcular_metricas(y, pred, prob_completa, clases=np.arange(K), nombre=nombre)
    m["tarea"] = tarea
    m["segundos_entrenamiento"] = segundos
    if extra:                                        # hiperparámetros probados
        m.update(extra)
    resultados.append(m)
    print(f"  [{tarea}] {nombre:<45} F1-macro={m['f1_macro']:.4f}  Acc={m['accuracy']:.4f}"
          f"  BalAcc={m['balanced_accuracy']:.4f}")
    return m


def entrenar(modelo, X, y):
    """Entrena (fit) el modelo y devuelve cuántos segundos tardó."""
    t0 = time.time()
    modelo.fit(X, y)                                 # aquí ocurre el APRENDIZAJE
    return time.time() - t0

# %% [3] Línea base (baseline): DummyClassifier
# Siempre predice la clase más frecuente. Cualquier modelo útil DEBE superarlo.
for tarea, (X, y, Xv, yv) in {"A": (XA_tr, yA_tr, XA_va, yA_va), "B": (XB_tr, yB_tr, XB_va, yB_va)}.items():
    dummy = DummyClassifier(strategy="most_frequent")
    s = entrenar(dummy, X, y)
    evaluar(dummy, Xv, yv, "Dummy (clase más frecuente)", tarea, {"familia": "Dummy"}, s)

# %% [4] REGRESIÓN LOGÍSTICA: búsqueda del hiperparámetro C y de class_weight
# - C = inverso de la regularización. C pequeño -> modelo más simple (pesos chicos,
#   menos sobreajuste); C grande -> modelo más flexible (riesgo de sobreajuste).
# - class_weight="balanced" -> cada error en una clase pequeña "cuesta" más en la
#   función de costo (entropía cruzada ponderada). Es una técnica de desbalance.
# - La función de costo que minimiza es la ENTROPÍA CRUZADA (log-loss) + penalización L2.
grilla_C = [0.01, 0.1, 1, 10, 100]
mejores = {}                                         # mejor modelo de cada familia y tarea
for tarea, (X, y, Xv, yv) in {"A": (XA_tr, yA_tr, XA_va, yA_va), "B": (XB_tr, yB_tr, XB_va, yB_va)}.items():
    print(f"\nRegresión Logística - Tarea {tarea}")
    mejor_f1 = -1
    for peso in [None, "balanced"]:
        for C in grilla_C:
            modelo = LogisticRegression(C=C, class_weight=peso, max_iter=3000, solver="lbfgs")
            s = entrenar(modelo, X, y)
            m = evaluar(modelo, Xv, yv, f"LogReg C={C} peso={peso}", tarea,
                        {"familia": "LogReg", "C": C, "class_weight": str(peso)}, s)
            if m["f1_macro"] > mejor_f1:             # nos quedamos con el mejor
                mejor_f1, mejores[("LogReg", tarea)] = m["f1_macro"], modelo

# %% [5] Gráfico: efecto de C en el F1-macro (justificación experimental)
res = pd.DataFrame(resultados)
fig, axes = plt.subplots(1, 2, figsize=(13, 4.3))
for ax, tarea in zip(axes, ["A", "B"]):
    for peso, estilo in [("None", "o-"), ("balanced", "s--")]:
        sub = res[(res["familia"] == "LogReg") & (res["tarea"] == tarea) & (res["class_weight"] == peso)]
        ax.plot(sub["C"], sub["f1_macro"], estilo, label=f"F1-macro, class_weight={peso}")
        ax.plot(sub["C"], sub["accuracy"], estilo, alpha=0.35, label=f"Accuracy, class_weight={peso}")
    ax.set_xscale("log")                             # C varía en potencias de 10
    ax.set_xlabel("C (inverso de la regularización, escala log)")
    ax.set_ylabel("Métrica en validación")
    ax.set_title(f"Regresión Logística — Tarea {tarea}")
    ax.legend(fontsize=8)
fig.tight_layout()
u.guardar_figura(fig, "ml_01_logreg_C")
plt.show()

# %% [6] RANDOM FOREST: número de árboles y tamaño mínimo de hoja
# - n_estimators   : cuántos árboles se promedian (más = más estable, más lento).
# - min_samples_leaf: casos mínimos en cada hoja (más = árboles más "podados").
# - class_weight="balanced_subsample": re-pondera clases en cada muestra bootstrap.
for tarea, (X, y, Xv, yv) in {"A": (XA_tr, yA_tr, XA_va, yA_va), "B": (XB_tr, yB_tr, XB_va, yB_va)}.items():
    print(f"\nRandom Forest - Tarea {tarea}")
    mejor_f1 = -1
    for peso in [None, "balanced_subsample"]:
        for n_arboles in [100, 300]:
            for hoja in [1, 2, 4]:
                modelo = RandomForestClassifier(n_estimators=n_arboles, min_samples_leaf=hoja,
                                                class_weight=peso, max_features="sqrt",
                                                n_jobs=-1, random_state=u.SEMILLA)
                # n_jobs=-1 usa todos los núcleos del procesador (más rápido)
                s = entrenar(modelo, X, y)
                m = evaluar(modelo, Xv, yv, f"RF n={n_arboles} hoja={hoja} peso={peso}", tarea,
                            {"familia": "RandomForest", "n_estimators": n_arboles,
                             "min_samples_leaf": hoja, "class_weight": str(peso)}, s)
                if m["f1_macro"] > mejor_f1:
                    mejor_f1, mejores[("RandomForest", tarea)] = m["f1_macro"], modelo

res = pd.DataFrame(resultados)
fig, axes = plt.subplots(1, 2, figsize=(13, 4.3))
for ax, tarea in zip(axes, ["A", "B"]):
    sub = res[(res["familia"] == "RandomForest") & (res["tarea"] == tarea)].copy()
    sub["config"] = "n=" + sub["n_estimators"].astype(int).astype(str) + "\nhoja=" + \
        sub["min_samples_leaf"].astype(int).astype(str)
    for peso, color in [("None", u.COLOR_PRINCIPAL), ("balanced_subsample", u.COLOR_SECUNDARIO)]:
        s2 = sub[sub["class_weight"] == peso]
        ax.plot(s2["config"], s2["f1_macro"], "o-", color=color, label=f"class_weight={peso}")
    ax.set_ylabel("F1-macro en validación")
    ax.set_title(f"Random Forest — Tarea {tarea}")
    ax.legend(fontsize=8)
fig.tight_layout()
u.guardar_figura(fig, "ml_02_random_forest")
plt.show()

# %% [7] HISTOGRAM GRADIENT BOOSTING (solo Tarea B)
# Boosting: entrena árboles UNO TRAS OTRO, cada uno corrige los errores del anterior.
# Con 229 clases (Tarea A) necesitaría 229 árboles por iteración -> muy lento, por eso
# se usa solo en la Tarea B (3 clases).
# - learning_rate  : tamaño del paso de cada árbol (pequeño = más lento pero más fino)
# - max_leaf_nodes : complejidad de cada árbol
# - early_stopping : se detiene cuando deja de mejorar en una validación interna
XB_tr_denso, XB_va_denso = XB_tr.toarray(), XB_va.toarray()   # HGB requiere matriz densa
print("\nHistGradientBoosting - Tarea B")
mejor_f1 = -1
for peso in [None, "balanced"]:
    for lr in [0.05, 0.1, 0.2]:
        for hojas in [15, 31]:
            modelo = HistGradientBoostingClassifier(learning_rate=lr, max_leaf_nodes=hojas, max_iter=400,
                                                    early_stopping=True, validation_fraction=0.1,
                                                    class_weight=peso, random_state=u.SEMILLA)
            s = entrenar(modelo, XB_tr_denso, yB_tr)
            m = evaluar(modelo, XB_va_denso, yB_va, f"HGB lr={lr} hojas={hojas} peso={peso}", "B",
                        {"familia": "HistGB", "learning_rate": lr, "max_leaf_nodes": hojas,
                         "class_weight": str(peso), "iteraciones": modelo.n_iter_}, s)
            if m["f1_macro"] > mejor_f1:
                mejor_f1, mejores[("HistGB", "B")] = m["f1_macro"], modelo

# %% [8] TÉCNICAS PARA DATOS DESBALANCEADOS (comparación con Regresión Logística)
# Se aplican SOLO al conjunto de entrenamiento (¡nunca a validación o test!).
#  - Sin balanceo          : datos tal cual
#  - class_weight          : no cambia los datos, cambia el "castigo" por clase
#  - RandomOverSampler     : duplica al azar casos de las clases pequeñas
#  - RandomUnderSampler    : elimina al azar casos de las clases grandes
#  - SMOTE                 : crea casos SINTÉTICOS interpolando entre vecinos cercanos
#  - SMOTE + Tomek links   : SMOTE y luego borra pares "frontera" ambiguos
balance_res = []
for tarea, (X, y, Xv, yv) in {"A": (XA_tr, yA_tr, XA_va, yA_va), "B": (XB_tr, yB_tr, XB_va, yB_va)}.items():
    C_mejor = mejores[("LogReg", tarea)].C           # usamos el mejor C encontrado arriba
    tecnicas = {
        "Sin balanceo": None,
        "class_weight=balanced": "peso",
        "RandomOverSampler": RandomOverSampler(random_state=u.SEMILLA),
        "RandomUnderSampler": RandomUnderSampler(random_state=u.SEMILLA),
        "SMOTE": SMOTE(random_state=u.SEMILLA, k_neighbors=5),
        "SMOTE + Tomek": SMOTETomek(random_state=u.SEMILLA, smote=SMOTE(k_neighbors=5, random_state=u.SEMILLA)),
    }
    if tarea == "A":                                 # con 229 clases el sub-muestreo deja ~7 casos/clase
        tecnicas.pop("SMOTE + Tomek")                # y Tomek sobre ~150 mil filas es muy lento
    print(f"\nTécnicas de balanceo - Tarea {tarea} (LogReg C={C_mejor})")
    for nombre, tecnica in tecnicas.items():
        Xb, yb = X, y
        peso = None
        if tecnica == "peso":
            peso = "balanced"
        elif tecnica is not None:
            Xb, yb = tecnica.fit_resample(X, y)      # genera el nuevo conjunto de entrenamiento
        modelo = LogisticRegression(C=C_mejor, class_weight=peso, max_iter=3000)
        s = entrenar(modelo, Xb, yb)
        m = evaluar(modelo, Xv, yv, f"LogReg + {nombre}", tarea,
                    {"familia": "Balanceo", "tecnica": nombre, "n_train": Xb.shape[0]}, s)
        balance_res.append(m)

bal = pd.DataFrame(balance_res)
fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
for ax, tarea in zip(axes, ["A", "B"]):
    sub = bal[bal["tarea"] == tarea]
    x = np.arange(len(sub))
    ax.bar(x - 0.2, sub["f1_macro"], 0.4, label="F1-macro", color=u.COLOR_PRINCIPAL)
    ax.bar(x + 0.2, sub["accuracy"], 0.4, label="Accuracy", color=u.COLOR_SECUNDARIO)
    ax.set_xticks(x, sub["tecnica"], rotation=25, ha="right")
    ax.set_ylim(max(0, sub[["f1_macro", "accuracy"]].min().min() - 0.1), 1)
    ax.set_title(f"Técnicas de desbalance — Tarea {tarea}")
    ax.legend()
fig.tight_layout()
u.guardar_figura(fig, "ml_03_balanceo")
plt.show()

# %% [9] Guardar resultados y los mejores modelos
res = pd.DataFrame(resultados)
res.to_csv(os.path.join(u.CARPETA_TABLAS, "ml_resultados_validacion.csv"), index=False)
bal.to_csv(os.path.join(u.CARPETA_TABLAS, "ml_balanceo_validacion.csv"), index=False)
for (familia, tarea), modelo in mejores.items():
    joblib.dump(modelo, os.path.join(u.CARPETA_MODELOS, f"mejor_{familia}_tarea{tarea}.joblib"))
    print(f"Guardado: mejor_{familia}_tarea{tarea}.joblib ->", modelo)

# Resumen: el mejor de cada familia
resumen = (res[res["familia"].isin(["Dummy", "LogReg", "RandomForest", "HistGB"])]
           .sort_values("f1_macro", ascending=False).groupby(["tarea", "familia"]).head(1)
           .sort_values(["tarea", "f1_macro"], ascending=[True, False]))
print(resumen[["tarea", "modelo", "accuracy", "balanced_accuracy", "f1_macro", "roc_auc_ovr_macro"]])
print("\n>>> Modelos clásicos terminados.")
