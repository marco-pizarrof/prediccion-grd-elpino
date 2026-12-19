# -*- coding: utf-8 -*-
# =============================================================================
# 05_figuras_paper.py
# -----------------------------------------------------------------------------
# Genera las figuras del PAPER (en inglés, tamaño de columna IEEE) a partir de
# los resultados ya calculados por los scripts 01-04. No entrena modelos nuevos:
# solo lee tablas (.csv), historiales (.json) y modelos guardados.
# Salida: informe/figuras/fig*.png
# Ejecutar: python src/05_figuras_paper.py   (después de 01, 02, 03 y 04)
# =============================================================================

# %% [1] Importaciones y configuración
import os, sys, json
sys.path.append(os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else "src")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch     # cajas con bordes redondeados (diagrama)
import seaborn as sns
import joblib
from tensorflow import keras
from sklearn.metrics import confusion_matrix, roc_curve, auc, f1_score, top_k_accuracy_score
from sklearn.preprocessing import label_binarize
import utilidades as u

SALIDA = os.path.join(u.CARPETA_PROYECTO, "informe", "figuras")   # carpeta de figuras del paper
os.makedirs(SALIDA, exist_ok=True)
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
                     "legend.fontsize": 6.5, "xtick.labelsize": 7, "ytick.labelsize": 7})
# Ancho de una columna IEEE ≈ 3.5 pulgadas; dos columnas ≈ 7.2 pulgadas
UNA_COL, DOS_COL = 3.5, 7.2
AZUL, NARANJO, GRIS = u.COLOR_PRINCIPAL, u.COLOR_SECUNDARIO, "#7f7f7f"


def guardar(fig, nombre):
    """Guarda la figura en informe/figuras con 300 dpi (calidad de impresión)."""
    fig.savefig(os.path.join(SALIDA, nombre + ".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)                        # cierra la figura para liberar memoria
    print("Figura:", nombre)


T = u.CARPETA_TABLAS
datos = u.obtener_datos()
df = u.limpiar_dataset(u.cargar_dataset())

# %% [2] Fig. 1 — Análisis exploratorio: cola larga del GRD + severidad vs n° de diagnósticos
conteo = df["GRD"].value_counts()
fig, ax = plt.subplots(1, 2, figsize=(DOS_COL, 2.3))
ax[0].plot(np.arange(1, len(conteo) + 1), conteo.values, color=AZUL)
ax[0].set_yscale("log")
ax[0].axhline(u.MIN_CASOS_GRD, color="red", ls="--", lw=1, label="10-case threshold")
ax2 = ax[0].twinx()                        # segundo eje Y compartiendo el eje X
ax2.plot(np.arange(1, len(conteo) + 1), conteo.cumsum() / conteo.sum() * 100, color=NARANJO)
ax2.set_ylabel("Cumulative % of discharges", color=NARANJO)
ax[0].set_xlabel("DRG rank")
ax[0].set_ylabel("Discharges (log scale)", color=AZUL)
ax[0].set_title("(a) Long-tailed distribution of the 526 DRGs")
ax[0].legend(loc="center right")
sns.boxplot(data=df, x="Severidad", y="n_diag", order=["1", "2", "3"], ax=ax[1],
            color="#9ecae1", fliersize=1, linewidth=0.8)
ax[1].set_xticks([0, 1, 2], ["Minor (1)", "Moderate (2)", "Major (3)"])
ax[1].set_xlabel("Severity level")
ax[1].set_ylabel("Number of diagnoses")
ax[1].set_title("(b) Comorbidity burden by severity")
fig.tight_layout()
guardar(fig, "fig1_eda")

# %% [3] Fig. 2 — Selección de hiperparámetros: C de la regresión logística y arquitectura MLP
ml = pd.read_csv(os.path.join(T, "ml_resultados_validacion.csv"))
nn = pd.read_csv(os.path.join(T, "nn_resultados_validacion.csv"))
fig, ax = plt.subplots(1, 2, figsize=(DOS_COL, 2.3))
for tarea, color in [("A", AZUL), ("B", NARANJO)]:
    for peso, estilo in [("None", "o-"), ("balanced", "s--")]:
        s = ml[(ml.familia == "LogReg") & (ml.tarea == tarea) & (ml.class_weight == peso)]
        ax[0].plot(s["C"], s["f1_macro"], estilo, color=color, ms=3,
                   label=f"Task {tarea}, class_weight={peso}")
ax[0].set_xscale("log")
ax[0].set_xlabel("Inverse regularization C")
ax[0].set_ylabel("Validation macro-F1")
ax[0].set_title("(a) Logistic regression: regularization")
ax[0].legend()
s = nn[(nn.tarea == "A") & (nn.experimento == "arquitectura")]
for capas, marca in [(1, "o"), (2, "s"), (3, "^")]:
    for dropout, estilo in [(0.2, "-"), (0.5, ":")]:
        g = s[(s.capas == capas) & (s.dropout == dropout)]
        ax[1].plot(g["neuronas"], g["f1_macro"], marker=marca, ls=estilo, ms=3,
                   label=f"{capas} layer(s), dropout {dropout}")
ax[1].set_xscale("log", base=2)
ax[1].set_xticks([128, 256, 512], ["128", "256", "512"])
ax[1].set_xlabel("Neurons per hidden layer")
ax[1].set_ylabel("Validation macro-F1")
ax[1].set_title("(b) MLP architecture search (Task A, Adam lr=1e-3)")
ax[1].legend(ncol=2)
fig.tight_layout()
guardar(fig, "fig2_hiperparametros")

# %% [4] Fig. 3 — Optimizadores y curvas de entrenamiento (Tarea A)
h = json.load(open(os.path.join(u.CARPETA_MODELOS, "historia_MLP_tareaA.json")))
opt = nn[(nn.tarea == "A") & (nn.experimento.isin(["optimizador"]))].copy()
base = nn[(nn.tarea == "A") & (nn.experimento == "arquitectura")].sort_values("f1_macro").iloc[-1]
filas = [("Adam 1e-3", base["f1_macro"])] + [
    (f"{r.optimizador.upper() if r.optimizador == 'sgd' else r.optimizador.capitalize()} {r.lr:g}", r.f1_macro)
    for r in opt.itertuples()]
fig, ax = plt.subplots(1, 2, figsize=(DOS_COL, 2.3))
nombres, valores = zip(*filas)
colores = [NARANJO if v == max(valores) else AZUL for v in valores]
ax[0].barh(nombres, valores, color=colores)
for i, v in enumerate(valores):
    ax[0].text(v + 0.005, i, f"{v:.3f}", va="center", fontsize=6.5)
ax[0].set_xlim(0.4, 0.75)
ax[0].set_xlabel("Validation macro-F1")
ax[0].set_title("(a) Optimizer and learning rate (Task A)")
ep = np.arange(1, len(h["loss"]) + 1)
ax[1].plot(ep, h["loss"], color=AZUL, label="Train loss")
ax[1].plot(ep, h["val_loss"], color=NARANJO, label="Validation loss")
ax3 = ax[1].twinx()
ax3.plot(ep, h["accuracy"], color=AZUL, ls=":", label="Train acc.")
ax3.plot(ep, h["val_accuracy"], color=NARANJO, ls=":", label="Val. acc.")
ax3.set_ylabel("Accuracy")
mejor = int(np.argmin(h["val_loss"])) + 1
ax[1].axvline(mejor, color=GRIS, ls="--", lw=1)
ax[1].text(mejor - 1, 2.2, f"best\nepoch\n({mejor})", ha="right", fontsize=6.5, color=GRIS)
ax[1].set_xlabel("Epoch")
ax[1].set_ylabel("Cross-entropy loss")
ax[1].set_title("(b) Training curves of the final MLP (Task A)")
l1, e1 = ax[1].get_legend_handles_labels()
l2, e2 = ax3.get_legend_handles_labels()
ax[1].legend(l1 + l2, e1 + e2, loc="upper center", ncol=2)
fig.tight_layout()
guardar(fig, "fig3_entrenamiento")

# %% [5] Fig. 4 — Diagrama de la arquitectura del modelo final (MLP Tarea A), de arriba hacia abajo
fig, ax = plt.subplots(figsize=(UNA_COL, 3.3))
ax.set_xlim(0, 10); ax.set_ylim(0, 12.5); ax.axis("off")    # lienzo de 10 x 12.5 unidades sin ejes
capas = [   # (altura y, texto, color) de cada caja
    (10.4, "Input: 3,690 binary/numeric features\n(multi-hot ICD-10 / ICD-9-CM codes + age, sex, counts)", "#deebf7"),
    (7.7, "Dense (256 units, ReLU) + Dropout (0.2)", "#9ecae1"),
    (5.0, "Dense (256 units, ReLU) + Dropout (0.2)", "#9ecae1"),
    (2.3, "Dense (229 units, Softmax) -> DRG probabilities", "#fdd0a2"),
]
for y, texto, color in capas:
    ax.add_patch(FancyBboxPatch((0.4, y), 9.2, 1.6, boxstyle="round,pad=0.08", fc=color, ec="black", lw=0.6))
    ax.text(5, y + 0.8, texto, ha="center", va="center", fontsize=6.8)
for y in [10.3, 7.6, 4.9]:                                  # flechas entre cajas
    ax.annotate("", xy=(5, y - 0.35), xytext=(5, y), arrowprops=dict(arrowstyle="-|>", lw=0.9))
ax.text(5, 0.9, "Loss: sparse categorical cross-entropy | Optimizer: Adam (lr = 1e-4)\n"
        "Batch 64 | Early stopping (patience 5) | 1.07 M trainable parameters", ha="center", fontsize=6.2)
guardar(fig, "fig4_arquitectura")

# %% [6] Fig. 5 — Comparación de modelos en el conjunto de prueba
comp = pd.read_csv(os.path.join(T, "final_comparacion_test.csv"))
traduccion = {"Regresión Logística": "Logistic Reg.", "Random Forest": "Random Forest",
              "Red Neuronal MLP": "MLP (deep)", "Gradient Boosting (HGB)": "Hist. Gradient Boost.",
              "Dummy (clase mayoritaria)": "Majority baseline"}
comp["Model"] = comp["modelo"].map(traduccion)
metricas = {"accuracy": "Accuracy", "balanced_accuracy": "Balanced acc.", "f1_macro": "Macro-F1"}
fig, ax = plt.subplots(1, 2, figsize=(DOS_COL, 2.3))
for a, tarea, titulo in [(ax[0], "A", "(a) Task A: full DRG (229 classes)"),
                         (ax[1], "B", "(b) Task B: severity (3 classes)")]:
    s = comp[(comp.tarea == tarea) & (comp.Model != "Majority baseline")].set_index("Model")
    s[list(metricas)].rename(columns=metricas).plot.bar(ax=a, width=0.8, color=["#c6dbef", "#6baed6", AZUL],
                                                         edgecolor="black", linewidth=0.3)
    a.set_title(titulo); a.set_xlabel("")
    a.set_ylim(0.4 if tarea == "A" else 0.75, 1.0)
    a.set_xticklabels(a.get_xticklabels(), rotation=0)
    a.legend(loc="upper left", ncol=3)
fig.tight_layout()
guardar(fig, "fig5_comparacion")

# %% [7] Fig. 6 — Tarea B: matriz de confusión y ROC de la Regresión Logística
logreg_B = joblib.load(os.path.join(u.CARPETA_MODELOS, "mejor_LogReg_tareaB.joblib"))
yB = datos["yB_test"]
pB = logreg_B.predict_proba(datos["X_test"])
etiquetas = ["Minor", "Moderate", "Major"]
cm = confusion_matrix(yB, pB.argmax(1))
cmn = cm / cm.sum(1, keepdims=True)
fig, ax = plt.subplots(1, 2, figsize=(DOS_COL, 2.5), gridspec_kw={"width_ratios": [1, 1.25]})
anot = np.array([[f"{cmn[i, j]:.2f}\n({cm[i, j]})" for j in range(3)] for i in range(3)])
sns.heatmap(cmn, annot=anot, fmt="", cmap="Blues", vmin=0, vmax=1, cbar=False,
            xticklabels=etiquetas, yticklabels=etiquetas, ax=ax[0], annot_kws={"fontsize": 7})
ax[0].set_xlabel("Predicted"); ax[0].set_ylabel("True")
ax[0].set_title("(a) Confusion matrix (row-normalized = recall)")
Y = label_binarize(yB, classes=[0, 1, 2])
for k, (nombre, color) in enumerate(zip(etiquetas, ["#6baed6", NARANJO, "#2ca02c"])):
    fpr, tpr, _ = roc_curve(Y[:, k], pB[:, k])
    ax[1].plot(fpr, tpr, color=color, lw=1.3, label=f"{nombre} vs rest (AUC={auc(fpr, tpr):.3f})")
ax[1].plot([0, 1], [0, 1], "k--", lw=0.8, label="Chance (AUC=0.5)")
ax[1].set_xlabel("False positive rate"); ax[1].set_ylabel("True positive rate (recall)")
ax[1].set_title("(b) One-vs-rest ROC curves")
ax[1].legend(loc="lower right")
fig.tight_layout()
guardar(fig, "fig6_severidad")

# %% [8] Fig. 7 — Tarea A: top-k accuracy y efecto de la cola larga (MLP final)
mlp_A = keras.models.load_model(os.path.join(u.CARPETA_MODELOS, "mejor_MLP_tareaA.keras"))
logreg_A = joblib.load(os.path.join(u.CARPETA_MODELOS, "mejor_LogReg_tareaA.joblib"))
XA = datos["X_test"][datos["mA_test"]]
yA = datos["yA_test"]
K = len(datos["grd_clases"])
pA = mlp_A.predict(XA.toarray(), verbose=0)
pL = np.zeros((XA.shape[0], K)); pL[:, logreg_A.classes_] = logreg_A.predict_proba(XA)
ks = range(1, 11)
fig, ax = plt.subplots(1, 2, figsize=(DOS_COL, 2.3))
for p, nombre, color in [(pA, "MLP", NARANJO), (pL, "Logistic Reg.", AZUL)]:
    ax[0].plot(ks, [top_k_accuracy_score(yA, p, k=k, labels=np.arange(K)) for k in ks], "o-",
               ms=3, color=color, label=nombre)
ax[0].set_xlabel("k (number of suggested DRGs)"); ax[0].set_ylabel("Top-k accuracy (test)")
ax[0].set_title("(a) DRG suggestion lists"); ax[0].legend()
f1c = f1_score(yA, pA.argmax(1), average=None, labels=np.arange(K), zero_division=0)
soporte = np.bincount(datos["yA_train"], minlength=K)
ax[1].scatter(soporte, f1c, s=6, alpha=0.6, color=AZUL)
grupos = pd.cut(soporte, [0, 15, 30, 60, 1e4])
medias = pd.Series(f1c).groupby(grupos).mean()
centros = [10, 22, 43, 150]
ax[1].plot(centros, medias.values, "s-", color=NARANJO, ms=4, label="Mean F1 per frequency bin")
ax[1].set_xscale("log")
ax[1].set_xlabel("Training examples of the DRG (log)"); ax[1].set_ylabel("Per-class F1 (test)")
ax[1].set_title("(b) Long-tail effect (MLP)"); ax[1].legend(loc="lower right")
fig.tight_layout()
guardar(fig, "fig7_topk_colalarga")
print("\n>>> Figuras del paper listas en informe/figuras/")
