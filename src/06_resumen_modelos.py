# -*- coding: utf-8 -*-
# =============================================================================
# 06_resumen_modelos.py
# -----------------------------------------------------------------------------
# OBJETIVO: resumir en UN gráfico el rendimiento de todos los modelos entrenados
# y el camino de decisiones que llevó al modelo final.
#   (a) Camino de decisiones de la Tarea A (F1-macro en VALIDACIÓN): cada barra
#       es un paso del proceso experimental, desde la línea base hasta la MLP.
#   (b) Tarea A: F1-macro en TEST de cada familia, con su IC 95% (bootstrap).
#   (c) Tarea B: lo mismo para la severidad.
#
# NO entrena ni modifica modelos: solo LEE las tablas .csv que generaron los
# scripts 02, 03 y 04. Por eso los valores son exactamente los del paper.
# Salida: resultados/figuras/resumen_modelos.png
# Ejecutar: python src/06_resumen_modelos.py   (requiere haber corrido 02, 03 y 04)
# =============================================================================

# %% [1] Importaciones y lectura de tablas
import os, sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else "src")
import warnings
warnings.filterwarnings("ignore")         # oculta avisos que no afectan el resultado
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from utilidades import CARPETA_TABLAS, guardar_figura

ml = pd.read_csv(os.path.join(CARPETA_TABLAS, "ml_resultados_validacion.csv"))      # modelos clásicos (validación)
nn = pd.read_csv(os.path.join(CARPETA_TABLAS, "nn_resultados_validacion.csv"))      # redes neuronales (validación)
test = pd.read_csv(os.path.join(CARPETA_TABLAS, "final_comparacion_test.csv"))      # comparación final (test)

AZUL = "#257de0"      # modelo elegido
GRIS = "#b4b4b4"      # alternativas evaluadas
GRIS_CLARO = "#dcdcdc"  # línea base (Dummy)
TEXTO = "#191919"
TEXTO_2 = "#666666"


# %% [2] Panel (a): camino de decisiones de la Tarea A (validación)
def f1_ml(condicion):
    """Mejor F1-macro de validación entre las filas de 'ml' que cumplen la condición."""
    return ml.loc[condicion & (ml.tarea == "A"), "f1_macro"].max()


nnA = nn[nn.tarea == "A"]
camino = [
    ("Línea base (Dummy)", f1_ml(ml.familia == "Dummy"), "base"),
    ("Regresión Logística", f1_ml((ml.familia == "LogReg") & ml.class_weight.isna()), "alt"),
    ("Reg. Logística + class_weight", f1_ml((ml.familia == "LogReg") & (ml.class_weight == "balanced")), "alt"),
    ("Random Forest (mejor grilla)", f1_ml(ml.modelo.str.startswith("RF")), "alt"),
    ("MLP: mejor arquitectura (Adam 1e-3)", nnA[nnA.modelo.str.startswith("MLP capas=")].f1_macro.max(), "alt"),
    ("MLP + Adam lr=1e-4 (FINAL)", nnA.loc[nnA.modelo == "MLP adam lr=0.0001", "f1_macro"].iloc[0], "final"),
]
print("Camino de decisiones (Tarea A, F1-macro validación):")
for nombre, valor, _ in camino:
    print(f"  {nombre:40s} {valor:.3f}")


# %% [3] Paneles (b) y (c): comparación en test con intervalo de confianza
def ic(texto):
    """Convierte el texto '[0.496, 0.555]' en una tupla de números (0.496, 0.555)."""
    if not isinstance(texto, str):
        return (np.nan, np.nan)
    a, b = texto.strip("[]").split(",")
    return float(a), float(b)


FINAL = {"A": "Red Neuronal MLP", "B": "Regresión Logística"}   # modelos elegidos en validación (script 04)


def panel_test(ax, tarea, titulo):
    """Barras horizontales del F1-macro en test, ordenadas, con el modelo final resaltado."""
    t = test[test.tarea == tarea].sort_values("f1_macro").reset_index(drop=True)
    colores = [AZUL if m == FINAL[tarea] else (GRIS_CLARO if m.startswith("Dummy") else GRIS) for m in t.modelo]
    ax.barh(t.modelo, t.f1_macro, color=colores, height=0.6, edgecolor="white", linewidth=2)
    for i, fila in t.iterrows():
        lo, hi = ic(fila.f1_macro_IC95)
        if not np.isnan(lo):                                    # bigote = intervalo de confianza 95%
            ax.plot([lo, hi], [i, i], color=TEXTO, linewidth=1.2)
        ax.text(max(fila.f1_macro, 0 if np.isnan(hi) else hi) + 0.015, i,
                f"{fila.f1_macro:.3f}", va="center", fontsize=9,
                color=TEXTO, fontweight="bold" if fila.modelo == FINAL[tarea] else "normal")
    ax.set_xlim(0, 1.08)
    ax.set_title(titulo, fontsize=11, color=TEXTO, loc="left")
    ax.set_xlabel("F1-macro en test (línea negra = IC 95%)", fontsize=9, color=TEXTO_2)


# %% [4] Figura final
fig, axes = plt.subplots(1, 3, figsize=(17, 5.2), gridspec_kw={"width_ratios": [1.25, 1, 1]})

ax = axes[0]
nombres = [c[0] for c in camino][::-1]                       # de arriba hacia abajo = orden del proceso
valores = [c[1] for c in camino][::-1]
colores = [{"base": GRIS_CLARO, "alt": GRIS, "final": AZUL}[c[2]] for c in camino][::-1]
ax.barh(nombres, valores, color=colores, height=0.6, edgecolor="white", linewidth=2)
for i, v in enumerate(valores):
    ax.text(v + 0.012, i, f"{v:.3f}", va="center", fontsize=9, color=TEXTO,
            fontweight="bold" if i == 0 else "normal")
ax.set_xlim(0, 0.85)
ax.set_title("(a) Tarea A: camino de decisiones (validación)", fontsize=11, color=TEXTO, loc="left")
ax.set_xlabel("F1-macro en validación", fontsize=9, color=TEXTO_2)

panel_test(axes[1], "A", "(b) Tarea A: GRD completo, 229 clases (test)")
panel_test(axes[2], "B", "(c) Tarea B: severidad, 3 clases (test)")

for ax in axes:                                              # ejes discretos: sin marco superior/derecho
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#c8c8c8")
    ax.tick_params(colors=TEXTO_2, labelsize=9)
    ax.grid(axis="y", visible=False)                         # sin líneas horizontales
    ax.grid(axis="x", color="#ececec", linewidth=0.8)
    ax.set_axisbelow(True)

fig.suptitle("Rendimiento de todos los modelos entrenados — azul: modelo elegido; gris: alternativas evaluadas",
             fontsize=12, color=TEXTO, x=0.01, ha="left")
fig.tight_layout()
print("Figura guardada en:", guardar_figura(fig, "resumen_modelos"))
plt.show()
