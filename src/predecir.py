# -*- coding: utf-8 -*-
# =============================================================================
# predecir.py  — usar el modelo FINAL ya entrenado con un paciente nuevo
# -----------------------------------------------------------------------------
# Esto es lo que haría el sistema en el hospital ("deployment"): recibe los
# diagnósticos, procedimientos, edad y sexo de un egreso y sugiere los GRD
# más probables y su severidad.
#
# Ejecutar: python src/predecir.py      (requiere haber corrido 02, 03 y 04)
# =============================================================================

# %% [1] Importaciones
import os, sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else "src")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import numpy as np
import pandas as pd
import joblib
import utilidades as u


# %% [2] Cargar el modelo final y su "traductor" de variables
meta = joblib.load(os.path.join(u.CARPETA_MODELOS, "modelo_final_metadatos.joblib"))
constructor = meta["constructor"]          # el mismo ConstructorVariables aprendido con train


def cargar(familia, tarea):
    """Carga el modelo guardado de una familia (MLP -> .keras; resto -> .joblib)."""
    if familia == "MLP":
        from tensorflow import keras
        return keras.models.load_model(os.path.join(u.CARPETA_MODELOS, f"mejor_MLP_tarea{tarea}.keras"))
    return joblib.load(os.path.join(u.CARPETA_MODELOS, f"mejor_{familia}_tarea{tarea}.joblib"))


modelo_A = cargar(meta["tarea_A_familia"], "A")   # GRD completo
modelo_B = cargar(meta["tarea_B_familia"], "B")   # severidad


def proba(modelo, familia, X, K):
    if familia == "MLP":
        return modelo.predict(X, verbose=0)
    p = np.zeros((X.shape[0], K))
    p[:, modelo.classes_] = modelo.predict_proba(X)
    return p


# %% [3] Función de predicción
def predecir_grd(diagnosticos, procedimientos, edad, sexo, top=3):
    """diagnosticos: lista CIE-10 (el 1° es el principal); procedimientos: lista CIE-9-CM."""
    fila = {c: None for c in u.COLS_DIAG + u.COLS_PROC}      # paciente vacío
    for col, cod in zip(u.COLS_DIAG, diagnosticos):          # zip empareja columnas con códigos
        fila[col] = cod
    for col, cod in zip(u.COLS_PROC, procedimientos):
        fila[col] = cod
    fila["Edad"], fila["Sexo"] = edad, sexo
    df = pd.DataFrame([fila])                                # tabla de 1 fila
    X = constructor.transform(df)                            # misma transformación que en train
    pA = proba(modelo_A, meta["tarea_A_familia"], X, len(meta["grd_clases"]))[0]
    pB = proba(modelo_B, meta["tarea_B_familia"], X, 3)[0]
    mejores = np.argsort(pA)[::-1][:top]                     # índices de mayor a menor probabilidad
    sugerencias = pd.DataFrame({
        "GRD": [meta["grd_clases"][k] for k in mejores],
        "Descripción": [meta["descripciones"][meta["grd_clases"][k]] for k in mejores],
        "Probabilidad": pA[mejores].round(3)})
    severidad = dict(zip(["Menor", "Moderada", "Mayor"], [round(float(p), 3) for p in pB]))   # float() = número normal de Python
    return sugerencias, severidad


# %% [4] Ejemplo: parto por cesárea sin complicaciones
sug, sev = predecir_grd(diagnosticos=["O82.1", "Z37.0", "O34.2"],
                        procedimientos=["74.1", "66.32"], edad=31, sexo="Mujer")
print("Paciente 1 — cesárea:\n", sug.to_string(index=False), "\nSeveridad:", sev)

# %% [5] Ejemplo: neumonía en adulto mayor con insuficiencia respiratoria y renal
sug, sev = predecir_grd(diagnosticos=["J18.9", "J96.00", "N17.9", "I10", "E11.9"],
                        procedimientos=["93.96", "87.44", "89.52"], edad=78, sexo="Hombre")
print("\nPaciente 2 — neumonía complicada:\n", sug.to_string(index=False), "\nSeveridad:", sev)
