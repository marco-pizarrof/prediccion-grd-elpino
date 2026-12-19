# -*- coding: utf-8 -*-
# =============================================================================
# 03_red_neuronal.py   (Deep Learning con TensorFlow / Keras)
# -----------------------------------------------------------------------------
# OBJETIVO: entrenar REDES NEURONALES para las mismas dos tareas y elegir
# EXPERIMENTALMENTE su arquitectura e hiperparámetros:
#
#   Experimento 1 - MLP (Perceptrón Multicapa) sobre la "bolsa de códigos":
#       búsqueda en grilla de: n° de capas ocultas, neuronas por capa, dropout.
#   Experimento 2 - Optimizadores y tasa de aprendizaje (Adam, RMSprop, SGD).
#   Experimento 3 - Ponderación de clases (class_weight) para el desbalance.
#   Experimento 4 - Redes con EMBEDDINGS (cada código CIE se convierte en un
#       vector aprendido) con dos variantes: promedio (pooling) y LSTM.
#
# La red se entrena minimizando la ENTROPÍA CRUZADA CATEGÓRICA (función de
# costo) con descenso del gradiente (optimizador Adam) y retropropagación.
# Se usa EARLY STOPPING: si la pérdida en validación no mejora en 5 épocas,
# se detiene y se recuperan los mejores pesos (evita sobreajuste).
#
# Ejecutar: python src/03_red_neuronal.py    (~10-25 min en Mac M1, CPU)
# =============================================================================

# %% [1] Importaciones
import os, sys, time, json
sys.path.append(os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else "src")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"     # oculta mensajes informativos de TensorFlow
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf                       # motor de deep learning de Google
from tensorflow import keras                  # interfaz "amigable" para construir redes
from keras import layers                      # capas: Dense, Dropout, Embedding, LSTM, ...
from sklearn.utils.class_weight import compute_class_weight   # pesos para clases desbalanceadas
import utilidades as u

u.fijar_semillas()
print("TensorFlow versión:", tf.__version__)

# %% [2] Datos
datos = u.obtener_datos()
# Keras trabaja con matrices densas (todas las celdas en memoria). 10 mil x 3.690 cabe sin problema.
Xtr = datos["X_train"].toarray()
Xva = datos["X_val"].toarray()
TAREAS = {
    "A": dict(Xtr=Xtr[datos["mA_train"]], ytr=datos["yA_train"],
              Xva=Xva[datos["mA_val"]], yva=datos["yA_val"], K=len(datos["grd_clases"])),
    "B": dict(Xtr=Xtr, ytr=datos["yB_train"], Xva=Xva, yva=datos["yB_val"], K=3),
}
N_VARIABLES = Xtr.shape[1]
print("Variables de entrada:", N_VARIABLES)


# %% [3] Función que CONSTRUYE una red MLP según hiperparámetros
def construir_mlp(n_entradas, n_clases, capas=1, neuronas=256, dropout=0.3,
                  optimizador="adam", tasa_aprendizaje=1e-3, batch_norm=False):
    """Crea un Perceptrón Multicapa (MLP).

    Arquitectura:  Entrada -> [Dense(ReLU) -> (BatchNorm) -> Dropout] x capas -> Dense(softmax)
      - Dense       : capa "totalmente conectada": cada neurona recibe TODAS las entradas,
                      calcula  z = w·x + b  y aplica una función de activación.
      - ReLU        : activación f(z) = max(0, z). Rápida y evita el "gradiente que se desvanece".
      - Dropout     : apaga al azar un % de neuronas en cada paso de entrenamiento -> regulariza.
      - BatchNorm   : normaliza las salidas de la capa -> entrenamiento más estable.
      - Softmax     : convierte los K puntajes finales en probabilidades que suman 1.
    """
    modelo = keras.Sequential(name=f"MLP_{capas}x{neuronas}_do{dropout}")  # red "en secuencia"
    modelo.add(keras.Input(shape=(n_entradas,)))           # capa de entrada (tamaño = n° variables)
    for _ in range(capas):                                  # "_" = variable que no usamos
        modelo.add(layers.Dense(neuronas, activation="relu"))
        if batch_norm:
            modelo.add(layers.BatchNormalization())
        modelo.add(layers.Dropout(dropout))
    modelo.add(layers.Dense(n_clases, activation="softmax"))  # capa de salida
    # Elegimos el OPTIMIZADOR: algoritmo que actualiza los pesos usando el gradiente
    opt = {"adam": keras.optimizers.Adam, "rmsprop": keras.optimizers.RMSprop,
           "sgd": keras.optimizers.SGD}[optimizador](learning_rate=tasa_aprendizaje)
    # compile = "configurar el aprendizaje":
    #   loss = función de costo -> sparse_categorical_crossentropy (entropía cruzada;
    #          "sparse" significa que las etiquetas son enteros 0..K-1 y no vectores one-hot)
    #   metrics = qué mostrar durante el entrenamiento (no se optimiza, solo se observa)
    modelo.compile(optimizer=opt, loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return modelo


def entrenar_y_evaluar(modelo, t, nombre, pesos_clase=None, epocas=80, batch=64, verbose=0):
    """Entrena con early stopping y devuelve (métricas en validación, historial)."""
    parada_temprana = keras.callbacks.EarlyStopping(
        monitor="val_loss",           # vigila la pérdida en validación
        patience=5,                   # tolera 5 épocas sin mejorar
        restore_best_weights=True)    # al final, vuelve a los pesos de la mejor época
    t0 = time.time()
    hist = modelo.fit(
        t["Xtr"], t["ytr"],                         # datos de entrenamiento
        validation_data=(t["Xva"], t["yva"]),       # datos para monitorear
        epochs=epocas,                              # máximo de pasadas completas por los datos
        batch_size=batch,                           # n° de ejemplos por actualización de pesos
        class_weight=pesos_clase,                   # castigo extra para clases pequeñas
        callbacks=[parada_temprana], verbose=verbose)
    segundos = time.time() - t0
    prob = modelo.predict(t["Xva"], verbose=0)      # probabilidades en validación
    m = u.calcular_metricas(t["yva"], prob.argmax(axis=1), prob, clases=np.arange(t["K"]), nombre=nombre)
    m.update({"segundos_entrenamiento": segundos, "epocas": len(hist.history["loss"]),
              "parametros": modelo.count_params()})
    print(f"  {nombre:<55} F1-macro={m['f1_macro']:.4f} Acc={m['accuracy']:.4f} "
          f"épocas={m['epocas']} params={m['parametros']:,}")
    return m, hist.history


resultados = []
historias = {}
mejores = {}

# %% [4] EXPERIMENTO 1: búsqueda en grilla de la arquitectura MLP
GRILLA = [(capas, neuronas, dropout) for capas in [1, 2, 3] for neuronas in [128, 256, 512]
          for dropout in [0.2, 0.5]]           # 3 x 3 x 2 = 18 arquitecturas por tarea
for tarea, t in TAREAS.items():
    print(f"\nExperimento 1 - Arquitectura MLP - Tarea {tarea}")
    mejor_f1 = -1
    for capas, neuronas, dropout in GRILLA:
        tf.keras.backend.clear_session()        # limpia memoria de modelos anteriores
        u.fijar_semillas()
        modelo = construir_mlp(N_VARIABLES, t["K"], capas, neuronas, dropout)
        m, h = entrenar_y_evaluar(modelo, t, f"MLP capas={capas} neuronas={neuronas} dropout={dropout}")
        m.update({"tarea": tarea, "experimento": "arquitectura", "capas": capas,
                  "neuronas": neuronas, "dropout": dropout, "optimizador": "adam", "lr": 1e-3})
        resultados.append(m)
        if m["f1_macro"] > mejor_f1:
            mejor_f1 = m["f1_macro"]
            mejores[tarea] = dict(config=(capas, neuronas, dropout), modelo=modelo, hist=h, metr=m,
                                  opt=("adam", 1e-3))

res = pd.DataFrame(resultados)
fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
for ax, tarea in zip(axes, ["A", "B"]):
    sub = res[(res["tarea"] == tarea) & (res["experimento"] == "arquitectura")]
    for (capas, dropout), g in sub.groupby(["capas", "dropout"]):
        ax.plot(g["neuronas"], g["f1_macro"], "o-" if dropout == 0.2 else "s--",
                label=f"{capas} capa(s), dropout={dropout}")
    ax.set_xscale("log", base=2)
    ax.set_xticks([128, 256, 512], ["128", "256", "512"])
    ax.set_xlabel("Neuronas por capa oculta")
    ax.set_ylabel("F1-macro (validación)")
    ax.set_title(f"Búsqueda de arquitectura MLP — Tarea {tarea}")
    ax.legend(fontsize=8)
fig.tight_layout()
u.guardar_figura(fig, "nn_01_arquitectura")
plt.show()

# %% [5] EXPERIMENTO 2: optimizador y tasa de aprendizaje (con la mejor arquitectura)
for tarea, t in TAREAS.items():
    capas, neuronas, dropout = mejores[tarea]["config"]
    print(f"\nExperimento 2 - Optimizadores - Tarea {tarea} (arquitectura {capas}x{neuronas}, do={dropout})")
    for opt, lr in [("adam", 1e-2), ("adam", 1e-4), ("rmsprop", 1e-3), ("sgd", 1e-2), ("sgd", 1e-1)]:
        tf.keras.backend.clear_session(); u.fijar_semillas()
        modelo = construir_mlp(N_VARIABLES, t["K"], capas, neuronas, dropout, opt, lr)
        m, h = entrenar_y_evaluar(modelo, t, f"MLP {opt} lr={lr}", epocas=150)
        m.update({"tarea": tarea, "experimento": "optimizador", "capas": capas, "neuronas": neuronas,
                  "dropout": dropout, "optimizador": opt, "lr": lr})
        resultados.append(m)
        historias[f"{tarea}_{opt}_{lr}"] = h
        if m["f1_macro"] > mejores[tarea]["metr"]["f1_macro"]:   # guardamos también el optimizador
            mejores[tarea] = dict(config=(capas, neuronas, dropout), modelo=modelo, hist=h, metr=m,
                                  opt=(opt, lr))
    historias[f"{tarea}_adam_0.001"] = mejores[tarea]["hist"]   # la de la grilla (Adam 1e-3)

fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
for ax, tarea in zip(axes, ["A", "B"]):
    for clave, h in historias.items():
        if clave.startswith(tarea + "_"):
            ax.plot(h["val_loss"], label=clave[2:].replace("_", " lr="))
    ax.set_xlabel("Época")
    ax.set_ylabel("Pérdida (entropía cruzada) en validación")
    ax.set_title(f"Convergencia por optimizador — Tarea {tarea}")
    ax.set_yscale("log")
    ax.legend(fontsize=8)
fig.tight_layout()
u.guardar_figura(fig, "nn_02_optimizadores")
plt.show()

# %% [6] EXPERIMENTO 3: ponderación de clases (class_weight) y BatchNorm
for tarea, t in TAREAS.items():
    capas, neuronas, dropout = mejores[tarea]["config"]
    opt, lr = mejores[tarea]["opt"]               # el mejor optimizador del Experimento 2
    pesos = compute_class_weight("balanced", classes=np.unique(t["ytr"]), y=t["ytr"])
    # Con 229 clases algunos pesos son enormes (clase con 7 casos -> peso ~6);
    # usamos la raíz cuadrada para suavizarlos (una práctica común en long-tail).
    pesos_suaves = {int(c): float(np.sqrt(p)) for c, p in zip(np.unique(t["ytr"]), pesos)}
    pesos_full = {int(c): float(p) for c, p in zip(np.unique(t["ytr"]), pesos)}
    print(f"\nExperimento 3 - Desbalance y BatchNorm - Tarea {tarea} ({opt} lr={lr})")
    for nombre, pw, bn in [("class_weight balanced", pesos_full, False),
                           ("class_weight sqrt(balanced)", pesos_suaves, False),
                           ("BatchNorm", None, True)]:
        tf.keras.backend.clear_session(); u.fijar_semillas()
        modelo = construir_mlp(N_VARIABLES, t["K"], capas, neuronas, dropout, opt, lr, batch_norm=bn)
        m, h = entrenar_y_evaluar(modelo, t, f"MLP + {nombre}", pesos_clase=pw, epocas=150)
        m.update({"tarea": tarea, "experimento": "desbalance/bn", "capas": capas, "neuronas": neuronas,
                  "dropout": dropout, "optimizador": opt, "lr": lr, "variante": nombre})
        resultados.append(m)
        if m["f1_macro"] > mejores[tarea]["metr"]["f1_macro"]:
            mejores[tarea] = dict(config=(capas, neuronas, dropout), modelo=modelo, hist=h, metr=m,
                                  opt=(opt, lr))


# %% [7] EXPERIMENTO 4: redes con EMBEDDINGS de códigos (pooling y LSTM)
# Idea: en vez de un vector 0/1 gigante, cada paciente es una LISTA de códigos
# (como una frase es una lista de palabras). Cada código se transforma en un vector
# denso de 64 números que la red APRENDE (embedding). Luego se resume la lista:
#   - GlobalAveragePooling: promedio de los vectores (el orden NO importa)
#   - LSTM: red recurrente que lee los códigos en orden (el orden SÍ importa)
N_CODIGOS = N_VARIABLES - len(u.ConstructorVariables.NOMBRES_NUMERICAS)   # columnas que son códigos


def a_secuencias(X):
    """Convierte cada fila 0/1 en la lista de índices de los códigos presentes (+1; 0 = relleno)."""
    seqs = [np.nonzero(fila[:N_CODIGOS])[0] + 1 for fila in X]   # nonzero = posiciones con 1
    largo = max(len(s) for s in seqs)
    return keras.utils.pad_sequences(seqs, maxlen=largo, padding="post")  # rellena con 0 al final


def construir_embedding(n_clases, largo, tipo="pooling", dim=64):
    entrada_cod = keras.Input(shape=(largo,), name="codigos")
    entrada_num = keras.Input(shape=(len(u.ConstructorVariables.NOMBRES_NUMERICAS),), name="numericas")
    emb = layers.Embedding(input_dim=N_CODIGOS + 1, output_dim=dim, mask_zero=True)(entrada_cod)
    # mask_zero=True -> la red ignora los ceros de relleno
    resumen = layers.GlobalAveragePooling1D()(emb) if tipo == "pooling" else layers.LSTM(64)(emb)
    x = layers.Concatenate()([resumen, entrada_num])     # unimos códigos + edad/sexo/conteos
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    salida = layers.Dense(n_clases, activation="softmax")(x)
    modelo = keras.Model([entrada_cod, entrada_num], salida, name=f"Embedding_{tipo}")
    modelo.compile(optimizer=keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy",
                   metrics=["accuracy"])
    return modelo


for tarea, t in TAREAS.items():
    print(f"\nExperimento 4 - Embeddings - Tarea {tarea}")
    S_tr, S_va = a_secuencias(t["Xtr"]), a_secuencias(t["Xva"])
    largo = max(S_tr.shape[1], S_va.shape[1])
    S_tr = keras.utils.pad_sequences(S_tr, maxlen=largo, padding="post")
    S_va = keras.utils.pad_sequences(S_va, maxlen=largo, padding="post")
    t_emb = dict(Xtr=[S_tr, t["Xtr"][:, N_CODIGOS:]], ytr=t["ytr"],
                 Xva=[S_va, t["Xva"][:, N_CODIGOS:]], yva=t["yva"], K=t["K"])
    for tipo in ["pooling", "lstm"]:
        tf.keras.backend.clear_session(); u.fijar_semillas()
        modelo = construir_embedding(t["K"], largo, tipo)
        m, h = entrenar_y_evaluar(modelo, t_emb, f"Embedding(64) + {tipo}", epocas=60)
        m.update({"tarea": tarea, "experimento": "embedding", "variante": tipo})
        resultados.append(m)

# %% [8] CURVAS DE ENTRENAMIENTO del mejor MLP (pérdida y accuracy vs épocas)
fig, axes = plt.subplots(2, 2, figsize=(13, 8))
for fila, tarea in enumerate(["A", "B"]):
    h = mejores[tarea]["hist"]
    ep = np.arange(1, len(h["loss"]) + 1)
    axes[fila, 0].plot(ep, h["loss"], "o-", label="Entrenamiento", color=u.COLOR_PRINCIPAL)
    axes[fila, 0].plot(ep, h["val_loss"], "s-", label="Validación", color=u.COLOR_SECUNDARIO)
    mejor_ep = int(np.argmin(h["val_loss"])) + 1
    axes[fila, 0].axvline(mejor_ep, color="gray", ls="--", label=f"Mejor época ({mejor_ep})")
    axes[fila, 0].set_title(f"Tarea {tarea}: pérdida (entropía cruzada) vs épocas")
    axes[fila, 0].set_xlabel("Época"); axes[fila, 0].set_ylabel("Loss"); axes[fila, 0].legend()
    axes[fila, 1].plot(ep, h["accuracy"], "o-", label="Entrenamiento", color=u.COLOR_PRINCIPAL)
    axes[fila, 1].plot(ep, h["val_accuracy"], "s-", label="Validación", color=u.COLOR_SECUNDARIO)
    axes[fila, 1].axvline(mejor_ep, color="gray", ls="--")
    axes[fila, 1].set_title(f"Tarea {tarea}: accuracy vs épocas")
    axes[fila, 1].set_xlabel("Época"); axes[fila, 1].set_ylabel("Accuracy"); axes[fila, 1].legend()
fig.tight_layout()
u.guardar_figura(fig, "nn_03_curvas_entrenamiento")
plt.show()
# CÓMO LEERLO: si la pérdida de entrenamiento sigue bajando pero la de validación
# empieza a SUBIR, el modelo está memorizando (SOBREAJUSTE / overfitting).
# El early stopping corta justo en la mejor época de validación.

# %% [9] Guardar resultados y mejores redes
res = pd.DataFrame(resultados)
res.to_csv(os.path.join(u.CARPETA_TABLAS, "nn_resultados_validacion.csv"), index=False)
for tarea in TAREAS:
    mejores[tarea]["modelo"].save(os.path.join(u.CARPETA_MODELOS, f"mejor_MLP_tarea{tarea}.keras"))
    with open(os.path.join(u.CARPETA_MODELOS, f"historia_MLP_tarea{tarea}.json"), "w") as f:
        json.dump({k: [float(v) for v in vals] for k, vals in mejores[tarea]["hist"].items()}, f)
    print(f"Mejor MLP Tarea {tarea}: config={mejores[tarea]['config']} opt={mejores[tarea]['opt']} "
          f"F1-macro val={mejores[tarea]['metr']['f1_macro']:.4f}  ({mejores[tarea]['metr']['modelo']})")
    mejores[tarea]["modelo"].summary()
print("\n>>> Redes neuronales terminadas.")
