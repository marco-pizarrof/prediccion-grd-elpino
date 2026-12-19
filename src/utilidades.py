# -*- coding: utf-8 -*-
# =============================================================================
# utilidades.py
# -----------------------------------------------------------------------------
# Módulo con FUNCIONES COMPARTIDAS por todos los scripts del proyecto.
# Un "módulo" en Python es simplemente un archivo .py que otros archivos
# pueden "importar" (usar) con la instrucción:  import utilidades
#
# Aquí ponemos lo que se repite en varios scripts, para no copiar y pegar:
#   1) Rutas (carpetas) del proyecto.
#   2) Lectura y limpieza del dataset del Hospital El Pino.
#   3) Construcción de las variables de entrada (X) y de salida (y).
#   4) División en conjuntos de entrenamiento / validación / prueba.
#   5) Cálculo de métricas (accuracy, precision, recall, F1, AUC, ...).
#   6) Gráficos reutilizables (matriz de confusión, curvas ROC y PR).
# =============================================================================

# -----------------------------------------------------------------------------
# 1. IMPORTACIONES (traemos "cajas de herramientas" ya hechas por otras personas)
# -----------------------------------------------------------------------------
import os                      # "os" permite trabajar con carpetas y rutas de archivos
import re                      # "re" = expresiones regulares: buscar patrones en textos
import json                    # "json" permite guardar/leer diccionarios en archivos de texto
import random                  # "random" genera números aleatorios (lo usamos para fijar la semilla)

import numpy as np             # numpy: cálculo numérico con arreglos (vectores y matrices)
import pandas as pd            # pandas: manejo de tablas (DataFrames), como un Excel en Python
import sys                     # sys: información del intérprete de Python
import matplotlib              # matplotlib: librería base para hacer gráficos
if "ipykernel" not in sys.modules:   # si NO estamos en un notebook / celda interactiva...
    matplotlib.use("Agg")      # ..."Agg" dibuja en memoria y guarda en archivo (no abre ventanas).
                               #  En VS Code / PyCharm (modo celdas) los gráficos se ven en pantalla.
import matplotlib.pyplot as plt  # pyplot: la forma "fácil" de usar matplotlib (plt.plot, plt.bar, ...)
import seaborn as sns          # seaborn: gráficos estadísticos más bonitos, construidos sobre matplotlib

from sklearn.model_selection import train_test_split   # función que divide datos en train/test
from sklearn.feature_extraction.text import CountVectorizer  # convierte "textos" en columnas 0/1
from sklearn.preprocessing import label_binarize       # convierte etiquetas en matriz one-hot (0/1)
from sklearn.metrics import (                          # métricas para evaluar clasificadores
    accuracy_score,            # exactitud: % de aciertos totales
    balanced_accuracy_score,   # exactitud balanceada: promedio del recall de cada clase
    precision_score,           # precisión: de lo que predije como clase X, ¿cuánto era X?
    recall_score,              # recall (sensibilidad): de lo que ERA clase X, ¿cuánto detecté?
    f1_score,                  # F1: media armónica entre precisión y recall
    log_loss,                  # log-loss = entropía cruzada (la función de costo)
    roc_auc_score,             # área bajo la curva ROC
    top_k_accuracy_score,      # acierto si la clase real está entre las k más probables
    confusion_matrix,          # matriz de confusión (tabla real vs predicho)
    roc_curve,                 # puntos (FPR, TPR) para dibujar la curva ROC
    precision_recall_curve,    # puntos (recall, precision) para la curva PR
    auc,                       # calcula el área bajo cualquier curva
)

# -----------------------------------------------------------------------------
# 2. RUTAS DEL PROYECTO
# -----------------------------------------------------------------------------
# __file__ es la ruta de ESTE archivo (utilidades.py).
# os.path.abspath la convierte en ruta completa; dirname sube una carpeta.
CARPETA_SRC = os.path.dirname(os.path.abspath(__file__))        # .../Proyecto1_GRD/src
CARPETA_PROYECTO = os.path.dirname(CARPETA_SRC)                 # .../Proyecto1_GRD
CARPETA_DATOS = os.path.join(CARPETA_PROYECTO, "data")          # donde está el CSV
CARPETA_RESULTADOS = os.path.join(CARPETA_PROYECTO, "resultados")  # salidas generales
CARPETA_FIGURAS = os.path.join(CARPETA_RESULTADOS, "figuras")   # imágenes .png
CARPETA_TABLAS = os.path.join(CARPETA_RESULTADOS, "tablas")     # tablas .csv
CARPETA_MODELOS = os.path.join(CARPETA_PROYECTO, "modelos")     # modelos entrenados

ARCHIVO_DATASET = os.path.join(CARPETA_DATOS, "dataset_elpino.csv")  # dataset principal

# Creamos las carpetas de salida si no existen (exist_ok=True evita error si ya existen)
for carpeta in [CARPETA_RESULTADOS, CARPETA_FIGURAS, CARPETA_TABLAS, CARPETA_MODELOS]:
    os.makedirs(carpeta, exist_ok=True)

# -----------------------------------------------------------------------------
# 3. CONSTANTES (valores fijos que usamos en todo el proyecto)
# -----------------------------------------------------------------------------
SEMILLA = 42            # "semilla" aleatoria: con el mismo número, los resultados se repiten igual
N_DIAG = 35             # el dataset trae 35 columnas de diagnósticos (1 principal + 34 secundarios)
N_PROC = 30             # y 30 columnas de procedimientos (1 principal + 29 secundarios)
MIN_CASOS_GRD = 10      # mínimo de casos que debe tener un GRD para entrar al modelo principal
MIN_FRECUENCIA_CODIGO = 3  # un código CIE debe aparecer >= 3 veces en train para ser una columna

# Nombres "limpios" de las columnas, ej: Diag01, Diag02, ..., Proced01, ...
COLS_DIAG = [f"Diag{i:02d}" for i in range(1, N_DIAG + 1)]     # f-string: inserta i con 2 dígitos
COLS_PROC = [f"Proced{i:02d}" for i in range(1, N_PROC + 1)]

# Nombres de las Categorías Diagnósticas Mayores (CDM) = 2 primeros dígitos del GRD
NOMBRES_CDM = {
    "01": "Sistema nervioso", "02": "Ojo", "03": "Oído, nariz, boca y garganta",
    "04": "Sistema respiratorio", "05": "Sistema circulatorio", "06": "Sistema digestivo",
    "07": "Hepatobiliar y páncreas", "08": "Musculoesquelético", "09": "Piel y mama",
    "10": "Endocrino y metabólico", "11": "Riñón y vías urinarias",
    "12": "Aparato reproductor masculino", "13": "Aparato reproductor femenino",
    "14": "Embarazo, parto y puerperio", "15": "Recién nacidos (neonatos)",
    "16": "Sangre e inmunidad", "17": "Neoplasias mieloproliferativas",
    "18": "Enfermedades infecciosas", "19": "Salud mental", "20": "Alcohol y drogas",
    "21": "Lesiones y envenenamientos", "22": "Quemaduras", "23": "Otros contactos con salud",
    "24": "VIH", "25": "Politraumatismos",
}

# Nombres de los niveles de severidad (último dígito del código GRD)
NOMBRES_SEVERIDAD = {"1": "Menor", "2": "Moderada", "3": "Mayor"}


def fijar_semillas(semilla: int = SEMILLA) -> None:
    """Fija TODAS las semillas aleatorias para que los resultados sean reproducibles.

    Reproducible = si otra persona corre el código, obtiene los mismos números.
    """
    random.seed(semilla)        # semilla del módulo random de Python
    np.random.seed(semilla)     # semilla de numpy
    os.environ["PYTHONHASHSEED"] = str(semilla)  # semilla del "hash" interno de Python
    try:                         # "try" intenta algo; si falla, salta al "except" sin romper
        import tensorflow as tf  # solo si tensorflow está instalado
        tf.random.set_seed(semilla)  # semilla de tensorflow (pesos iniciales de la red)
    except ImportError:          # si tensorflow no está, no pasa nada
        pass


# =============================================================================
# 4. LECTURA Y LIMPIEZA DEL DATASET
# =============================================================================
def extraer_codigo(texto: str):
    """Recibe un texto tipo 'A41.8 - Otras septicemias' y devuelve solo 'A41.8'.

    Si la celda está vacía o vale '-', devuelve None (= dato faltante).
    """
    if texto is None:                 # si no hay nada...
        return None                   # ...devolvemos "nada"
    texto = str(texto).strip()        # str() lo convierte a texto; strip() quita espacios al borde
    if texto in ("", "-"):            # en este dataset el faltante se escribe como "-"
        return None
    return texto.split(" - ")[0].strip()  # partimos por " - " y nos quedamos con la 1ª parte


def cargar_dataset(ruta: str = ARCHIVO_DATASET) -> pd.DataFrame:
    """Lee el CSV original y devuelve una tabla limpia con columnas fáciles de usar.

    Columnas resultantes:
      Diag01..Diag35   -> códigos CIE-10 de diagnósticos (texto o NaN)
      Proced01..Proced30 -> códigos CIE-9-CM de procedimientos (texto o NaN)
      Edad (entero), Sexo ('Mujer'/'Hombre')
      GRD (código de 6 dígitos), GRD_desc (descripción)
      CDM (2 primeros dígitos), Tipo_GRD (3er dígito), Severidad (último dígito)
    """
    # sep=";"  -> el archivo usa punto y coma como separador
    # dtype=str -> leemos todo como texto (después convertimos lo numérico)
    # keep_default_na=False -> no convertir automáticamente textos a NaN
    crudo = pd.read_csv(ruta, sep=";", dtype=str, keep_default_na=False, encoding="utf-8")

    # Creamos una tabla nueva vacía con el mismo número de filas
    df = pd.DataFrame(index=crudo.index)

    # Las primeras 35 columnas son diagnósticos -> extraemos solo el código
    for i, col in enumerate(COLS_DIAG):          # enumerate da (posición, valor)
        df[col] = crudo.iloc[:, i].map(extraer_codigo)  # iloc[:, i] = columna número i
    # Las siguientes 30 columnas son procedimientos
    for j, col in enumerate(COLS_PROC):
        df[col] = crudo.iloc[:, N_DIAG + j].map(extraer_codigo)

    # Edad: la convertimos a número; errors="coerce" pone NaN si algo no es número
    df["Edad"] = pd.to_numeric(crudo["Edad en años"], errors="coerce")
    df["Sexo"] = crudo["Sexo (Desc)"].str.strip()           # quitamos espacios
    df["GRD"] = crudo["GRD"].map(extraer_codigo)             # '184103'
    df["GRD_desc"] = crudo["GRD"].str.split(" - ", n=1).str[1].str.strip()  # descripción

    # Descomponemos el código GRD (estructura IR-GRD):  CC T BB S
    #   CC = Categoría Diagnóstica Mayor (CDM), T = tipo (1 quirúrgico, 4 médico, 5/6/7 otros)
    #   BB = número del GRD base,               S = severidad (1 menor, 2 moderada, 3 mayor)
    df["CDM"] = df["GRD"].str[:2]        # [:2] = los 2 primeros caracteres
    df["Tipo_GRD"] = df["GRD"].str[2]    # [2]  = el tercer carácter (se cuenta desde 0)
    df["GRD_base"] = df["GRD"].str[:5]   # GRD sin la severidad
    df["Severidad"] = df["GRD"].str[-1]  # [-1] = el último carácter
    # "Médico" vs "Quirúrgico": la descripción empieza con 'PH' (procedimiento) o 'MH' (médico)
    df["Clase_GRD"] = np.where(df["GRD_desc"].str.startswith("PH"), "Quirúrgico", "Médico")
    return df


def contar_codigos(df: pd.DataFrame) -> pd.DataFrame:
    """Agrega columnas con el número de diagnósticos y procedimientos por paciente."""
    df = df.copy()                                    # copia para no modificar el original
    df["n_diag"] = df[COLS_DIAG].notna().sum(axis=1)  # notna()=True si NO falta; sum(axis=1)=por fila
    df["n_proc"] = df[COLS_PROC].notna().sum(axis=1)
    return df


# =============================================================================
# 5. CONSTRUCCIÓN DE VARIABLES (FEATURE ENGINEERING)
# =============================================================================
def fila_a_tokens(fila: pd.Series) -> str:
    """Convierte un paciente (una fila) en una "frase" de tokens (palabras clave).

    Es la idea de "bolsa de palabras" (bag-of-words) de procesamiento de texto,
    aplicada a códigos clínicos. Para cada paciente generamos:
      DP_<cod>  -> el diagnóstico PRINCIPAL (Diag01). Define la CDM del GRD.
      D_<cod>   -> cada diagnóstico (principal o secundario). Indica comorbilidades.
      DC_<cat>  -> la CATEGORÍA de 3 caracteres del diagnóstico (ej: A41.8 -> A41).
                   Ayuda a generalizar cuando un código exacto es raro.
      PP_<cod>  -> el procedimiento PRINCIPAL (Proced01). Decide si es GRD quirúrgico.
      P_<cod>   -> cada procedimiento realizado.
    Ejemplo de salida: "DP_A41.8 D_A41.8 DC_A41 D_N10 DC_N10 PP_86.28 P_86.28"
    """
    tokens = []                                   # lista vacía donde iremos agregando tokens
    principal = fila["Diag01"]
    if isinstance(principal, str):                # isinstance comprueba que sea texto (no NaN)
        tokens.append("DP_" + principal)
    for col in COLS_DIAG:                         # recorremos los 35 diagnósticos
        cod = fila[col]
        if isinstance(cod, str):
            tokens.append("D_" + cod)
            tokens.append("DC_" + cod.split(".")[0])   # parte antes del punto = categoría
    proc_principal = fila["Proced01"]
    if isinstance(proc_principal, str):
        tokens.append("PP_" + proc_principal)
    for col in COLS_PROC:                         # recorremos los 30 procedimientos
        cod = fila[col]
        if isinstance(cod, str):
            tokens.append("P_" + cod)
    return " ".join(sorted(set(tokens)))          # set() quita repetidos; join los une con espacios


class ConstructorVariables:
    """Transforma la tabla de pacientes en una matriz numérica X para los modelos.

    Una "clase" en programación es un molde para crear objetos que guardan datos
    (atributos) y saben hacer cosas (métodos). Aquí el objeto "aprende" el
    vocabulario de códigos SOLO con los datos de entrenamiento (fit) y luego lo
    aplica a cualquier conjunto (transform). Así evitamos "fuga de información"
    (data leakage): el modelo no debe ver nada del conjunto de prueba al entrenar.
    """

    def __init__(self, min_frecuencia: int = MIN_FRECUENCIA_CODIGO):
        # __init__ se ejecuta al crear el objeto. "self" es el propio objeto.
        self.min_frecuencia = min_frecuencia
        # CountVectorizer: convierte cada "frase de tokens" en una fila de 0/1.
        #  tokenizer=str.split -> separa por espacios
        #  lowercase=False     -> no pasar a minúsculas (A41 ≠ a41)
        #  binary=True         -> 1 si el código está, 0 si no (no cuenta repeticiones)
        #  min_df              -> ignora códigos que aparecen en menos de min_df pacientes
        #  token_pattern=None  -> desactiva el patrón por defecto (usamos nuestro tokenizer)
        self.vectorizador = CountVectorizer(
            tokenizer=str.split, lowercase=False, binary=True,
            min_df=min_frecuencia, token_pattern=None,
        )
        self.edad_media = None   # se calcularán en fit()
        self.edad_desv = None

    def _tabla_numerica(self, df: pd.DataFrame) -> np.ndarray:
        """Variables numéricas: edad (estandarizada), sexo, n° diagnósticos, n° procedimientos."""
        edad_std = (df["Edad"].to_numpy() - self.edad_media) / self.edad_desv  # z-score
        sexo = (df["Sexo"] == "Mujer").astype(float).to_numpy()   # Mujer=1, Hombre=0
        n_diag = df[COLS_DIAG].notna().sum(axis=1).to_numpy() / N_DIAG  # escalado a [0,1]
        n_proc = df[COLS_PROC].notna().sum(axis=1).to_numpy() / N_PROC
        # Grupos etarios clínicamente relevantes (neonato, pediátrico, adulto, adulto mayor)
        edad = df["Edad"].to_numpy()
        neonato = (edad == 0).astype(float)
        pediatrico = ((edad >= 1) & (edad < 15)).astype(float)
        mayor = (edad >= 65).astype(float)
        # np.column_stack pone los vectores uno al lado del otro como columnas
        return np.column_stack([edad_std, sexo, n_diag, n_proc, neonato, pediatrico, mayor])

    NOMBRES_NUMERICAS = ["edad_std", "sexo_mujer", "n_diag", "n_proc",
                         "es_neonato", "es_pediatrico", "es_adulto_mayor"]

    def fit(self, df: pd.DataFrame):
        """Aprende el vocabulario de códigos y la media/desviación de la edad (solo con TRAIN)."""
        tokens = df.apply(fila_a_tokens, axis=1)   # apply(..., axis=1) aplica la función a cada fila
        self.vectorizador.fit(tokens)
        self.edad_media = df["Edad"].mean()
        self.edad_desv = df["Edad"].std()
        return self                                # devolver self permite encadenar: .fit(...).transform(...)

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Convierte pacientes en la matriz X (filas = pacientes, columnas = variables)."""
        tokens = df.apply(fila_a_tokens, axis=1)
        X_codigos = self.vectorizador.transform(tokens).toarray().astype(np.float32)
        X_num = self._tabla_numerica(df).astype(np.float32)
        return np.hstack([X_codigos, X_num])      # hstack = pegar horizontalmente

    def nombres_variables(self):
        """Lista con el nombre de cada columna de X (útil para interpretar el modelo)."""
        return list(self.vectorizador.get_feature_names_out()) + self.NOMBRES_NUMERICAS


# =============================================================================
# 6. DIVISIÓN DE LOS DATOS (train / validación / test)
# =============================================================================
def dividir_estratificado(df: pd.DataFrame, columna_objetivo: str,
                          prop_val: float = 0.15, prop_test: float = 0.15,
                          semilla: int = SEMILLA):
    """Divide en 70% entrenamiento, 15% validación y 15% prueba, ESTRATIFICADO.

    Estratificado = cada conjunto mantiene la misma proporción de cada clase
    que el dataset completo (muy importante con clases desbalanceadas).
      - train      : para que el modelo aprenda los pesos/parámetros.
      - validación : para elegir hiperparámetros y comparar modelos.
      - test       : se usa UNA sola vez al final, para el resultado "honesto".
    """
    # Primer corte: separamos el test
    df_resto, df_test = train_test_split(
        df, test_size=prop_test, stratify=df[columna_objetivo], random_state=semilla)
    # Segundo corte: del resto separamos la validación.
    # prop_val / (1 - prop_test) = 0.15 / 0.85 para que sea 15% del total.
    df_train, df_val = train_test_split(
        df_resto, test_size=prop_val / (1 - prop_test),
        stratify=df_resto[columna_objetivo], random_state=semilla)
    return df_train, df_val, df_test


# =============================================================================
# 7. MÉTRICAS
# =============================================================================
def calcular_metricas(y_real, y_pred, y_prob=None, clases=None, nombre="modelo") -> dict:
    """Calcula todas las métricas de clasificación en un diccionario.

    y_real : etiquetas verdaderas (enteros 0..K-1)
    y_pred : etiquetas predichas por el modelo
    y_prob : matriz de probabilidades (n_pacientes x K). Necesaria para AUC, log-loss, top-k.
    """
    m = {"modelo": nombre}
    m["accuracy"] = accuracy_score(y_real, y_pred)
    m["balanced_accuracy"] = balanced_accuracy_score(y_real, y_pred)
    # average="macro": calcula la métrica por clase y PROMEDIA sin ponderar
    #   -> cada clase vale lo mismo (las clases pequeñas importan igual que las grandes).
    # average="weighted": promedio ponderado por el número de casos de cada clase.
    # zero_division=0 -> si una clase nunca fue predicha, su precisión se toma como 0.
    m["precision_macro"] = precision_score(y_real, y_pred, average="macro", zero_division=0)
    m["recall_macro"] = recall_score(y_real, y_pred, average="macro", zero_division=0)
    m["f1_macro"] = f1_score(y_real, y_pred, average="macro", zero_division=0)
    m["f1_weighted"] = f1_score(y_real, y_pred, average="weighted", zero_division=0)
    if y_prob is not None:
        etiquetas = np.arange(y_prob.shape[1]) if clases is None else clases
        y_prob_seguro = np.clip(y_prob, 1e-12, 1)                 # evita log(0)
        y_prob_seguro = y_prob_seguro / y_prob_seguro.sum(axis=1, keepdims=True)
        m["log_loss"] = log_loss(y_real, y_prob_seguro, labels=etiquetas)
        if y_prob.shape[1] > 3:  # top-3 solo tiene sentido con muchas clases
            m["top3_accuracy"] = top_k_accuracy_score(y_real, y_prob, k=3, labels=etiquetas)
        try:
            # AUC "one-vs-rest" macro: una curva ROC por clase (esa clase vs todas las demás)
            presentes = np.unique(y_real)
            if len(presentes) == y_prob.shape[1]:
                m["roc_auc_ovr_macro"] = roc_auc_score(
                    y_real, y_prob, multi_class="ovr", average="macro", labels=etiquetas)
            else:  # si en el conjunto faltan clases, calculamos sobre las presentes
                Y = label_binarize(y_real, classes=etiquetas)
                aucs = [roc_auc_score(Y[:, k], y_prob[:, k]) for k in presentes]
                m["roc_auc_ovr_macro"] = float(np.mean(aucs))
        except ValueError:
            m["roc_auc_ovr_macro"] = np.nan
    return m


# =============================================================================
# 8. GRÁFICOS REUTILIZABLES
# =============================================================================
COLOR_PRINCIPAL = "#1f5fa8"    # azul
COLOR_SECUNDARIO = "#e07b39"   # naranjo
sns.set_theme(style="whitegrid", context="notebook")  # estilo general de los gráficos


def guardar_figura(fig, nombre: str) -> str:
    """Guarda una figura en resultados/figuras/<nombre>.png con buena resolución."""
    ruta = os.path.join(CARPETA_FIGURAS, nombre + ".png")
    fig.savefig(ruta, dpi=200, bbox_inches="tight")  # dpi=resolución; bbox ajusta márgenes
    return ruta


def graficar_matriz_confusion(y_real, y_pred, etiquetas, titulo, nombre_archivo,
                              normalizar=True):
    """Dibuja la matriz de confusión: filas = clase REAL, columnas = clase PREDICHA.

    La diagonal son los aciertos. Fuera de la diagonal, los errores.
    Con normalizar=True cada fila suma 1 -> la diagonal es el RECALL de cada clase.
    """
    cm = confusion_matrix(y_real, y_pred, labels=range(len(etiquetas)))
    fig, ax = plt.subplots(figsize=(1.0 + 0.9 * len(etiquetas), 0.8 + 0.8 * len(etiquetas)))
    if normalizar:
        cm_norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
        # anotamos "proporción (conteo)" en cada celda
        anot = np.array([[f"{cm_norm[i, j]:.2f}\n({cm[i, j]})" for j in range(cm.shape[1])]
                         for i in range(cm.shape[0])])
        sns.heatmap(cm_norm, annot=anot, fmt="", cmap="Blues", vmin=0, vmax=1,
                    xticklabels=etiquetas, yticklabels=etiquetas, ax=ax, cbar=True)
    else:
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=etiquetas, yticklabels=etiquetas, ax=ax)
    ax.set_xlabel("Clase predicha")
    ax.set_ylabel("Clase real")
    ax.set_title(titulo)
    guardar_figura(fig, nombre_archivo)
    return fig


def graficar_roc_pr(y_real, y_prob, etiquetas, titulo, nombre_archivo):
    """Curvas ROC y Precision-Recall, una por clase (estrategia one-vs-rest).

    ROC: eje X = tasa de falsos positivos (FPR), eje Y = tasa de verdaderos positivos (TPR).
         Cuanto más se acerque la curva a la esquina superior izquierda, mejor.
         La diagonal punteada es un modelo "al azar" (AUC = 0.5).
    PR : eje X = recall, eje Y = precisión. Más informativa con clases desbalanceadas.
         La línea base es la proporción de la clase (un modelo "sin habilidad").
    """
    Y = label_binarize(y_real, classes=range(len(etiquetas)))   # matriz one-hot de la verdad
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    colores = sns.color_palette("deep", len(etiquetas))
    for k, nombre in enumerate(etiquetas):
        fpr, tpr, _ = roc_curve(Y[:, k], y_prob[:, k])
        axes[0].plot(fpr, tpr, color=colores[k], lw=2,
                     label=f"{nombre} (AUC={auc(fpr, tpr):.3f})")
        prec, rec, _ = precision_recall_curve(Y[:, k], y_prob[:, k])
        axes[1].plot(rec, prec, color=colores[k], lw=2,
                     label=f"{nombre} (AP={auc(rec, prec):.3f})")
        axes[1].axhline(Y[:, k].mean(), color=colores[k], ls=":", lw=1)  # línea base
    axes[0].plot([0, 1], [0, 1], "k--", lw=1, label="Azar (AUC=0.5)")
    axes[0].set_xlabel("Tasa de falsos positivos (FPR)")
    axes[0].set_ylabel("Tasa de verdaderos positivos (TPR = Recall)")
    axes[0].set_title("Curva ROC (one-vs-rest)")
    axes[0].legend(loc="lower right", fontsize=9)
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precisión")
    axes[1].set_title("Curva Precisión-Recall (punteado = línea base)")
    axes[1].legend(loc="lower left", fontsize=9)
    fig.suptitle(titulo)
    fig.tight_layout()
    guardar_figura(fig, nombre_archivo)
    return fig


def guardar_json(objeto, nombre_archivo: str) -> None:
    """Guarda un diccionario como archivo .json legible (útil para registrar resultados)."""
    with open(os.path.join(CARPETA_TABLAS, nombre_archivo), "w", encoding="utf-8") as f:
        json.dump(objeto, f, ensure_ascii=False, indent=2, default=float)


# =============================================================================
# 9. LIMPIEZA, PARTICIÓN COMÚN Y CACHÉ DE DATOS
# =============================================================================
EDAD_MAXIMA_PLAUSIBLE = 105   # edades mayores se consideran error de digitación (outlier imposible)


def limpiar_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Aplica las correcciones decididas en el análisis exploratorio (script 01).

    1) Edades > 105 años: se consideran errores -> se reemplazan por la mediana de su CDM.
    2) Se agregan los conteos n_diag y n_proc.
    (Los procedimientos repetidos dentro de un paciente NO son error: p.ej. varias
     sesiones de hemodiálisis. La representación binaria 0/1 los cuenta una sola vez.)
    """
    df = contar_codigos(df)
    sospechosas = df["Edad"] > EDAD_MAXIMA_PLAUSIBLE          # True/False por fila
    medianas = df.groupby("CDM")["Edad"].transform("median")  # mediana de edad de su CDM
    df.loc[sospechosas, "Edad"] = medianas[sospechosas]       # loc[filas, columna] = valor
    return df


def clave_estratificacion(df: pd.DataFrame) -> pd.Series:
    """Clave para estratificar: el GRD si tiene >= MIN_CASOS_GRD casos; si no, 'RARO_<sev>'.

    No se puede estratificar una clase con 1 solo caso (no se puede repartir en 3 conjuntos),
    por eso agrupamos los GRD raros según su severidad.
    """
    conteo = df["GRD"].map(df["GRD"].value_counts())          # cuántos casos tiene el GRD de cada fila
    return np.where(conteo >= MIN_CASOS_GRD, df["GRD"], "RARO_" + df["Severidad"])


def obtener_datos(forzar: bool = False) -> dict:
    """Devuelve TODO lo necesario para entrenar, calculándolo una vez y guardándolo (caché).

    Retorna un diccionario con:
      df_train, df_val, df_test : tablas de pacientes de cada conjunto
      X_train, X_val, X_test    : matrices de variables (formato disperso CSR)
      nombres_variables         : nombre de cada columna de X
      grd_clases                : lista de los GRD de la Tarea A (>= 10 casos)
      yA_*, mA_*                : etiqueta GRD (entero) y máscara de filas válidas para Tarea A
      yB_*                      : etiqueta de severidad (0=Menor, 1=Moderada, 2=Mayor) Tarea B
    """
    import joblib                      # joblib guarda/carga objetos Python en disco rápidamente
    from scipy import sparse           # matrices dispersas: guardan solo los valores distintos de 0
    ruta_cache = os.path.join(CARPETA_MODELOS, "datos_preparados.joblib")
    if os.path.exists(ruta_cache) and not forzar:   # si ya existe, la cargamos y listo
        return joblib.load(ruta_cache)

    df = limpiar_dataset(cargar_dataset())
    df["clave_estrato"] = clave_estratificacion(df)
    df_train, df_val, df_test = dividir_estratificado(df, "clave_estrato")

    constructor = ConstructorVariables().fit(df_train)       # aprende SOLO con train
    datos = {"constructor": constructor,
             "nombres_variables": constructor.nombres_variables(),
             "df_train": df_train, "df_val": df_val, "df_test": df_test}
    for nombre, parte in [("train", df_train), ("val", df_val), ("test", df_test)]:
        datos[f"X_{nombre}"] = sparse.csr_matrix(constructor.transform(parte))

    # ---- Tarea A: GRD completo (solo GRD con >= MIN_CASOS_GRD casos) ----
    conteo = df["GRD"].value_counts()
    grd_clases = sorted(conteo[conteo >= MIN_CASOS_GRD].index)   # lista ordenada de GRD válidos
    indice = {g: k for k, g in enumerate(grd_clases)}            # diccionario GRD -> número 0..K-1
    datos["grd_clases"] = grd_clases
    for nombre, parte in [("train", df_train), ("val", df_val), ("test", df_test)]:
        mascara = parte["GRD"].isin(indice).to_numpy()           # True si el GRD está en la lista
        datos[f"mA_{nombre}"] = mascara
        datos[f"yA_{nombre}"] = parte["GRD"][mascara].map(indice).to_numpy()
        # ---- Tarea B: severidad '1','2','3' -> 0,1,2 ----
        datos[f"yB_{nombre}"] = parte["Severidad"].astype(int).to_numpy() - 1
    joblib.dump(datos, ruta_cache)
    return datos


def cargar_precios_grd() -> pd.Series:
    """Precio FONASA 2016 (en pesos chilenos) de cada GRD, indexado por código de 6 dígitos."""
    ir = pd.read_excel(os.path.join(CARPETA_DATOS, "IR-GRD V3.1 CON PRECIOS FONASA 2016.xlsx"),
                       dtype={"IR-GRD CÓDIGO": str})
    ir["GRD"] = ir["IR-GRD CÓDIGO"].str.zfill(6)       # zfill(6) rellena con ceros a la izquierda
    return ir.set_index("GRD")["Precio FONASA 2016"]
