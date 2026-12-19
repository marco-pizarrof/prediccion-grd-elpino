# Predicción del GRD (Grupo Relacionado por el Diagnóstico) — Hospital El Pino

**Proyecto 1 — MSI608 Tópicos de Especialidad en Ciencia de Datos (UNAB, 2026)**

Modelos de aprendizaje automático (machine learning clásico y deep learning) que, a partir de los **diagnósticos (CIE-10)**, **procedimientos (CIE-9-CM)**, **edad** y **sexo** de un egreso hospitalario, predicen:

- **Tarea A (principal):** el **GRD completo** (código IR-GRD v3.1 de 6 dígitos, 229 clases).
- **Tarea B (complementaria):** el **nivel de severidad** del GRD (Menor / Moderada / Mayor).

El objetivo práctico es un **asistente para codificadores clínicos**: sugerir los GRD más probables y alertar posibles errores de codificación, que afectan el financiamiento del hospital (FONASA paga por GRD).

---

## Tabla de contenidos

1. [Resultados principales](#1-resultados-principales)
2. [Estructura del repositorio](#2-estructura-del-repositorio)
3. [Instalación rápida (Mac)](#3-instalación-rápida-mac)
4. [Cómo ejecutar](#4-cómo-ejecutar)
5. [Datos](#5-datos)
6. [Metodología](#6-metodología)
7. [Archivos generados](#7-archivos-generados)
8. [Entregables del curso](#8-entregables-del-curso)
9. [Limitaciones y trabajo futuro](#9-limitaciones-y-trabajo-futuro)
10. [Referencias](#10-referencias)

---

## 1. Resultados principales

<!-- RESULTADOS -->
Resultados en el **conjunto de prueba** (15%, 2.185 egresos nunca usados para entrenar ni para elegir hiperparámetros). El modelo final de cada tarea se eligió por F1-macro en **validación**.

**Tarea A — GRD completo (229 clases)**

| Modelo | Accuracy | Balanced acc. | F1-macro [IC 95%] | Top-3 | ROC-AUC |
|---|---|---|---|---|---|
| Dummy (clase mayoritaria) | 0,060 | 0,004 | 0,001 | – | – |
| Regresión Logística | 0,742 | 0,551 | 0,541 [0,50–0,56] | 0,901 | 0,989 |
| Random Forest | 0,682 | 0,542 | 0,492 [0,45–0,50] | 0,890 | 0,990 |
| **Red neuronal MLP (modelo final)** | **0,832** | **0,652** | **0,654 [0,62–0,68]** | **0,948** | **0,996** |

**Tarea B — Severidad (3 clases)**

| Modelo | Accuracy | Balanced acc. | F1-macro [IC 95%] | ROC-AUC |
|---|---|---|---|---|
| Dummy | 0,503 | 0,333 | 0,223 | – |
| **Regresión Logística (modelo final)** | **0,926** | **0,910** | **0,916 [0,90–0,93]** | **0,983** |
| Gradient Boosting | 0,919 | 0,900 | 0,908 | 0,978 |
| Red neuronal MLP | 0,922 | 0,907 | 0,912 | 0,978 |
| Random Forest | 0,865 | 0,825 | 0,840 | 0,962 |

Hallazgos clave:
- **Tarea A:** la MLP (2 capas ocultas de 256 neuronas, dropout 0,2, Adam lr=1e-4) supera a todos los modelos clásicos con intervalos de confianza que no se traslapan. El GRD correcto está entre las 3 sugerencias en el 94,8% de los casos.
- **Tarea B:** la regresión logística, la MLP y el Gradient Boosting rinden prácticamente igual. Se elige la regresión logística por ser la más simple e interpretable.
- **Errores (Tarea A):** 7,3% de los egresos fallan solo en la severidad, 4,4% en el GRD base y 5,1% en la categoría diagnóstica mayor (CDM). El F1 cae en GRD con ≤15 ejemplos de entrenamiento (0,50) frente a 0,88 en GRD con más de 60.
- **Desbalance:** ponderar las clases (`class_weight`) fue mejor que el re-muestreo; el undersampling empeoró el resultado.
- **Impacto económico (precios FONASA 2016):** la diferencia neta de facturación es −2,2%, con 11,1% de error absoluto. Por eso el modelo debe usarse como asistente del codificador, con revisión humana.
<!-- /RESULTADOS -->

---

## 2. Estructura del repositorio

```
prediccion-grd-elpino/
├── README.md                     ← este archivo
├── requirements.txt              ← librerías y versiones exactas
├── .gitignore                    ← qué NO subir a GitHub (.venv, temporales)
│
├── data/                         ← DATOS DE ENTRADA
│   ├── dataset_elpino.csv            14.561 egresos, 68 columnas (separador ;)
│   ├── CIE-10.xlsx                   catálogo de diagnósticos (verificar correctitud)
│   ├── CIE-9.xlsx                    catálogo de procedimientos
│   ├── IR-GRD V3.1 CON PRECIOS FONASA 2016.xlsx   GRD, pesos y precios
│   ├── Tablas maestras bases GRD.xlsx              tablas auxiliares
│   └── analisis_base.ipynb           notebook base entregado por el profesor
│
├── src/                          ← CÓDIGO FUENTE (comentado línea por línea)
│   ├── utilidades.py                 funciones compartidas: carga, limpieza, variables, métricas, gráficos
│   ├── 01_analisis_exploratorio.py   EDA: completitud, correctitud, outliers, estadísticas, gráficos
│   ├── 02_modelos_clasicos.py        Dummy, Regresión Logística, Random Forest, Gradient Boosting + desbalance
│   ├── 03_red_neuronal.py            Deep learning (Keras): MLP, optimizadores, class weights, embeddings, LSTM
│   ├── 04_evaluacion_final.py        comparación en test, matrices de confusión, ROC/PR, errores, costo, explicabilidad
│   ├── 05_figuras_paper.py           figuras en inglés y tamaño IEEE para el paper (informe/figuras)
│   ├── predecir.py                   usar el modelo final con un paciente nuevo
│   └── generar_notebooks.py          convierte los .py en notebooks .ipynb
│
├── notebooks/                    ← los mismos scripts en formato Jupyter (.ipynb)
│
├── resultados/
│   ├── figuras/                      todos los gráficos (.png) — eda_*, ml_*, nn_*, final_*
│   ├── tablas/                       todas las tablas (.csv) — se abren con Excel
│   └── log_0X.txt                    salida en texto de cada script
│
├── modelos/                      ← modelos entrenados (.joblib de scikit-learn, .keras de TensorFlow)
│                                     (los Random Forest pesan 200–950 MB: no se suben a GitHub;
│                                      se regeneran con 02_modelos_clasicos.py)
│
├── informe/                      ← PAPER (inglés, formato IEEE, 6 páginas doble columna)
│   ├── paper_GRD_IEEE_Access.tex     para la plantilla IEEE Access de Overleaf
│   ├── paper_GRD_IEEEtran.tex        versión IEEE estándar (compila en cualquier Overleaf)
│   ├── referencias.bib               bibliografía
│   ├── contenido_paper.tex           cuerpo del paper (lo usan ambas versiones)
│   └── figuras/                      figuras usadas en el paper
│
├── presentacion/                 ← presentación de avance (plantilla MSI608) y el script que la genera
```

---

## 3. Instalación rápida (Mac)

> Estos pasos crean un entorno virtual con todas las dependencias. La carpeta `.venv` no se sube al repositorio (ver `.gitignore`); cada persona la crea en su computador.

```bash
# 1. Python 3.12 (TensorFlow aún no soporta bien las versiones más nuevas)
brew install python@3.12 git

# 2. Entrar a la carpeta del proyecto (comillas por los espacios en la ruta)
cd "/ruta/a/prediccion-grd-elpino"

# 3. Crear y activar el entorno virtual
python3.12 -m venv .venv
source .venv/bin/activate          # aparecerá (.venv) al inicio de la línea

# 4. Instalar librerías
pip install --upgrade pip
pip install -r requirements.txt

# 5. Verificar
python -c "import tensorflow, sklearn, pandas; print('OK')"
```

Probado con: macOS (Apple M1 Pro), Python 3.12.9, TensorFlow 2.22, scikit-learn 1.10, imbalanced-learn 0.14, pandas 3.1.

---

## 4. Cómo ejecutar

Con el entorno activado, desde la carpeta `prediccion-grd-elpino`, **en este orden**:

| # | Comando | Qué hace | Tiempo (M1) | Genera |
|---|---|---|---|---|
| 1 | `python src/01_analisis_exploratorio.py` | Análisis exploratorio de datos | ~30 s | `figuras/eda_*`, `tablas/eda_*` |
| 2 | `python src/02_modelos_clasicos.py` | Entrena y compara modelos clásicos y técnicas de desbalance | 15–30 min | `figuras/ml_*`, `tablas/ml_*`, `modelos/*.joblib` |
| 3 | `python src/03_red_neuronal.py` | Entrena y compara redes neuronales | 20–40 min | `figuras/nn_*`, `tablas/nn_*`, `modelos/*.keras` |
| 4 | `python src/04_evaluacion_final.py` | Evalúa en test, elige el modelo final y genera los gráficos del paper | ~2 min | `figuras/final_*`, `tablas/final_*` |
| 5 | `python src/05_figuras_paper.py` | Figuras del paper (inglés) | ~20 s | `informe/figuras/fig*.png` |
| 6 | `python src/predecir.py` | Predice el GRD de pacientes de ejemplo | ~10 s | salida en pantalla |

- La **primera** ejecución crea `modelos/datos_preparados.joblib` (caché con la partición train/val/test y la matriz de variables). Los scripts siguientes la reutilizan, por eso todos usan **exactamente la misma partición**.
- Si los modelos ya están en `modelos/`, puedes saltar directo al paso 4 o 5.
- Todo usa la semilla aleatoria `42` → resultados reproducibles (las redes neuronales pueden variar en el tercer decimal según CPU/versión).

---

## 5. Datos

`data/dataset_elpino.csv` — egresos hospitalarios anonimizados del Hospital El Pino (sin nombres ni RUT).

| Columnas | Contenido | Tipo |
|---|---|---|
| `Diag 01 Principal` … `Diag 35 Secundario` | Código CIE-10 + descripción ("-" = vacío) | Categórica nominal |
| `Proced 01 Principal` … `Proced 30 Secundario` | Código CIE-9-CM + descripción | Categórica nominal |
| `Edad en años` | 0–121 | Numérica discreta |
| `Sexo (Desc)` | Mujer / Hombre | Categórica binaria |
| `GRD` | Código IR-GRD de 6 dígitos + descripción | **Objetivo** (categórica nominal) |

Estructura del código GRD `CC T BB S`: `CC` = Categoría Diagnóstica Mayor (CDM), `T` = tipo, `BB` = GRD base, `S` = **severidad** (1 menor, 2 moderada, 3 mayor).

Hallazgos del análisis exploratorio (detalle en `resultados/tablas/eda_*.csv`):

- **Completitud:** diagnóstico principal, procedimiento principal, edad, sexo y GRD están 100% completos. Los vacíos en las columnas secundarias son **estructurales** (un paciente no tiene 35 diagnósticos), no errores.
- **Correctitud:** 0 GRD y 0 procedimientos fuera de catálogo; 2 diagnósticos (U08.9, U09.9 — COVID) ausentes del catálogo CIE-10 2013 pero válidos; 1 edad imposible (121 años) corregida con la mediana de su CDM; 0 inconsistencias sexo–CDM; 144 filas duplicadas (perfiles clínicos frecuentes, se mantienen).
- **Outliers (regla IQR):** 2,4% en n° de diagnósticos y 8,1% en n° de procedimientos: pacientes complejos clínicamente válidos (se mantienen; indican severidad).
- **Desbalance:** 526 GRD con distribución de **cola larga** (el mayor tiene 813 casos; 76 tienen 1 caso). Los **229 GRD con ≥ 10 casos cubren el 92,4%** de los egresos → son las clases de la Tarea A. Severidad: 50% / 24% / 26%.

---

## 6. Metodología

**Representación (feature engineering)** — "bolsa de códigos" binaria (multi-hot), aprendida solo con el conjunto de entrenamiento (sin fuga de información):

| Grupo de variables | Ejemplo | Justificación (EDA) |
|---|---|---|
| `DP_` diagnóstico principal | `DP_O82.1` | Determina la CDM (acierto 95% con una regla simple) |
| `D_` todos los diagnósticos | `D_N17.9` | Los secundarios (comorbilidades CC/MCC) determinan la severidad |
| `DC_` categoría CIE-10 de 3 caracteres | `DC_N17` | Generaliza códigos raros |
| `PP_` procedimiento principal | `PP_74.1` | Separa GRD quirúrgicos de médicos |
| `P_` todos los procedimientos | `P_96.72` | Ventilación, diálisis, etc. cambian el GRD |
| Numéricas | edad (z-score), sexo, n° diag., n° proc., neonato, pediátrico, ≥ 65 | Requeridos por el agrupador GRD |

Se conservan los códigos que aparecen en ≥ 3 egresos de entrenamiento → **3.690 variables**.

**División de datos:** 70% entrenamiento / 15% validación / 15% prueba, **estratificada por GRD**. La validación se usa para elegir hiperparámetros y el modelo final; la prueba se usa una sola vez.

**Función de costo:** entropía cruzada categórica (con pesos de clase opcionales). **Métrica principal:** F1-macro (todas las clases pesan igual, adecuada para el desbalance). Además: accuracy, balanced accuracy, precision/recall macro, top-3 accuracy, ROC-AUC one-vs-rest, log-loss, intervalo de confianza bootstrap del F1, y **error en pesos chilenos** según el precio FONASA de cada GRD.

**Modelos comparados (búsqueda de hiperparámetros en validación):**

| Modelo | Hiperparámetros explorados |
|---|---|
| Dummy (línea base) | — |
| Regresión Logística multinomial | C ∈ {0.01, 0.1, 1, 10, 100} × class_weight ∈ {None, balanced} |
| Random Forest | n_estimators ∈ {100, 300} × min_samples_leaf ∈ {1, 2, 4} × class_weight |
| HistGradientBoosting (Tarea B) | learning_rate ∈ {0.05, 0.1, 0.2} × max_leaf_nodes ∈ {15, 31} × class_weight |
| Red neuronal MLP (Keras) | capas ∈ {1, 2, 3} × neuronas ∈ {128, 256, 512} × dropout ∈ {0.2, 0.5}; optimizador (Adam, RMSprop, SGD) y tasa de aprendizaje; class weights; BatchNorm; early stopping |
| Redes con embeddings | Embedding(64) + promedio, Embedding(64) + LSTM(64) |

**Técnicas de desbalance comparadas:** sin balanceo, class_weight, RandomOverSampler, RandomUnderSampler, SMOTE, SMOTE + Tomek links (aplicadas solo al entrenamiento).

---

## 7. Archivos generados

| Carpeta | Prefijo | Contenido |
|---|---|---|
| `resultados/figuras` | `eda_` | Completitud, outliers, edad, cola larga, top GRD, CDM/severidad, relaciones, códigos frecuentes |
| | `ml_` | Curva de C (regresión logística), grilla Random Forest, técnicas de balanceo |
| | `nn_` | Búsqueda de arquitectura, optimizadores, curvas de pérdida vs épocas |
| | `final_` | Comparación de modelos, matriz de confusión, ROC/PR, top-k, cola larga, explicabilidad |
| `resultados/tablas` | `eda_*.csv`, `ml_*.csv`, `nn_*.csv`, `final_*.csv` | Todas las cifras del informe |
| `modelos` | `mejor_<modelo>_tarea<A/B>` | Mejores modelos de cada familia; `modelo_final_metadatos.joblib` para `predecir.py` |

---

## 8. Entregables del curso

| Entregable | Dónde |
|---|---|
| Repositorio GitHub con modelo final entrenado y scripts para generarlo | Esta carpeta completa |
| Paper en inglés, formato IEEE Access, 6 páginas | `informe/` (subir a Overleaf; PDF desde Overleaf) |
| Código fuente comentado línea por línea | `src/` y `notebooks/` |
| Resultados reproducibles (figuras, tablas, logs) | `resultados/` |

Rúbrica → dónde se cumple: revisión bibliográfica (paper §II), análisis exploratorio (script 01 + paper §III-B), diseño del modelo (paper §III-C/D), desarrollo y evaluación (scripts 02–04 + paper §IV–VI), redacción (paper completo).

---

## 9. Limitaciones y trabajo futuro

- Los 297 GRD con < 10 casos (7,6% de los egresos) no se modelan → enfoque jerárquico (CDM → GRD base → severidad) o técnicas de long-tailed learning.
- Faltan variables que usa el agrupador oficial (tipo de alta, peso al nacer, días de estada).
- Datos de un solo hospital → validar en otros hospitales y años.
- Explorar Transformers sobre los códigos o sobre el texto clínico, calibración de probabilidades y explicaciones SHAP por paciente.

---

## 10. Referencias

Ver `informe/referencias.bib`. Principales: Fetter et al. (1980); Gartner et al. (2015); Islam et al. (2021); Liu et al. (2021); Wang et al. (2024); Chawla et al. (2002); Tomek (1976); Zhang et al. (2023); Grinsztajn et al. (2022); Géron (2022).
