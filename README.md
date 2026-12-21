# Predicción del GRD de egresos hospitalarios con Machine Learning — Hospital El Pino

**Proyecto 1 · MSI608 Tópicos de Especialidad en Ciencia de Datos · Universidad Andrés Bello · 2026**
**Autores:** Marco Pizarro, Antonio González, Diego Peña y Francisco Corvalán

Modelos de machine learning y deep learning que, a partir de los **diagnósticos (CIE-10)**, **procedimientos (CIE-9-CM)**, **edad** y **sexo** de un egreso hospitalario, sugieren su **GRD** (Grupo Relacionado por el Diagnóstico) y su **nivel de severidad**.

![Rendimiento de todos los modelos entrenados](resultados/figuras/resumen_modelos.png)

---

## Contenido

1. [La problemática](#1-la-problemática)
2. [La solución propuesta y su valor para el hospital](#2-la-solución-propuesta-y-su-valor-para-el-hospital)
3. [Conceptos clave](#3-conceptos-clave)
4. [Fuente de datos y variables](#4-fuente-de-datos-y-variables)
5. [Las dos tareas del proyecto: A y B](#5-las-dos-tareas-del-proyecto-a-y-b)
6. [Resultados en una mirada](#6-resultados-en-una-mirada)
7. [El proyecto según la rúbrica, paso a paso](#7-el-proyecto-según-la-rúbrica-paso-a-paso)
8. [Estructura del repositorio](#8-estructura-del-repositorio)
9. [Cómo ejecutar y reproducir los resultados](#9-cómo-ejecutar-y-reproducir-los-resultados)
10. [Referencias](#10-referencias)

---

## 1. La problemática

En Chile, **FONASA financia a los hospitales públicos según el GRD** de cada egreso (sistema IR-GRD v3.1). Cada GRD tiene un peso relativo y un precio: en la práctica, **el GRD determina cuánto dinero recibe el hospital por cada paciente atendido**.

El GRD no lo elige un médico. Lo calcula un software "agrupador" a partir de lo que registran los **codificadores clínicos**: el diagnóstico principal, hasta 34 diagnósticos secundarios, hasta 30 procedimientos, la edad y el sexo. Este proceso tiene tres problemas:

| Problema | Consecuencia para el hospital |
|---|---|
| **Codificación manual, lenta y especializada** | Retrasa el cierre de los egresos y, con ello, la facturación |
| **Errores de codificación** (un diagnóstico secundario omitido, un procedimiento mal registrado) | **Sub-codificar** reduce el ingreso del hospital; **sobre-codificar** expone a observaciones y auditorías de FONASA |
| **Complejidad del sistema** (526 GRD en este hospital, cada uno con 3 niveles de severidad) | Es difícil detectar a simple vista si el GRD resultante es coherente con el caso |

La **severidad** es crítica: dentro de un mismo GRD base, pasar de severidad menor a mayor cambia el precio de forma importante, y depende de que se registren las **complicaciones y comorbilidades** (diagnósticos secundarios). Es justamente lo que más fácilmente se omite.

## 2. La solución propuesta y su valor para el hospital

Entrenamos modelos que aprenden, a partir de **14.561 egresos históricos** del Hospital El Pino, la relación entre los códigos clínicos y el GRD final. Con eso se construye un **asistente para el codificador**, no un reemplazo:

| Uso del modelo | Qué mitiga | Respaldo en nuestros resultados |
|---|---|---|
| **Sugerir los 3 GRD más probables** al codificar un egreso | Tiempo de codificación y errores de selección | El GRD correcto está entre las 3 sugerencias en el **94,8%** de los casos |
| **Alertar inconsistencias**: si el GRD registrado no coincide con lo que predice el modelo con alta probabilidad, el caso pasa a revisión | Errores que llegan a facturación y a auditoría | Exactitud de **83,2%**; el modelo entrega una probabilidad que permite revisar solo los casos dudosos |
| **Detectar severidad sub-registrada** (un paciente con comorbilidades graves codificado como severidad menor) | Pérdida de ingresos por sub-codificación | Exactitud de **92,6%** en severidad; recall de 0,92 para severidad mayor |
| **Priorizar auditorías internas** en los casos con mayor diferencia de precio | Riesgo financiero | Cada egreso mal clasificado equivale en promedio a **CLP 940.680** de diferencia (precios FONASA 2016) |

**¿Por qué asistente y no automático?** Aunque el total facturado según el modelo difiere del real en solo −2,2%, el error absoluto suma 11,1% de la facturación, porque los errores hacia arriba y hacia abajo se compensan. Cada caso debe seguir validándolo una persona.

## 3. Conceptos clave

| Concepto | Qué significa (en simple) |
|---|---|
| **Egreso hospitalario** | El alta de un paciente hospitalizado. Cada fila del dataset es un egreso |
| **Codificador clínico** | Profesional que traduce la ficha clínica a códigos estandarizados (CIE-10 y CIE-9-CM) |
| **CIE-10** | Clasificación internacional de **diagnósticos** (enfermedades). Ejemplo: `A41.8` = otras septicemias |
| **CIE-9-CM** | Clasificación de **procedimientos** (cirugías, exámenes, terapias). Ejemplo: `74.1` = cesárea |
| **Diagnóstico principal** | La causa principal de la hospitalización (columna `Diag 01`) |
| **Diagnósticos secundarios** | Otras enfermedades del paciente: **comorbilidades** (ya existían, como la diabetes) y **complicaciones** (aparecieron durante la estadía) |
| **GRD** | Grupo Relacionado por el Diagnóstico: agrupa egresos clínicamente parecidos y que consumen recursos similares. Cada GRD tiene un **peso** y un **precio** |
| **IR-GRD v3.1** | La versión de GRD que usa FONASA en Chile |
| **Agrupador** | Software que calcula el GRD a partir de los códigos. Nuestro modelo **aprende a imitarlo** a partir de ejemplos |
| **CDM** | Categoría Diagnóstica Mayor: el sistema del cuerpo afectado (por ejemplo, 04 = respiratorio, 14 = embarazo y parto). Son los 2 primeros dígitos del GRD |
| **Severidad** | Último dígito del GRD: **1 = menor** (sin complicaciones), **2 = moderada** ("W/CC", con complicación), **3 = mayor** ("W/MCC", con complicación mayor) |
| **Clase** | Cada valor posible de la variable que se quiere predecir. Tarea A: 229 clases (GRD); Tarea B: 3 clases (severidad) |
| **Desbalance / cola larga** | Pocas clases tienen muchos casos y muchas clases tienen muy pocos. Un modelo ingenuo aprende solo las clases grandes |
| **Train / validación / test** | Datos para **aprender** (70%), para **elegir** el modelo y sus parámetros (15%) y para **medir** el resultado final una sola vez (15%) |
| **Hiperparámetro** | Configuración que se elige antes de entrenar (por ejemplo, número de capas o el parámetro C). Se elige probando opciones en validación |
| **Sobreajuste (overfitting)** | Cuando el modelo memoriza el entrenamiento y falla con datos nuevos |
| **Bolsa de códigos (multi-hot)** | Representar cada egreso como una fila de 0 y 1: una columna por código, que vale 1 si el código aparece |
| **Machine learning clásico vs deep learning** | El clásico usa modelos como la regresión logística o los árboles; el deep learning usa **redes neuronales** con capas ocultas (aquí, una MLP) |

## 4. Fuente de datos y variables

**Fuente:** `data/dataset_elpino.csv`, entregado por el curso. Son egresos hospitalarios **anonimizados** (sin nombres ni RUT) del **Hospital El Pino** (hospital público de la Región Metropolitana, Chile): **14.561 egresos × 68 columnas**. Usa `;` como separador y `-` para un campo vacío.

| Columna(s) | Qué contiene | Tipo de variable | Ejemplo real (fila 1) |
|---|---|---|---|
| `Diag 01 Principal (cod+des)` | Diagnóstico principal: código CIE-10 + descripción | Categórica nominal | `A41.8 - Otras septicemias especificadas` |
| `Diag 02 … Diag 35 Secundario (cod+des)` | Hasta 34 diagnósticos secundarios (comorbilidades y complicaciones) | Categórica nominal | `B37.6 - Endocarditis debida a candida` |
| `Proced 01 Principal (cod+des)` | Procedimiento principal: código CIE-9-CM + descripción | Categórica nominal | `86.28 - DESBRIDAMIENTO HERIDA,INFECCION O QUEMADURA NO ESCISIONAL` |
| `Proced 02 … Proced 30 Secundario (cod+des)` | Hasta 29 procedimientos secundarios | Categórica nominal | `34.91 - TORACOCENTESIS` |
| `Edad en años` | Edad del paciente al egreso (0 = recién nacido) | Numérica discreta | `40` |
| `Sexo (Desc)` | Hombre / Mujer | Categórica binaria | `Hombre` |
| `GRD` | **Variable objetivo**: código IR-GRD de 6 dígitos + descripción | Categórica nominal (la **clase**) | `184103 - MH SEPTICEMIA W/MCC` |

**Cómo se lee el código GRD** (`CC T BB S`), con el ejemplo `184103`:

| Parte | Dígitos | En el ejemplo | Significado |
|---|---|---|---|
| `CC` | 1–2 | `18` | CDM: enfermedades infecciosas |
| `T` | 3 | `4` | Tipo de GRD (1 = quirúrgico, 4 = médico, 5–7 = otros) |
| `BB` | 4–5 | `10` | GRD base: septicemia |
| `S` | 6 | `3` | Severidad mayor ("W/MCC") |

**Archivos de apoyo** (también en `data/`):
- `CIE-10.xlsx` y `CIE-9.xlsx`: catálogos oficiales, usados para verificar que los códigos existan (correctitud).
- `IR-GRD V3.1 CON PRECIOS FONASA 2016.xlsx`: el precio de cada GRD, usado para medir el error en pesos.
- `Tablas maestras bases GRD.xlsx`: tablas auxiliares del sistema GRD.

## 5. Las dos tareas del proyecto: A y B

| | **Tarea A — GRD completo** (principal) | **Tarea B — Severidad** (complementaria) |
|---|---|---|
| **Qué predice** | Los 6 dígitos del GRD, por ejemplo `184103` | Solo el último dígito: 1 menor, 2 moderada, 3 mayor |
| **N° de clases** | 229 (los GRD con ≥ 10 casos, que cubren el 92,4% de los egresos) | 3 |
| **Egresos usados** | 13.454 (los 297 GRD con < 10 casos no se pueden aprender ni evaluar bien) | Los 14.561 |
| **Dificultad** | Alta: muchas clases y **cola larga** (algunos GRD tienen solo 10 casos) | Menor: desbalance moderado (50% / 24% / 26%) |
| **Pregunta de negocio** | ¿Qué GRD le corresponde a este egreso? → **sugerir** y **detectar errores** de codificación | ¿Se registraron todas las complicaciones? → detectar **severidad sub-registrada**, que es donde más dinero se pierde |
| **Modelo elegido** | Red neuronal MLP | Regresión Logística |

**¿Por qué dos tareas?** La Tarea A es el objetivo completo. La Tarea B aísla la parte que más cambia el precio dentro de un GRD (la severidad), y permite evaluarla en **todos** los egresos, incluidos los de GRD raros.

## 6. Resultados en una mirada

Resultados en el **conjunto de prueba** (15% de los datos, 2.185 egresos nunca usados para entrenar ni para elegir modelos). El gráfico compara **todos los modelos con todas sus métricas**: cada fila es un modelo, cada columna una métrica, y el color más oscuro indica el mejor valor de esa columna. La primera columna (F1-macro en validación) es la que decide el modelo final.

![Gráfico de decisión: todos los modelos y todas las métricas](resultados/figuras/final_09_decision_modelos.png)

### 6.1 ¿Cómo leer cada métrica?

| Métrica | Pregunta que responde | Por qué importa aquí |
|---|---|---|
| **Accuracy** | ¿Qué % de egresos acertó? | Fácil de entender, pero **engaña con desbalance**: el Dummy acierta 50% de la severidad sin aprender nada |
| **Precision (macro)** | Cuando el modelo dice "GRD X", ¿cuántas veces es realmente X? (promedio por clase) | Baja precisión = muchas **falsas alarmas** para el codificador |
| **Recall (macro)** | De los egresos que realmente son "GRD X", ¿cuántos encontró? (promedio por clase) | Bajo recall = casos que **se escapan** (por ejemplo, severidad mayor no detectada, con pérdida de ingresos) |
| **F1-macro** | Equilibrio entre precision y recall, con **el mismo peso para cada clase** | **Métrica principal**: castiga al modelo si ignora los GRD poco frecuentes |
| **Balanced accuracy** | Accuracy promedio por clase (igual al recall macro) | Corrige el efecto del desbalance |
| **Top-3** | ¿El GRD correcto está entre las 3 sugerencias? | Es lo que vería el codificador en un asistente |
| **ROC-AUC** | ¿Qué tan bien separa una clase de las demás, con cualquier umbral? (1 = perfecto, 0,5 = azar) | Mide la calidad de las probabilidades |
| **IC 95%** | Rango en que estaría el F1 al repetir la medición (bootstrap) | Si los intervalos de dos modelos **no se traslapan**, la diferencia es real |

### 6.2 Tarea A · GRD completo (229 clases) — todos los modelos

| Modelo | Accuracy | Precision | Recall | **F1-macro** [IC 95%] | Top-3 | ROC-AUC | F1 validación |
|---|---|---|---|---|---|---|---|
| Dummy (clase mayoritaria) | 6,0% | 0,000 | 0,004 | 0,001 | – | – | – |
| Random Forest | 68,2% | 0,495 | 0,542 | 0,492 [0,45–0,50] | 88,9% | 0,990 | 0,492 |
| Regresión Logística | 74,2% | 0,568 | 0,551 | 0,541 [0,50–0,56] | 90,1% | 0,989 | 0,557 |
| **Red neuronal MLP ✅** | **83,2%** | **0,690** | **0,652** | **0,654 [0,62–0,68]** | **94,8%** | **0,996** | **0,687** |

**¿Por qué la MLP?**
- Fue la mejor en **todas** las métricas, tanto en validación (donde se tomó la decisión) como en test.
- Supera a la Regresión Logística por **9 puntos de accuracy** y **11 de F1-macro**, y su intervalo de confianza **no se traslapa** con el de los demás modelos: la diferencia no es suerte.
- Sus capas ocultas aprenden **combinaciones** de códigos (procedimiento + diagnóstico) que un modelo lineal no captura.
- Con 229 clases, el Random Forest rinde peor, porque cada árbol ve pocas de las 3.690 columnas, que además están casi vacías.

![Comparación de modelos en test](resultados/figuras/final_01_comparacion_modelos.png)

### 6.3 Tarea B · Severidad (3 clases) — todos los modelos

| Modelo | Accuracy | Precision | Recall | **F1-macro** [IC 95%] | ROC-AUC | F1 validación |
|---|---|---|---|---|---|---|
| Dummy (clase mayoritaria) | 50,3% | 0,168 | 0,333 | 0,223 | – | – |
| Random Forest | 86,5% | 0,869 | 0,825 | 0,840 [0,82–0,86] | 0,962 | 0,850 |
| Gradient Boosting | 91,9% | 0,919 | 0,900 | 0,908 [0,90–0,92] | 0,978 | 0,909 |
| Red neuronal MLP | 92,2% | 0,919 | 0,907 | 0,912 [0,90–0,92] | 0,978 | 0,922 |
| **Regresión Logística ✅** | **92,6%** | **0,923** | **0,910** | **0,916 [0,90–0,93]** | **0,983** | **0,928** |

**¿Por qué la Regresión Logística?**
- Tuvo el mejor F1-macro en **validación** (0,928), que es donde se elige el modelo, y también fue la mejor en test.
- La MLP y el Gradient Boosting quedaron muy cerca, con intervalos que se traslapan: estadísticamente es un empate.
- Ante un empate se prefiere el modelo **más simple, rápido e interpretable** (principio de parsimonia). Sus coeficientes explican la decisión: los diagnósticos **secundarios** de insuficiencia respiratoria (J96), shock (R57), sepsis (A41) o insuficiencia renal aguda (N17) empujan hacia severidad **mayor**. Esa transparencia es clave en salud.

| Matriz de confusión (Regresión Logística, test) | Curvas ROC y Precision-Recall |
|---|---|
| ![Matriz de confusión](resultados/figuras/final_02_confusion_severidad.png) | ![ROC y PR](resultados/figuras/final_03_roc_pr_severidad.png) |

**Cómo leer la matriz de confusión:**
- Las filas son la severidad **real** y las columnas la **predicha**.
- La diagonal es el **recall** de cada clase: menor 0,97, moderada 0,84 y mayor 0,92.
- El error más común es moderada → menor (11%), es decir, entre niveles vecinos.
- Casi nunca confunde menor con mayor.

**Cómo leer las curvas ROC:** mientras más pegadas a la esquina superior izquierda, mejor. Las AUC son 0,986 (menor), 0,974 (moderada) y 0,989 (mayor), muy por encima de la diagonal del azar (0,5).

### 6.4 Desbalance de clases: qué técnica funcionó

| Técnica (Regresión Logística, Tarea A, validación) | F1-macro | Interpretación |
|---|---|---|
| **class_weight = balanced** ✅ | **0,557** | Da más peso a los errores en GRD raros, sin inventar ni borrar datos |
| Sin balanceo | 0,537 | Referencia |
| SMOTE | 0,536 | No ayuda: interpola códigos binarios (0/1) y crea valores sin sentido clínico |
| Random OverSampling | 0,511 | Copiar casos raros lleva al modelo a memorizarlos |
| Random UnderSampling | 0,414 | Bota la mayoría de los datos de los GRD frecuentes |

---

## 7. El proyecto según la rúbrica, paso a paso

### Paso 1 · Revisión bibliográfica

Se contrastan 11 referencias (detalle en la sección II del paper):

- **Origen de los GRD:** reglas definidas por expertos (Fetter et al., 1980).
- **Machine learning sobre códigos clínicos:** clasificadores clásicos para la predicción temprana del GRD (Gartner et al., 2015) y deep learning sobre códigos (DeepDRG; Islam et al., 2021).
- **Modelos sobre texto clínico:** Liu et al. (2021) y el modelo de lenguaje DRG-LLaMA (Wang et al., 2024, 52% de top-1).
- **Debate ML clásico vs deep learning en datos tabulares:** Grinsztajn et al. (2022).
- **Técnicas para el desbalance y la cola larga:** SMOTE, Tomek links y la revisión de Zhang et al. (2023).

**Conexión con este trabajo:** seguimos la línea basada en códigos, con datos de un hospital público chileno, y comparamos ML clásico y deep learning bajo el mismo protocolo.

### Paso 2 · Análisis exploratorio de datos — [`src/01_analisis_exploratorio.py`](src/01_analisis_exploratorio.py)

| Aspecto | Hallazgo | Decisión |
|---|---|---|
| **Completitud** | Diagnóstico principal, procedimiento principal, edad, sexo y GRD están al 100%. Los secundarios están vacíos de forma progresiva (Diag10: 26,5%) | Los vacíos son **estructurales** (no todos los pacientes tienen 35 diagnósticos): no se imputan |
| **Correctitud** | 0 GRD y 0 procedimientos fuera de catálogo; 2 diagnósticos COVID (U08.9, U09.9) válidos pero posteriores al catálogo; 1 edad imposible (121 años); 0 incoherencias sexo/CDM; 144 filas duplicadas | La edad imposible se reemplaza por la mediana de su CDM; los duplicados se mantienen (perfiles clínicos frecuentes) |
| **Outliers (IQR)** | 2,4% en el número de diagnósticos (>20) y 8,1% en el de procedimientos (>28) | Se mantienen: son pacientes complejos reales y llevan la señal de severidad |
| **Distribución de la salida** | 526 GRD con **cola larga**: el mayor tiene 813 casos y 76 tienen 1 caso. Severidad: 50% / 24% / 26% | Se modelan los 229 GRD con ≥ 10 casos; F1-macro como métrica principal |
| **Relación con la salida** | El diagnóstico principal define la CDM el 94,9% de las veces, pero la severidad solo el 68,7%; la mediana del número de diagnósticos es 4, 7 y 11 según la severidad | La entrada debe incluir **todos** los diagnósticos secundarios |

Las figuras `resultados/figuras/eda_*.png` y las tablas `resultados/tablas/eda_*.csv` muestran el detalle.

### Paso 3 · Diseño del modelo de ML — [`src/utilidades.py`](src/utilidades.py)

- **Entradas (3.690 variables):** "bolsa de códigos" binaria (1 = el código está presente) con cinco grupos y siete variables numéricas, cada uno justificado por el análisis exploratorio:

| Grupo | Ejemplo | Por qué se incluye |
|---|---|---|
| `DP_` diagnóstico principal | `DP_O82` | Define la CDM |
| `D_` todos los diagnósticos | `D_N17` | Los secundarios definen la severidad |
| `DC_` categoría CIE-10 de 3 caracteres | `DC_N17` | Generaliza códigos raros |
| `PP_` procedimiento principal | `PP_74.1` | Separa GRD quirúrgicos de médicos |
| `P_` todos los procedimientos | `P_96.72` | Ventilación, diálisis, etc. cambian el GRD |
| Numéricas | edad estandarizada, sexo, n° de diagnósticos, n° de procedimientos, neonato, pediátrico, ≥ 65 años | Las usa el agrupador GRD |

- **Salidas:** el GRD de 6 dígitos (Tarea A) y la severidad (Tarea B).
- **Partición:** 70% entrenamiento / 15% validación / 15% prueba, **estratificada por GRD**, con semilla 42. El vocabulario y la escala se aprenden solo con entrenamiento, para evitar fuga de información.
- **Función de costo:** entropía cruzada categórica, con pesos de clase opcionales.
- **Métricas:** **F1-macro** (principal, porque da el mismo peso a cada clase), accuracy, balanced accuracy, precision y recall macro, top-k, ROC-AUC, log-loss, IC 95% bootstrap y **error en pesos chilenos**.
- **Técnicas comparadas:** Dummy (línea base), Regresión Logística, Random Forest, Gradient Boosting, red neuronal MLP, y redes con embeddings (pooling y LSTM).

### Paso 4 · Desarrollo y evaluación — [`02`](src/02_modelos_clasicos.py), [`03`](src/03_red_neuronal.py), [`04`](src/04_evaluacion_final.py), [`06`](src/06_resumen_modelos.py)

**Selección experimental en validación (F1-macro):**

| Experimento | Opciones probadas | Resultado |
|---|---|---|
| Regresión Logística: regularización | C ∈ {0,01; 0,1; 1; 10; 100} × class_weight | C=10 es el mejor; con más C hay sobreajuste (`ml_01_logreg_C.png`) |
| Random Forest | 100/300 árboles × hoja mínima 1/2/4 × class_weight | 300 árboles, hoja 2 y balanced: 0,492 (`ml_02_random_forest.png`) |
| Desbalance | ninguno, class_weight, ROS, RUS, SMOTE, SMOTE+Tomek | **class_weight 0,557** > ninguno 0,537 > SMOTE 0,536 > ROS 0,511 > RUS 0,414 (`ml_03_balanceo.png`) |
| MLP: arquitectura | 1–3 capas × 128/256/512 neuronas × dropout 0,2/0,5 | **2 × 256, dropout 0,2**: 0,666; 3 capas sobreajusta (`nn_01_arquitectura.png`) |
| MLP: optimizador | Adam, RMSprop y SGD con distintas tasas de aprendizaje | **Adam lr=1e-4: 0,687**; con lr=1e-2 no converge (0,443) (`nn_02_optimizadores.png`) |
| MLP: variantes | pesos de clase, BatchNorm, embeddings + pooling, LSTM | Ninguna mejora (0,651 / 0,561 / 0,584 / 0,452) |

**Entrenamiento:** early stopping con paciencia 5; la mejor época fue la 66 (`nn_03_curvas_entrenamiento.png`).

**Evaluación final en el conjunto de prueba:**
- comparación de todos los modelos (`final_01`) y gráfico de decisión con todas las métricas (`final_09`);
- matriz de confusión y curvas ROC/PR de la severidad (`final_02`, `final_03`);
- análisis de errores: 7,3% de los egresos fallan solo en la severidad y 5,1% fallan la CDM;
- top-k y efecto de la cola larga: F1 0,50 en GRD con ≤15 ejemplos frente a 0,88 en GRD con más de 60 (`final_06`);
- explicabilidad (`final_07`);
- impacto económico (`final_impacto_economico.csv`).

**Limitaciones y trabajo futuro:**
- Los 297 GRD raros no se modelan → modelo jerárquico CDM → GRD base → severidad.
- Faltan variables del agrupador (tipo de alta, peso al nacer, días de estada).
- Datos de un solo hospital y período → validación externa.
- Validación cruzada, calibración de probabilidades, SHAP, Transformers y una función de costo ponderada por precio.

### Paso 5 · Redacción

El paper está en inglés, con formato IEEE y en 6 páginas a doble columna, en [`informe/`](informe/). Todas sus cifras provienen de `resultados/tablas/`.

---

## 8. Estructura del repositorio

```
prediccion-grd-elpino/
├── README.md
├── requirements.txt                  librerías y versiones
├── data/                             dataset (14.561 egresos) y catálogos CIE-10, CIE-9 e IR-GRD con precios FONASA
├── src/                              código fuente comentado línea por línea
│   ├── utilidades.py                    carga, limpieza, variables, partición, métricas y gráficos
│   ├── 01_analisis_exploratorio.py      completitud, correctitud, outliers y estadísticas
│   ├── 02_modelos_clasicos.py           Dummy, Regresión Logística, Random Forest, Gradient Boosting y desbalance
│   ├── 03_red_neuronal.py               MLP (arquitectura, optimizadores, pesos), embeddings y LSTM
│   ├── 04_evaluacion_final.py           evaluación en test, errores, impacto económico y modelo final
│   ├── 05_figuras_paper.py              figuras del paper (en inglés)
│   ├── 06_resumen_modelos.py            gráfico resumen de todos los modelos
│   ├── predecir.py                      usar el modelo final con un paciente nuevo
│   └── generar_notebooks.py             convierte los scripts en notebooks
├── notebooks/                        los mismos scripts en formato Jupyter (01, 04, 05, 06 y predecir con resultados visibles)
├── modelos/                          modelos entrenados
│   ├── mejor_MLP_tareaA.keras           MODELO FINAL Tarea A
│   ├── mejor_LogReg_tareaB.joblib       MODELO FINAL Tarea B
│   ├── modelo_final_metadatos.joblib    transformador de variables y lista de clases para predecir.py
│   └── ...                              mejores modelos de las demás familias (Random Forest vía Git LFS)
├── resultados/
│   ├── figuras/                         eda_*, ml_*, nn_*, final_* y resumen_modelos.png
│   ├── tablas/                          todas las cifras (.csv)
│   └── log_01.txt … log_04.txt          salida completa de cada script
└── informe/                          paper IEEE (LaTeX), referencias y figuras
```

## 9. Cómo ejecutar y reproducir los resultados

Requiere **Python 3.12**.

```bash
pip install -r requirements.txt
git lfs pull                          # descarga los modelos Random Forest (archivos grandes)
```

| Orden | Comando | Qué hace | ¿Entrena? |
|---|---|---|---|
| 1 | `python src/01_analisis_exploratorio.py` | Análisis exploratorio | No |
| 2 | `python src/02_modelos_clasicos.py` | Modelos clásicos y técnicas de desbalance | **Sí** (15–30 min) |
| 3 | `python src/03_red_neuronal.py` | Redes neuronales | **Sí** (20–40 min) |
| 4 | `python src/04_evaluacion_final.py` | Evaluación en test con los modelos guardados | No |
| 5 | `python src/05_figuras_paper.py` | Figuras del paper | No |
| 6 | `python src/06_resumen_modelos.py` | Gráfico resumen | No |
| 7 | `python src/predecir.py` | Predice el GRD de pacientes de ejemplo | No |

Cada script está dividido en celdas `# %%`, por lo que también se puede ejecutar paso a paso en VS Code, PyCharm o con los notebooks de `notebooks/`.

**Reproducibilidad:**
- Los modelos entrenados están guardados en `modelos/`. Ejecutar los pasos **1, 4, 5, 6 y 7** reproduce **exactamente** las cifras del paper.
- Los pasos **2 y 3 vuelven a entrenar** y sobrescriben los modelos. Aunque todo usa la semilla 42, el cálculo en paralelo de las librerías (BLAS/TensorFlow) puede producir diferencias en el tercer decimal y, en casos de empate, elegir otro hiperparámetro.
- Para conservar los resultados reportados, **no es necesario volver a entrenar**.

Ejemplo de uso del modelo final (desde la carpeta `src/`, ver `predecir.py`):

```python
sugerencias, severidad = predecir_grd(diagnosticos=["O82.1", "Z37.0", "O34.2"],
                                      procedimientos=["74.1", "66.32"], edad=31, sexo="Mujer")
# sugerencias -> 146101 PH CESÁREA (p = 0,659) · 146102 PH CESÁREA W/CC (0,162) · 146103 PH CESÁREA W/MCC (0,035)
# severidad   -> {'Menor': 0.936, 'Moderada': 0.064, 'Mayor': 0.0}
```

## 10. Referencias

1. R. B. Fetter et al., "Case mix definition by diagnosis-related groups," *Medical Care*, 1980.
2. D. Gartner et al., "Machine learning approaches for early DRG classification and resource allocation," *INFORMS J. Computing*, 2015.
3. M. M. Islam et al., "DeepDRG: Performance of artificial intelligence model for real-time prediction of diagnosis-related groups," *Healthcare*, 2021.
4. J. Liu et al., "Early prediction of diagnostic-related groups and estimation of hospital cost by processing clinical notes," *npj Digital Medicine*, 2021.
5. H. Wang et al., "DRG-LLaMA: tuning LLaMA model to predict diagnosis-related group for hospitalized patients," *npj Digital Medicine*, 2024.
6. L. Grinsztajn et al., "Why do tree-based models still outperform deep learning on typical tabular data?," NeurIPS, 2022.
7. N. V. Chawla et al., "SMOTE: Synthetic minority over-sampling technique," *JAIR*, 2002.
8. I. Tomek, "Two modifications of CNN," *IEEE Trans. SMC*, 1976.
9. Y. Zhang et al., "Deep long-tailed learning: A survey," *IEEE TPAMI*, 2023.
10. F. Pedregosa et al., "Scikit-learn: Machine learning in Python," *JMLR*, 2011.
11. G. Lemaître et al., "Imbalanced-learn," *JMLR*, 2017.
