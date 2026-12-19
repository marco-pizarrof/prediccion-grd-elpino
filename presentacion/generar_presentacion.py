# -*- coding: utf-8 -*-
# =============================================================================
# generar_presentacion.py
# Crea la presentación de AVANCE (19 de diciembre) usando la plantilla oficial
# del curso (MSI608-Presentacion.pptx) y los gráficos/tablas generados por los
# scripts 01-04. Resultado: presentacion/Presentacion_Avance_GRD.pptx
# Ejecutar: python presentacion/generar_presentacion.py
# =============================================================================
import copy                                   # copiar objetos (para duplicar diapositivas)
import os
import pandas as pd
from pptx import Presentation                  # librería python-pptx: leer/escribir PowerPoint
from pptx.util import Inches, Pt               # unidades: pulgadas y puntos tipográficos
from pptx.dml.color import RGBColor            # colores RGB

AQUI = os.path.dirname(os.path.abspath(__file__))
PROYECTO = os.path.dirname(AQUI)
PLANTILLA = os.path.join(AQUI, "MSI608-Presentacion.pptx")
FIG = os.path.join(PROYECTO, "resultados", "figuras")
TAB = os.path.join(PROYECTO, "resultados", "tablas")
SALIDA = os.path.join(AQUI, "Presentacion_Avance_GRD.pptx")
ROJO = RGBColor(0xC0, 0x39, 0x2B)
GRIS = RGBColor(0x40, 0x40, 0x40)

prs = Presentation(PLANTILLA)                  # abrimos la plantilla del profesor
diapos = list(prs.slides)                      # sus 6 diapositivas originales


def borrar_instrucciones(slide):
    """Elimina el recuadro de instrucciones (rectángulo redondeado) de la plantilla."""
    for sh in list(slide.shapes):
        if sh.shape_type == 1 and "Rounded Rectangle" in sh.name:    # 1 = AUTO_SHAPE
            sh._element.getparent().remove(sh._element)


def texto(slide, x, y, w, h, lineas, tam=14):
    """Agrega un cuadro de texto con viñetas. Cada línea puede ser 'texto' o ('texto', nivel)."""
    caja = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = caja.text_frame
    tf.word_wrap = True                        # ajustar texto al ancho del cuadro
    for i, linea in enumerate(lineas):
        contenido, nivel = (linea, 0) if isinstance(linea, str) else linea
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        negrita = contenido.startswith("**")
        p.text = ("• " if nivel == 0 and not negrita else "   – ") + contenido.strip("*") \
            if not negrita else contenido.strip("*")
        p.level = 0
        for r in p.runs:
            r.font.size = Pt(tam - 2 * nivel)
            r.font.bold = negrita
            r.font.color.rgb = ROJO if negrita else GRIS
        p.space_after = Pt(4)
    return caja


def imagen(slide, archivo, x, y, w=None, h=None):
    """Inserta una imagen de resultados/figuras."""
    kw = {}
    if w: kw["width"] = Inches(w)
    if h: kw["height"] = Inches(h)
    return slide.shapes.add_picture(os.path.join(FIG, archivo), Inches(x), Inches(y), **kw)


def tabla(slide, df, x, y, w, h, tam=11):
    """Inserta una tabla de PowerPoint a partir de un DataFrame."""
    t = slide.shapes.add_table(len(df) + 1, len(df.columns), Inches(x), Inches(y), Inches(w), Inches(h)).table
    for j, col in enumerate(df.columns):
        t.cell(0, j).text = str(col)
    for i, fila in enumerate(df.itertuples(index=False), start=1):
        for j, v in enumerate(fila):
            t.cell(i, j).text = str(v)
    for celda in t.iter_cells():
        for p in celda.text_frame.paragraphs:
            for r in p.runs:
                r.font.size = Pt(tam)
    return t


def nueva_diapositiva(titulo):
    """Agrega una diapositiva con el diseño 'Título y objetos' de la plantilla."""
    s = prs.slides.add_slide(prs.slide_layouts[1])
    s.shapes.title.text = titulo
    for ph in list(s.placeholders):            # quitamos el cuadro de contenido vacío
        if ph.placeholder_format.idx == 1:
            ph._element.getparent().remove(ph._element)
    return s


def mover(slide, posicion):
    """Mueve una diapositiva a la posición indicada (0 = primera)."""
    lista = prs.slides._sldIdLst
    elem = [e for e in lista if e.rId == [r for r in prs.part.rels if prs.part.rels[r].target_part == slide.part][0]][0]
    lista.remove(elem)
    lista.insert(posicion, elem)


# ---------------- 1. Portada ----------------
s = diapos[0]
s.shapes.title.text = "Proyecto 1 MSI608: Predicción del GRD de egresos hospitalarios con Machine Learning"
for ph in s.placeholders:
    if ph.placeholder_format.idx == 1:
        ph.text = "Integrantes:\nObjetivo: sugerir el GRD (y su severidad) a partir de diagnósticos CIE-10, procedimientos CIE-9-CM, edad y sexo — Hospital El Pino"
        for p in ph.text_frame.paragraphs:
            for r in p.runs:
                r.font.size = Pt(16)

# ---------------- 2. Revisión bibliográfica ----------------
s = diapos[1]
borrar_instrucciones(s)
texto(s, 0.6, 1.35, 12.2, 5.8, [
    "**¿Por qué es importante?**",
    "FONASA paga a los hospitales públicos según el GRD (IR-GRD v3.1): un error de codificación cambia el ingreso del hospital",
    "La codificación clínica es manual, lenta y propensa a errores",
    "**¿Qué técnicas se han usado?**",
    "Fetter et al. (1980): origen de los GRD, reglas definidas por expertos (agrupador)",
    "Gartner et al. (2015): ML clásico para predecir el GRD tempranamente con información parcial",
    "Islam et al. (2021) DeepDRG: deep learning sobre códigos de diagnósticos y procedimientos",
    "Liu et al. (2021) y Wang et al. (2024) DRG-LLaMA: modelos de texto/LLM sobre notas clínicas",
    "**¿Qué resultados se han obtenido?**",
    "Con texto libre: DRG-LLaMA logra 52% de acierto top-1 (macro-F1 0,33) → problema difícil",
    "Con datos codificados el acierto es mayor; en datos tabulares los modelos lineales/árboles suelen competir con DL (Grinsztajn et al., 2022)",
    "Todos enfrentan una distribución de cola larga (Zhang et al., 2023) → nuestro foco: comparar ML vs DL y técnicas de desbalance",
], tam=14)

# ---------------- 3. Análisis de datos (1) ----------------
s = diapos[2]
borrar_instrucciones(s)
imagen(s, "eda_04_grd_cola_larga.png", 0.4, 1.35, w=8.3)
texto(s, 8.8, 1.35, 4.3, 5.8, [
    "**Dataset**",
    "14.561 egresos, 68 columnas",
    "35 diagnósticos + 30 procedimientos + edad + sexo + GRD",
    "**Completitud**",
    "Diag01, Proced01, edad, sexo y GRD: 100%",
    "Vacíos en secundarios = estructurales (no se imputan)",
    "**Correctitud**",
    "0 GRD y 0 procedimientos fuera de catálogo",
    "1 edad imposible (121) → mediana de su CDM",
    "0 incoherencias sexo/CDM",
    "**Desbalance**",
    "526 GRD; 76 con 1 caso",
    "229 GRD (≥10 casos) = 92,4% → Tarea A",
], tam=12)
imagen(s, "eda_06_cdm_severidad.png", 0.4, 4.35, w=8.3)

# ---------------- 3b. Análisis de datos (2): outliers y relación con la salida ----------------
s = nueva_diapositiva("Análisis de datos: outliers y relación con la salida")
imagen(s, "eda_02_numericas_outliers.png", 0.4, 1.3, w=6.5)
imagen(s, "eda_07_relacion_severidad.png", 6.95, 1.3, w=6.1)
texto(s, 0.6, 4.75, 12.2, 2.5, [
    "Outliers (regla IQR): 2,4% en n° de diagnósticos y 8,1% en n° de procedimientos → pacientes complejos reales, se mantienen",
    "La severidad crece con el n° de diagnósticos (mediana 4 → 7 → 11): la deciden los diagnósticos SECUNDARIOS (comorbilidades)",
    "Regla simple: Diag01 → CDM 94,9%; Diag01 + Proced01 → GRD base 96,0%; pero Diag01 → severidad solo 68,7%",
    "**Decisión: entrada = bolsa de códigos (principal + todos los diagnósticos y procedimientos) + edad, sexo, conteos (3.690 variables)**",
], tam=13)

# ---------------- 4. Experimentos (1): modelos y selección de hiperparámetros ----------------
s = diapos[3]
borrar_instrucciones(s)
texto(s, 0.6, 1.3, 5.2, 5.9, [
    "**Modelos**",
    "Dummy (línea base)",
    "Regresión Logística (softmax)",
    "Random Forest",
    "Gradient Boosting (Tarea B)",
    "Red neuronal MLP (Keras)",
    "Embeddings + pooling / LSTM",
    "**Protocolo**",
    "70/15/15 estratificado por GRD",
    "Hiperparámetros por grilla en validación",
    "Costo: entropía cruzada",
    "**Métricas**",
    "F1-macro (principal), accuracy, balanced accuracy, precision/recall, top-k, ROC-AUC, error en $ FONASA",
], tam=13)
imagen(s, "nn_01_arquitectura.png", 5.9, 1.3, w=7.2)
imagen(s, "ml_03_balanceo.png", 5.9, 4.35, w=7.2)

# ---------------- 4b. Experimentos (2): entrenamiento y comparación ----------------
s = nueva_diapositiva("Experimentos: entrenamiento y comparación (conjunto de prueba)")
imagen(s, "nn_03_curvas_entrenamiento.png", 0.4, 1.3, w=5.6)
imagen(s, "final_01_comparacion_modelos.png", 6.2, 1.3, w=6.9)
comp = pd.read_csv(os.path.join(TAB, "final_comparacion_test.csv"))
comp = comp[~comp.modelo.str.startswith("Dummy")]
t = comp[["tarea", "modelo", "accuracy", "f1_macro", "balanced_accuracy"]].copy()
t.columns = ["Tarea", "Modelo", "Accuracy", "F1-macro", "Bal. acc."]
for c in ["Accuracy", "F1-macro", "Bal. acc."]:
    t[c] = t[c].map(lambda v: f"{v:.3f}")
tabla(s, t, 6.3, 4.25, 6.7, 2.9, tam=10)

# ---------------- 5. Discusión de resultados ----------------
s = diapos[4]
borrar_instrucciones(s)
imagen(s, "final_02_confusion_severidad.png", 0.4, 1.3, h=3.4)
imagen(s, "final_03_roc_pr_severidad.png", 3.95, 1.3, h=3.4)
ej = pd.read_csv(os.path.join(TAB, "final_ejemplo_prediccion.csv"))
ej["Probabilidad"] = ej["Probabilidad"].map(lambda v: f"{v:.3f}")
texto(s, 0.6, 4.75, 5.6, 2.4, [
    "**Ejemplo (paciente del test):** hombre 74 años, insuficiencia cardíaca + 17 diagnósticos secundarios",
    "GRD real: 054123 MH Insuficiencia cardíaca W/MCC → el modelo lo sugiere 1° con p = 0,99",
], tam=12)
tabla(s, ej, 6.3, 4.75, 6.8, 1.6, tam=10)

# ---------------- 6. Conclusión y siguientes pasos ----------------
s = diapos[5]
borrar_instrucciones(s)
texto(s, 0.6, 1.35, 12.2, 5.8, [
    "**Conclusión**",
    "GRD completo (229 clases): la red MLP es la mejor → accuracy 83,2%, F1-macro 0,654, top-3 94,8% (Reg. Logística: 74,2% / 0,541)",
    "Severidad: Regresión Logística ≈ MLP ≈ Boosting (F1 ≈ 0,91) → se elige la más simple e interpretable (accuracy 92,6%)",
    "Desbalance: class_weight > re-muestreo; undersampling empeora; el error se concentra en GRD raros",
    "Errores: 7,3% solo fallan la severidad; diferencia neta de facturación −2,2% → uso como asistente del codificador, con revisión humana",
    "**Siguientes pasos (plan)**",
    "Modelo jerárquico CDM → GRD base → severidad para cubrir los 297 GRD raros",
    "Agregar variables del agrupador (tipo de alta, peso al nacer, días de estada) y validar en otro hospital/año",
    "Validación cruzada, calibración de probabilidades y explicaciones SHAP por paciente",
    "Probar Transformers/atención sobre los códigos o el texto clínico; función de costo ponderada por precio del GRD",
], tam=14)

# Reordenamos: las diapositivas nuevas quedan después de su sección
nuevas = list(prs.slides)[6:]
mover(nuevas[0], 3)          # "Análisis de datos (2)" después de "Análisis de datos"
mover(nuevas[1], 5)          # "Experimentos (2)" después de "Experimentos"
prs.save(SALIDA)
print("Presentación creada:", SALIDA)
