# -*- coding: utf-8 -*-
# =============================================================================
# generar_notebooks.py
# Convierte cada script src/0X_*.py (con celdas "# %%") en un notebook Jupyter
# (.ipynb) dentro de la carpeta notebooks/. Así puedes abrir el mismo código en
# Jupyter, VS Code o PyCharm y ejecutarlo celda por celda viendo cada resultado.
# Ejecutar: python src/generar_notebooks.py
# =============================================================================
import os                     # rutas
import re                     # expresiones regulares para detectar las celdas
import nbformat               # librería oficial para crear archivos .ipynb

SRC = os.path.dirname(os.path.abspath(__file__))            # carpeta src
DESTINO = os.path.join(os.path.dirname(SRC), "notebooks")    # carpeta notebooks
os.makedirs(DESTINO, exist_ok=True)

ARCHIVOS = ["01_analisis_exploratorio.py", "02_modelos_clasicos.py", "03_red_neuronal.py",
            "04_evaluacion_final.py", "05_figuras_paper.py", "06_resumen_modelos.py", "predecir.py"]

for nombre in ARCHIVOS:
    texto = open(os.path.join(SRC, nombre), encoding="utf-8").read()
    partes = re.split(r"^# %%", texto, flags=re.M)           # corta el texto en cada "# %%"
    nb = nbformat.v4.new_notebook()                           # notebook vacío
    # 1ª celda (markdown): el encabezado explicativo del script, sin los "#"
    encabezado = "\n".join(l.lstrip("# ").rstrip() if l.startswith("#") else l
                           for l in partes[0].splitlines() if not l.startswith("# -*-"))
    nb.cells.append(nbformat.v4.new_markdown_cell(f"# {nombre}\n\n```\n{encabezado.strip()}\n```"))
    # 2ª celda: hace que Python encuentre utilidades.py desde la carpeta notebooks/
    nb.cells.append(nbformat.v4.new_code_cell(
        "# Permite importar utilidades.py (que está en ../src)\n"
        "import sys, os\nsys.path.append(os.path.abspath(os.path.join('..', 'src')))\n%matplotlib inline"))
    for parte in partes[1:]:
        lineas = parte.splitlines()
        titulo = lineas[0].strip()                            # ej: "[2] Cargar el dataset"
        nb.cells.append(nbformat.v4.new_markdown_cell(f"## {titulo}"))
        nb.cells.append(nbformat.v4.new_code_cell("\n".join(lineas[1:]).strip("\n")))
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    salida = os.path.join(DESTINO, nombre.replace(".py", ".ipynb"))
    nbformat.write(nb, salida)
    print("Creado:", salida)
