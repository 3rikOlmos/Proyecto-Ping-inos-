# 🐧 Identificador Inteligente de Pingüinos de la Antártida

Proyecto final de la materia **Aprendizaje Automático Avanzado** que implementa un flujo completo de Machine Learning: desde el análisis exploratorio y entrenamiento de modelos de clasificación, hasta su serialización con `joblib` y despliegue interactivo mediante **Streamlit**.

---

## 📋 Descripción del Proyecto

El sistema clasifica tres especies de pingüinos del archipiélago Palmer en la Antártida (**Adélie**, **Chinstrap** y **Gentoo**) a partir de sus medidas físicas y su isla de hábitat, utilizando el dataset recopilado por la Dra. Kristen Gorman y la Estación Palmer LTER.

### Variables utilizadas
* **Categóricas:** Isla de hábitat (`island`) y Sexo (`sex`).
* **Numéricas:** Longitud del pico (`bill_length_mm`), profundidad del pico (`bill_depth_mm`), longitud de la aleta (`flipper_length_mm`) y masa corporal (`body_mass_g`).

---

## 🧠 Metodología y Modelado (`Pinguinos_clasificacion.ipynb`)

1. **Análisis Exploratorio (EDA):** Inspección estadística, distribución de clases y detección/visualización de valores nulos.
2. **Preprocesamiento:**
   * Eliminación de registros con valores faltantes (`dropna`).
   * Codificación independiente de variables categóricas mediante `LabelEncoder` (`le_island`, `le_sex`, `le_species`).
   * Análisis de correlación entre características.
3. **Evaluación de Modelos:** Se entrenaron y compararon tres algoritmos supervisados (división 80/20 y validación cruzada de 5 pliegues):
   * **Random Forest Classifier** (Modelo seleccionado por su estabilidad y desempeño $>95\%$ sin requerir escalado de variables).
   * **K-Nearest Neighbors (KNN)**.
   * **Support Vector Machine (SVC)**.
4. **Serialización:** Exportación del modelo entrenado y los codificadores en archivos `.joblib` para consumo en producción sin reentrenamiento.

---

## 🚀 Estructura del Repositorio

```text
├── Pinguinos_clasificacion.ipynb   # Notebook con EDA, preprocesamiento, entrenamiento y exportación
├── app.py                          # Aplicación web interactiva en Streamlit
├── modelo_pinguinos.joblib         # Modelo Random Forest entrenado
├── le_island.joblib                # Codificador de islas
├── le_sex.joblib                   # Codificador de sexo
├── le_species.joblib               # Codificador de especies
└── README.md                       # Documentación del proyecto
