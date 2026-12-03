import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import joblib

st.set_page_config(
    page_title="Clasificador de Pingüinos de la Antártida",
    page_icon="🐧",
    layout="wide"
)

@st.cache_resource
def cargar_artefactos():
    modelo = joblib.load("modelo_pinguinos.joblib")
    le_island = joblib.load("le_island.joblib")
    le_sex = joblib.load("le_sex.joblib")
    le_species = joblib.load("le_species.joblib")
    return modelo, le_island, le_sex, le_species

@st.cache_data
def cargar_datos():
    return sns.load_dataset("penguins").dropna()

modelo, le_island, le_sex, le_species = cargar_artefactos()
df = cargar_datos()


st.title("🐧 Identificador Inteligente de Pingüinos de la Antártida")
st.markdown("""
Esta herramienta utiliza **Inteligencia Artificial** para identificar a qué especie pertenece un pingüino 
(**Adélie**, **Chinstrap** o **Gentoo**) a partir de sus medidas físicas y la isla donde habita.

**¿Cómo funciona?**  
Analizamos datos reales recopilados en la Estación Palmer (Antártida) por la Dra. Kristen Gorman. 
Nuestro sistema aprendió a reconocer los patrones únicos en el tamaño del pico, las aletas y el peso de cada especie 
para darte un diagnóstico instantáneo sin necesidad de conocimientos técnicos.
""")

st.divider()


st.sidebar.header(" Características del Pingüino")
st.sidebar.write("Ajusta los valores para predecir la especie:")

isla_seleccionada = st.sidebar.selectbox(
    "Isla de hábitat",
    options=le_island.classes_,
    help="Isla del archipiélago Palmer donde fue observado el pingüino."
)

sexo_seleccionado = st.sidebar.selectbox(
    "Sexo",
    options=le_sex.classes_,
    format_func=lambda x: "Macho (Male)" if x == "Male" else "Hembra (Female)"
)

bill_length = st.sidebar.slider(
    "Longitud del pico (mm)",
    min_value=float(df["bill_length_mm"].min()),
    max_value=float(df["bill_length_mm"].max()),
    value=float(df["bill_length_mm"].mean()),
    step=0.1
)

bill_depth = st.sidebar.slider(
    "Profundidad del pico (mm)",
    min_value=float(df["bill_depth_mm"].min()),
    max_value=float(df["bill_depth_mm"].max()),
    value=float(df["bill_depth_mm"].mean()),
    step=0.1
)

flipper_length = st.sidebar.slider(
    "Longitud de la aleta (mm)",
    min_value=float(df["flipper_length_mm"].min()),
    max_value=float(df["flipper_length_mm"].max()),
    value=float(df["flipper_length_mm"].mean()),
    step=1.0
)

body_mass = st.sidebar.slider(
    "Masa corporal (gramos)",
    min_value=float(df["body_mass_g"].min()),
    max_value=float(df["body_mass_g"].max()),
    value=float(df["body_mass_g"].mean()),
    step=10.0
)


island_cod = le_island.transform([isla_seleccionada])[0]
sex_cod = le_sex.transform([sexo_seleccionado])[0]

datos_entrada = pd.DataFrame([{
    "island_encoded": island_cod,
    "bill_length_mm": bill_length,
    "bill_depth_mm": bill_depth,
    "flipper_length_mm": flipper_length,
    "body_mass_g": body_mass,
    "sex_encoded": sex_cod
}])

prediccion_cod = modelo.predict(datos_entrada)[0]
especie_predicha = le_species.inverse_transform([prediccion_cod])[0]
probabilidades = modelo.predict_proba(datos_entrada)[0]

col1, col2 = st.columns([1, 1])

with col1:
    st.subheader(" Resultado de la Predicción")
    st.success(f"### Especie detectada: **{especie_predicha}**")
    
    descripciones = {
        "Adelie": "Son los más pequeños y comunes de las tres especies. Se distinguen por tener un anillo blanco alrededor de los ojos y un pico relativamente corto.",
        "Chinstrap": "Se reconocen fácilmente por una delgada línea negra debajo de la barbilla que parece la correa de un casco.",
        "Gentoo": "Son los más grandes de este grupo y los pingüinos más rápidos bajo el agua. Tienen una mancha blanca distintiva encima de cada ojo y un pico naranja brillante."
    }
    st.info(descripciones[especie_predicha])

    st.write("**Nivel de confianza del modelo por especie:**")
    df_probs = pd.DataFrame({
        "Especie": le_species.classes_,
        "Probabilidad (%)": np.round(probabilidades * 100, 2)
    })
    st.dataframe(df_probs, hide_index=True, use_container_width=True)

with col2:
    st.subheader(" Ubicación de  pingüino en los datos reales")
    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.scatterplot(
        data=df,
        x="bill_length_mm",
        y="bill_depth_mm",
        hue="species",
        palette="Set2",
        alpha=0.7,
        ax=ax
    )
    ax.scatter(
        bill_length,
        bill_depth,
        color="red",
        s=200,
        marker="*",
        edgecolor="black",
        label="Tu pingüino (Actual)"
    )
    ax.set_title("Comparación de Pico: Datos Reales vs. Tu Selección")
    ax.set_xlabel("Longitud del pico (mm)")
    ax.set_ylabel("Profundidad del pico (mm)")
    ax.legend()
    st.pyplot(fig)

st.divider()


st.subheader(" Explora los datos históricos de la Antártida")
tab1, tab2 = st.tabs(["Gráfica de Aletas vs. Peso", "Tabla de Datos"])

with tab1:
    fig2, ax2 = plt.subplots(figsize=(10, 4))
    sns.scatterplot(
        data=df,
        x="flipper_length_mm",
        y="body_mass_g",
        hue="species",
        style="island",
        palette="viridis",
        ax=ax2
    )
    ax2.set_title("Relación entre Longitud de Aleta y Masa Corporal por Especie e Isla")
    ax2.set_xlabel("Longitud de la aleta (mm)")
    ax2.set_ylabel("Masa corporal (g)")
    st.pyplot(fig2)

with tab2:
    st.write("Muestra de los registros limpios:")
    st.dataframe(df.head(20), use_container_width=True)