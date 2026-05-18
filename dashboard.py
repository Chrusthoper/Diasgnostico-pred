"""
DASHBOARD INTERACTIVO - Diagnóstico de Diabetes con Machine Learning
=====================================================================

Dashboard web interactivo con Streamlit para:
- Predicción individual con interpretación técnica
- Entrenamiento de modelos con parámetros configurables
- Visualización de datos y factores de riesgo
- Comparación de versiones del modelo

Ejecutar: streamlit run dashboard.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from pathlib import Path
import joblib
import json
from datetime import datetime
import sys

# Agregar el proyecto al path
sys.path.insert(0, str(Path(__file__).parent))

from registro_decisiones.trazabilidad import SistemaTrazabilidadClinica
from inferencia.predictor import PredictorDiabetes


# Configuración de la página
st.set_page_config(
    page_title="Dashboard Diabetes ML",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Estilos personalizados
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .risk-high {
        color: #d32f2f;
        font-weight: bold;
    }
    .risk-medium {
        color: #f57c00;
        font-weight: bold;
    }
    .risk-low {
        color: #388e3c;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)


# ============================================================
# FUNCIONES AUXILIARES
# ============================================================

@st.cache_resource
def cargar_modelo(ruta_modelo: str):
    """Carga el modelo de machine learning."""
    try:
        predictor = PredictorDiabetes(ruta_modelo)
        return predictor
    except Exception as e:
        st.error(f"Error cargando modelo: {e}")
        return None


@st.cache_data
def cargar_datos_historicos():
    """Carga el dataset histórico para análisis exploratorio."""
    try:
        ruta_dataset = Path("datos/procesados/diabetes_limpio.csv")
        if ruta_dataset.exists():
            return pd.read_csv(ruta_dataset)
        else:
            return None
    except Exception as e:
        st.warning(f"No se pudieron cargar datos históricos: {e}")
        return None


def obtener_info_modelos():
    """Obtiene información sobre los modelos disponibles."""
    modelos_dir = Path("modelos")
    modelos_info = []

    for modelo_file in modelos_dir.glob("*.joblib"):
        if modelo_file.stat().st_size > 1000:  # Evitar archivos muy pequeños
            info = {
                "nombre": modelo_file.name,
                "ruta": str(modelo_file),
                "tamaño_mb": round(modelo_file.stat().st_size / (1024 * 1024), 2),
                "fecha_mod": datetime.fromtimestamp(modelo_file.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
            }
            modelos_info.append(info)

    return sorted(modelos_info, key=lambda x: x["fecha_mod"], reverse=True)


def calcular_factores_riesgo(datos_paciente: dict) -> list:
    """Calcula factores de riesgo basados en características del paciente."""
    factores = []

    if datos_paciente.get('HighBP') == 1:
        factores.append({
            "factor": "Presión arterial alta",
            "impacto": "ALTO",
            "descripcion": "Aumenta significativamente el riesgo de diabetes"
        })
    if datos_paciente.get('HighChol') == 1:
        factores.append({
            "factor": "Colesterol alto",
            "impacto": "ALTO",
            "descripcion": "Factor de riesgo cardiovascular importante"
        })
    if datos_paciente.get('BMI', 0) >= 30:
        factores.append({
            "factor": f"Obesidad (BMI: {datos_paciente['BMI']})",
            "impacto": "MUY_ALTO",
            "descripcion": "BMI ≥30 es fuerte predictor de diabetes"
        })
    elif datos_paciente.get('BMI', 0) >= 25:
        factores.append({
            "factor": f"Sobrepeso (BMI: {datos_paciente['BMI']})",
            "impacto": "MEDIO",
            "descripcion": "Sobrepeso aumenta riesgo moderadamente"
        })
    if datos_paciente.get('Age', 0) >= 9:
        factores.append({
            "factor": "Edad avanzada (≥65 años)",
            "impacto": "ALTO",
            "descripcion": "El riesgo aumenta con la edad"
        })
    if datos_paciente.get('PhysActivity') == 0:
        factores.append({
            "factor": "Falta de actividad física",
            "impacto": "MEDIO",
            "descripcion": "Sedentarismo es factor de riesgo modificable"
        })
    if datos_paciente.get('GenHlth', 0) >= 4:
        factores.append({
            "factor": "Salud general percibida como mala",
            "impacto": "ALTO",
            "descripcion": "Percepción de mala salud correlaciona con diabetes"
        })

    return factores


def crear_gauge_riesgo(probabilidad: float) -> go.Figure:
    """Crea un gráfico de gauge para visualizar el nivel de riesgo."""
    fig = go.Figure(go.Indicator(
        mode = "gauge+number+delta",
        value = probabilidad * 100,
        domain = {'x': [0, 1], 'y': [0, 1]},
        title = {'text': "Probabilidad de Diabetes", 'font': {'size': 24}},
        delta = {'reference': 50},
        gauge = {
            'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "darkblue"},
            'bar': {'color': "darkblue"},
            'bgcolor': "white",
            'borderwidth': 2,
            'bordercolor': "gray",
            'steps': [
                {'range': [0, 30], 'color': '#4CAF50'},  # Verde - Bajo riesgo
                {'range': [30, 70], 'color': '#FFC107'},  # Amarillo - Riesgo medio
                {'range': [70, 100], 'color': '#F44336'}  # Rojo - Alto riesgo
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': 70
            }
        }
    ))

    fig.update_layout(
        height=400,
        margin=dict(l=20, r=20, t=40, b=20),
        font={'family': 'Arial, sans-serif'}
    )

    return fig


# ============================================================
# INTERFAZ PRINCIPAL
# ============================================================

def main():
    # Header principal
    st.markdown('<h1 class="main-header">🏥 Dashboard de Diagnóstico de Diabetes con ML</h1>', unsafe_allow_html=True)

    # Sidebar con navegación
    st.sidebar.title("Navegación")
    pagina = st.sidebar.radio(
        "Selecciona una página:",
        ["🔮 Predicción", "📊 Análisis de Datos", "🎯 Entrenamiento", "📈 Comparación de Modelos", "📋 Trazabilidad"]
    )

    # Información del sistema en sidebar
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 📌 Información del Sistema")

    modelos_disponibles = obtener_info_modelos()
    if modelos_disponibles:
        st.sidebar.info(f"🤖 **Modelos disponibles:** {len(modelos_disponibles)}")
        st.sidebar.info(f"📁 **Último modelo:** {modelos_disponibles[0]['nombre']}")
    else:
        st.sidebar.warning("⚠️ No hay modelos entrenados")

    # ============================================================
    # PÁGINA 1: PREDICCIÓN
    # ============================================================
    if pagina == "🔮 Predicción":
        st.markdown("## 🔮 Predicción Individual con Interpretación Técnica")

        # Seleccionar modelo
        col1, col2 = st.columns([2, 1])

        with col1:
            st.markdown("### 1. Selección del Modelo")
            modelo_seleccionado = st.selectbox(
                "Selecciona el modelo a utilizar:",
                options=[m["nombre"] for m in modelos_disponibles],
                index=0 if modelos_disponibles else None
            )

            if modelo_seleccionado:
                modelo_info = next(m for m in modelos_disponibles if m["nombre"] == modelo_seleccionado)
                st.info(f"""
                **Modelo:** {modelo_info['nombre']}
                **Tamaño:** {modelo_info['tamaño_mb']} MB
                **Fecha:** {modelo_info['fecha_mod']}
                """)

        with col2:
            st.markdown("### 2. Estado del Modelo")
            if modelo_seleccionado:
                try:
                    predictor = cargar_modelo(next(m["ruta"] for m in modelos_disponibles if m["nombre"] == modelo_seleccionado))
                    if predictor:
                        st.success("✅ Modelo cargado correctamente")
                        st.metric("Estado", "Listo para predecir")
                except Exception as e:
                        st.error(f"❌ Error: {e}")

        # Formulario de datos del paciente
        st.markdown("---")
        st.markdown("### 3. Datos del Paciente")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("#### Datos Demográficos")
            age = st.slider("Edad (categoría)", 1, 13, 5, help="1=18-24, 13=80+")
            sex = st.selectbox("Sexo", [0, 1], format_func=lambda x: "Femenino" if x == 0 else "Masculino")
            education = st.selectbox("Educación", [1, 2, 3, 4, 5, 6],
                                   help="1=Sin educación, 6=Universidad completa")
            income = st.selectbox("Ingreso", [1, 2, 3, 4, 5, 6, 7, 8],
                                help="1=<$10k, 8=>$75k")

        with col2:
            st.markdown("#### Factores de Riesgo Cardiovascular")
            high_bp = st.checkbox("Presión arterial alta", value=False)
            high_chol = st.checkbox("Colesterol alto", value=False)
            chol_check = st.checkbox("Chequeo colesterol (último año)", value=True)
            smoker = st.checkbox("Fumador", value=False)
            stroke = st.checkbox("Historia de ACV", value=False)
            heart_disease = st.checkbox("Enfermedad cardíaca", value=False)

        with col3:
            st.markdown("#### Estilo de Vida")
            bmi = st.slider("BMI (Índice de Masa Corporal)", 12.0, 60.0, 25.0, 0.1)
            phys_activity = st.checkbox("Actividad física (último mes)", value=True)
            fruits = st.checkbox("Consume frutas diariamente", value=True)
            veggies = st.checkbox("Consume vegetales diariamente", value=True)
            hvy_alcohol = st.checkbox("Consumo excesivo alcohol", value=False)

        st.markdown("#### Salud Percibida")
        col1, col2, col3 = st.columns(3)

        with col1:
            gen_hlth = st.slider("Salud general (1-5)", 1, 5, 3,
                               help="1=Excelente, 5=Mala")
        with col2:
            ment_hlth = st.slider("Días mala salud mental (último mes)", 0, 30, 0)
        with col3:
            phys_hlth = st.slider("Días mala salud física (último mes)", 0, 30, 0)

        any_healthcare = st.checkbox("Tiene cobertura de salud", value=True)
        no_docbc_cost = st.checkbox("No pudo ir al médico por costo", value=False)
        diff_walk = st.checkbox("Dificultad para caminar", value=False)

        # Botón de predicción
        st.markdown("---")
        col1, col2, col3 = st.columns([1, 2, 1])

        with col2:
            if st.button("🔮 Realizar Predicción", type="primary", use_container_width=True):
                # Construir diccionario de datos
                datos_paciente = {
                    "HighBP": int(high_bp),
                    "HighChol": int(high_chol),
                    "CholCheck": int(chol_check),
                    "BMI": float(bmi),
                    "Smoker": int(smoker),
                    "Stroke": int(stroke),
                    "HeartDiseaseorAttack": int(heart_disease),
                    "PhysActivity": int(phys_activity),
                    "Fruits": int(fruits),
                    "Veggies": int(veggies),
                    "HvyAlcoholConsump": int(hvy_alcohol),
                    "AnyHealthcare": int(any_healthcare),
                    "NoDocbcCost": int(no_docbc_cost),
                    "GenHlth": int(gen_hlth),
                    "MentHlth": int(ment_hlth),
                    "PhysHlth": int(phys_hlth),
                    "DiffWalk": int(diff_walk),
                    "Sex": int(sex),
                    "Age": int(age),
                    "Education": int(education),
                    "Income": int(income)
                }

                # Realizar predicción
                try:
                    if predictor:
                        resultado = predictor.predecir(datos_paciente)

                        # Mostrar resultados
                        st.markdown("## 📊 Resultados de la Predicción")

                        col1, col2 = st.columns([2, 1])

                        with col1:
                            # Gauge de riesgo
                            fig = crear_gauge_riesgo(resultado["probabilidad_diabetes"])
                            st.plotly_chart(fig, use_container_width=True)

                        with col2:
                            # Métricas clave
                            prob = resultado["probabilidad_diabetes"]
                            prediccion = resultado["prediccion_binaria"]

                            if prob >= 0.7:
                                clase_riesgo = "Alto"
                                icono = "🔴"
                            elif prob >= 0.4:
                                clase_riesgo = "Medio"
                                icono = "🟡"
                            else:
                                clase_riesgo = "Bajo"
                                icono = "🟢"

                            st.markdown(f"### {icono} Nivel de Riesgo")
                            st.markdown(f"<h2 class='risk-{clase_riesgo.lower()}'>{clase_riesgo}</h2>",
                                      unsafe_allow_html=True)

                            st.metric(
                                "Predicción",
                                "Diabetes POSITIVA" if prediccion == 1 else "Diabetes NEGATIVA"
                            )
                            st.metric("Probabilidad", f"{prob:.1%}")
                            st.metric("Confianza", resultado.get("confianza", "N/A"))

                        # Factores de riesgo
                        st.markdown("---")
                        st.markdown("### 🔍 Análisis de Factores de Riesgo")

                        factores = calcular_factores_riesgo(datos_paciente)

                        if factores:
                            factores_df = pd.DataFrame(factores)
                            st.dataframe(
                                factores_df,
                                use_container_width=True,
                                hide_index=True
                            )
                        else:
                            st.info("✅ No se detectaron factores de riesgo significativos")

                        # Recomendaciones técnicas
                        st.markdown("---")
                        st.markdown("### 📋 Recomendaciones Clínicas")

                        if prob >= 0.7:
                            st.warning("""
                            **⚠️ RIESGO ALTO - Requiere evaluación inmediata**

                            * Recomendación: Derivar a especialista en endocrinología dentro de 2 semanas
                            * Pruebas recomendadas: Glucosa en ayunas, HbA1c
                            * Monitoreo: Iniciar controles trimestrales
                            """)
                        elif prob >= 0.4:
                            st.info("""
                            **⚡ RIESGO MEDIO - Requiere seguimiento**

                            * Recomendación: Evaluar en próxima consulta rutinaria
                            * Pruebas recomendadas: Perfil glucémico básico
                            * Monitoreo: Controles semestrales
                            * Intervención: Modificar factores de riesgo modificables
                            """)
                        else:
                            st.success("""
                            **✅ RIESGO BAJO - Mantener controles preventivos**

                            * Recomendación: Continuar controles anuales
                            * Prevención: Mantener estilo de vida saludable
                            * Educación: Promover hábitos saludables
                            """)

                        # Guardar en sistema de trazabilidad
                        st.markdown("---")
                        st.markdown("### 💾 Guardar en Sistema de Trazabilidad")

                        if st.button("Guardar decisión en registro clínico"):
                            try:
                                sistema = SistemaTrazabilidadClinica()
                                id_decision = sistema.registrar_decision(
                                    id_paciente=f"PACIENTE-WEB-{datetime.now().strftime('%Y%m%d%H%M%S')}",
                                    datos_paciente=datos_paciente,
                                    modelo_path=Path(next(m["ruta"] for m in modelos_disponibles
                                                      if m["nombre"] == modelo_seleccionado)),
                                    prediccion=prediccion,
                                    probabilidad=prob,
                                    explicacion=f"Riesgo {clase_riesgo} ({prob:.1%})",
                                    medico_responsable="Dashboard Web"
                                )

                                st.success(f"✅ Decisión guardada: {id_decision}")
                                st.info("Esta decisión queda registrada inmutablemente para auditoría clínica")

                            except Exception as e:
                                st.error(f"Error guardando decisión: {e}")

                except Exception as e:
                    st.error(f"Error realizando predicción: {e}")

    # ============================================================
    # PÁGINA 2: ANÁLISIS DE DATOS
    # ============================================================
    elif pagina == "📊 Análisis de Datos":
        st.markdown("## 📊 Análisis Exploratorio de Datos")

        df = cargar_datos_historicos()

        if df is not None:
            st.markdown("### Resumen del Dataset")
            col1, col2, col3, col4 = st.columns(4)

            col1.metric("Pacientes", f"{len(df):,}")
            col2.metric("Variables", f"{len(df.columns)}")
            col3.metric("Tasa Diabetes", f"{df['Diabetes_012'].mean():.1%}")
            col4.metric("Missing", f"{df.isnull().sum().sum():,}")

            st.markdown("---")

            # Distribución de diabetes
            col1, col2 = st.columns(2)

            with col1:
                st.markdown("#### Distribución de Diabetes")
                diabetes_counts = df['Diabetes_012'].value_counts()
                fig_diabetes = px.pie(
                    values=diabetes_counts.values,
                    names=['No Diabetes', 'Pre-diabetes', 'Diabetes'],
                    title='Distribución de Diabetes en Dataset',
                    color_discrete_sequence=['#4CAF50', '#FFC107', '#F44336']
                )
                st.plotly_chart(fig_diabetes, use_container_width=True)

            with col2:
                st.markdown("#### Distribución por Edad")
                edad_counts = df['Age'].value_counts().sort_index()
                fig_edad = px.bar(
                    x=edad_counts.index,
                    y=edad_counts.values,
                    labels={'x': 'Categoría de Edad', 'y': 'Cantidad'},
                    title='Distribución por Edad'
                )
                st.plotly_chart(fig_edad, use_container_width=True)

            # Análisis de BMI
            st.markdown("---")
            st.markdown("#### Distribución de BMI por Estado de Diabetes")

            fig_bmi = px.box(
                df, x='Diabetes_012', y='BMI',
                labels={'Diabetes_012': 'Estado', 'BMI': 'BMI'},
                title='Distribución de BMI según Estado de Diabetes',
                category_orders={'Diabetes_012': [0, 1, 2]}
            )
            st.plotly_chart(fig_bmi, use_container_width=True)

            # Matriz de correlación
            st.markdown("---")
            st.markdown("#### Matriz de Correlación (Variables Seleccionadas)")

            variables_interes = ['BMI', 'Age', 'HighBP', 'HighChol', 'Diabetes_012']
            corr_matrix = df[variables_interes].corr()

            fig_corr = px.imshow(
                corr_matrix,
                text_auto=True,
                aspect="auto",
                color_continuous_scale='RdBu_r',
                title='Matriz de Correlación'
            )
            st.plotly_chart(fig_corr, use_container_width=True)

        else:
            st.warning("⚠️ No hay datos históricos disponibles para análisis")

    # ============================================================
    # PÁGINA 3: ENTRENAMIENTO
    # ============================================================
    elif pagina == "🎯 Entrenamiento":
        st.markdown("## 🎯 Entrenamiento de Modelos")

        st.markdown("### Configuración del Entrenamiento")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("#### Parámetros del Modelo")
            modelo_tipo = st.selectbox(
                "Tipo de Modelo",
                ["arbol", "gbm", "regresion", "svm"],
                help="Tipo de algoritmo a utilizar"
            )

            random_state = st.number_input(
                "Random State (semilla)",
                min_value=1, max_value=1000, value=42,
                help="Fija la semilla para reproducibilidad"
            )

            test_size = st.slider(
                "Tamaño de Test",
                min_value=10, max_value=40, value=20,
                help="Porcentaje de datos para prueba"
            )

        with col2:
            st.markdown("#### Parámetros del Árbol (si aplica)")
            max_depth = st.slider(
                "Profundidad Máxima",
                min_value=3, max_value=20, value=10,
                help="Profundidad máxima del árbol (None=sin límite)"
            )

            min_samples_split = st.slider(
                "Mínimas Muestras para Split",
                min_value=2, max_value=20, value=2,
                help="Mínimas muestras requeridas para dividir un nodo"
            )

            class_weight = st.selectbox(
                "Peso de Clases",
                ["balanced", None],
                help="Ajuste para clases desbalanceadas"
            )

        st.markdown("---")
        st.markdown("### 📋 Resumen de Configuración")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Modelo", modelo_tipo.upper())
            st.metric("Random State", random_state)

        with col2:
            st.metric("Profundidad Máx", max_depth if max_depth < 20 else "∞")
            st.metric("Min Samples Split", min_samples_split)

        with col3:
            st.metric("Test Size", f"{test_size}%")
            st.metric("Class Weight", class_weight if class_weight else "None")

        st.markdown("---")

        col1, col2, col3 = st.columns([1, 2, 1])

        with col2:
            if st.button("🚀 Iniciar Entrenamiento", type="primary", use_container_width=True):
                st.markdown("### 🔧 Iniciando Entrenamiento...")

                # Mostrar comando a ejecutar
                comando = f"""
                ```bash
                python -m entrenamiento.pipeline \\
                    --modo clasificacion \\
                    --modelos {modelo_tipo} \\
                    --salida_modelo modelos/modelo_entrenado_{datetime.now().strftime('%Y%m%d_%H%M%S')}.joblib
                ```
                """

                st.markdown(comando)

                st.info("""
                **📌 Instrucciones:**

                1. Abre una terminal en el directorio del proyecto
                2. Activa el virtual environment: `source .venv/bin/activate`
                3. Ejecuta el comando mostrado arriba
                4. El modelo entrenado aparecerá automáticamente en el dashboard

                **⏱️ Tiempo estimado:** 2-10 minutos (dependiendo del dataset)
                """)

    # ============================================================
    # PÁGINA 4: COMPARACIÓN DE MODELOS
    # ============================================================
    elif pagina == "📈 Comparación de Modelos":
        st.markdown("## 📈 Comparación de Versiones del Modelo")

        if len(modelos_disponibles) >= 2:
            st.markdown("### Comparación Técnica de Modelos")

            # Seleccionar modelos a comparar
            col1, col2 = st.columns(2)

            with col1:
                modelo1 = st.selectbox(
                    "Modelo 1 (Base)",
                    options=[m["nombre"] for m in modelos_disponibles],
                    index=0
                )

            with col2:
                modelo2 = st.selectbox(
                    "Modelo 2 (Comparación)",
                    options=[m["nombre"] for m in modelos_disponibles],
                    index=1
                )

            if st.button("🔍 Comparar Modelos"):
                info1 = next(m for m in modelos_disponibles if m["nombre"] == modelo1)
                info2 = next(m for m in modelos_disponibles if m["nombre"] == modelo2)

                col1, col2 = st.columns(2)

                with col1:
                    st.markdown(f"### 📊 {modelo1}")
                    st.metric("Tamaño", f"{info1['tamaño_mb']} MB")
                    st.metric("Fecha", info1['fecha_mod'])

                    try:
                        fingerprint1 = SistemaTrazabilidadClinica().generar_fingerprint_modelo(Path(info1['ruta']))
                        st.metric("Fingerprint", fingerprint1[:8] + "...")
                    except:
                        st.warning("No se pudo generar fingerprint")

                with col2:
                    st.markdown(f"### 📊 {modelo2}")
                    st.metric("Tamaño", f"{info2['tamaño_mb']} MB")
                    st.metric("Fecha", info2['fecha_mod'])

                    try:
                        fingerprint2 = SistemaTrazabilidadClinica().generar_fingerprint_modelo(Path(info2['ruta']))
                        st.metric("Fingerprint", fingerprint2[:8] + "...")

                        # Detectar si son diferentes
                        if fingerprint1 != fingerprint2:
                            st.warning("⚠️ **ESTRUCTURAS DIFERENTES** - Modelos con fingerprints distintos")
                        else:
                            st.success("✅ **ESTRUCTURAS IGUALES** - Modelos con misma estructura")

                    except:
                        st.warning("No se pudo generar fingerprint")

        else:
            st.warning("⚠️ Se necesitan al menos 2 modelos para comparar")

    # ============================================================
    # PÁGINA 5: TRAZABILIDAD
    # ============================================================
    elif pagina == "📋 Trazabilidad":
        st.markdown("## 📋 Sistema de Trazabilidad Clínica")

        st.markdown("### 🔍 Buscar Decisiones por Hash de Paciente")

        sistema = SistemaTrazabilidadClinica()

        # Input para hash de paciente
        hash_input = st.text_input(
            "Hash del Paciente",
            placeholder="Ej: db3a268f252a4098",
            help="Ingresa el hash del paciente (16 caracteres hexadecimales)"
        )

        if st.button("🔍 Buscar Decisiones"):
            if hash_input:
                decisiones = sistema.buscar_decisiones_paciente(hash_input)

                if decisiones:
                    st.markdown(f"### 📋 Historial Completo ({len(decisiones)} decisiones)")

                    for i, dec in enumerate(decisiones, 1):
                        with st.expander(f"Decisión {i}: {dec['timestamp']} - Modelo {dec['version_modelo']}"):
                            col1, col2 = st.columns(2)

                            with col1:
                                st.markdown("**Información de la Decisión**")
                                st.write(f"**ID:** {dec['id_decision']}")
                                st.write(f"**Timestamp:** {dec['timestamp']}")
                                st.write(f"**Modelo:** {dec['version_modelo']}")
                                st.write(f"**Fingerprint:** {dec['fingerprint_modelo']}")
                                st.write(f"**Predicción:** {dec['prediccion']} (prob: {dec['probabilidad']:.3f})")
                                st.write(f"**Confianza:** {dec['confianza']}")

                            with col2:
                                st.markdown("**Factores de Riesgo**")
                                for factor in dec['factores_riesgo'][:5]:
                                    st.write(f"• {factor}")

                            st.markdown(f"**Acción Recomendada:** {dec['accion_recomendada']}")

                    # Detectar contradicciones
                    contradicciones = sistema.detectar_contradicciones_modelo(hash_input)

                    if contradicciones:
                        st.markdown("---")
                        st.markdown("### ⚠️ Contradicciones Detectadas")

                        for c in contradicciones:
                            st.warning(f"""
                            **Gravedad:** {c['gravedad']}

                            **Versión 1:** {c['version1']}
                            - Predicción: {c['prediccion1']} (prob: {c['probabilidad1']:.3f})

                            **Versión 2:** {c['version2']}
                            - Predicción: {c['prediccion2']} (prob: {c['probabilidad2']:.3f})

                            **Recomendación:** {c['recomendacion']}
                            """)
                    else:
                        st.success("✅ No se detectaron contradicciones entre versiones")

                else:
                    st.info("No se encontraron decisiones para este hash de paciente")

        st.markdown("---")
        st.markdown("### 📊 Reporte de Auditoría")

        col1, col2 = st.columns(2)

        with col1:
            fecha_inicio = st.date_input("Fecha Inicio")
        with col2:
            fecha_fin = st.date_input("Fecha Fin")

        if st.button("📊 Generar Reporte"):
            reporte = sistema.generar_reporte_auditoria(
                fecha_inicio=fecha_inicio.strftime("%Y-%m-%dT00:00:00"),
                fecha_fin=fecha_fin.strftime("%Y-%m-%dT23:59:59")
            )

            if "error" not in reporte:
                st.markdown("### 📊 Resultados de Auditoría")

                col1, col2, col3, col4 = st.columns(4)

                col1.metric("Decisiones Totales", reporte['total_decisiones'])
                col2.metric("Predicciones Positivas", reporte['predicciones_positivas'])
                col3.metric("Tasa de Positividad", f"{reporte['tasa_positividad']:.1%}")
                col4.metric("Pacientes Únicos", reporte['pacientes_unicos'])

                st.markdown("#### Versiones de Modelo Utilizadas")
                for version in reporte['versiones_modelo']:
                    st.write(f"• {version}")
            else:
                st.info(reporte['error'])


# ============================================================
# FOOTER
# ============================================================

st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666;'>
    <p>🏥 Dashboard de Diagnóstico de Diabetes con Machine Learning</p>
    <p>Sistema con trazabilidad clínica completa y detección de inestabilidad de modelos</p>
    <p><strong>Desarrollado con:</strong> Streamlit + scikit-learn + Plotly</p>
</div>
""", unsafe_allow_html=True)


if __name__ == "__main__":
    main()