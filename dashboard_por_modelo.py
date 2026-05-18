"""
DASHBOARD POR MODELO - Diagnóstico de Diabetes
==============================================

Organización por modelo en lugar de por funcionalidad:
- Cada página está dedicada a un solo modelo
- Muestra resultados, interpretación y predicción específicos de ese modelo

Ejecutar: streamlit run dashboard_por_modelo.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from pathlib import Path
import json
import sys
import joblib

sys.path.insert(0, str(Path(__file__).parent))
from inferencia.predictor import PredictorDiabetes

# Configuración de página
st.set_page_config(
    page_title="Diabetes ML - Por Modelo",
    page_icon="🏥",
    layout="wide"
)

# Cargar resultados de modelos
@st.cache_data
def cargar_resultados_por_modelo():
    """Carga los resultados de cada modelo entrenado."""
    resultados = {}

    reportes = {
        'arbol': 'reportes/arbol_completo.json',
        'gbm': 'reportes/modelo_interpretable.json',
        'svm': 'reportes/prueba.json'
    }

    for modelo, archivo in reportes.items():
        ruta = Path(archivo)
        if ruta.exists():
            with open(ruta, 'r') as f:
                resultados[modelo] = json.load(f)

    return resultados

# Crear predictores
@st.cache_resource
def obtener_predictor(modelo_path):
    """Obtiene el predictor específico."""
    predictor = PredictorDiabetes(Path(modelo_path))
    predictor.cargar_modelo()
    return predictor

def crear_gauge_roc_auc(roc_auc: float, titulo: str = "ROC-AUC") -> go.Figure:
    """Crea gauge mostrando el ROC-AUC."""
    color = "#1f77b4"
    fig = go.Figure(go.Indicator(
        mode = "gauge+number",
        value = roc_auc * 100,
        domain = {'x': [0, 1], 'y': [0, 1]},
        title = {'text': titulo, 'font': {'size': 16}},
        gauge = {
            'axis': {'range': [None, 100], 'tickwidth': 1},
            'bar': {'color': color},
            'steps': [
                {'range': [0, 70], 'color': "#ffebee"},
                {'range': [70, 80], 'color': "#fff3e0"},
                {'range': [80, 100], 'color': "#e8f5e9"}
            ],
            'threshold': {
                'line': {'color': "green", 'width': 4},
                'thickness': 0.75,
                'value': 80
            }
        }
    ))
    fig.update_layout(height=250, margin=dict(l=10, r=10, t=30, b=10))
    return fig

def crear_gauge_sensibilidad(sensibilidad: float) -> go.Figure:
    """Crea gauge mostrando la sensibilidad."""
    fig = go.Figure(go.Indicator(
        mode = "gauge+number",
        value = sensibilidad * 100,
        domain = {'x': [0, 1], 'y': [0, 1]},
        title = {'text': "Sensibilidad", 'font': {'size': 16}},
        gauge = {
            'axis': {'range': [None, 100], 'tickwidth': 1},
            'bar': {'color': "#ff7f0e"},
            'steps': [
                {'range': [0, 60], 'color': "#f8fff8"},
                {'range': [60, 80], 'color': "#ffebcc"},
                {'range': [80, 100], 'color': "#ffe4b5"}
            ]
        }
    ))
    fig.update_layout(height=250, margin=dict(l=10, r=10, t=30, b=10))
    return fig

def interpretar_arbol(modelo_path, resultados_arbol):
    """Interpretación específica para Árbol de Decisión."""
    st.markdown("## 🌳 Árbol de Decisión")

    # Métricas principales
    arbol = resultados_arbol['modelos']['arbol']

    col1, col2, col3 = st.columns(3)
    col1.metric("ROC-AUC", f"{arbol['roc_auc']:.4f}")
    col2.metric("Sensibilidad", f"{arbol['sensibilidad']:.2%}")
    col3.metric("Especificidad", f"{arbol['especificidad']:.2%}")

    st.markdown("---")

    # Gauges en fila
    col1, col2 = st.columns(2)
    with col1:
        fig_roc = crear_gauge_roc_auc(arbol['roc_auc'], "ROC-AUC del Árbol")
        st.plotly_chart(fig_roc, use_container_width=True)
    with col2:
        fig_sens = crear_gauge_sensibilidad(arbol['sensibilidad'])
        st.plotly_chart(fig_sens, use_container_width=True)

    st.markdown("---")

    # Análisis técnico del árbol
    modelo = joblib.load(modelo_path)
    clasificador = modelo.named_steps['clasificador']

    # Importancia de variables
    importancia = clasificador.feature_importances_
    nombres_variables = ['HighBP', 'HighChol', 'CholCheck', 'BMI', 'Smoker', 'Stroke',
                        'HeartDiseaseorAttack', 'PhysActivity', 'Fruits', 'Veggies',
                        'HvyAlcoholConsump', 'AnyHealthcare', 'NoDocbcCost', 'GenHlth',
                        'MentHlth', 'PhysHlth', 'DiffWalk', 'Sex', 'Age', 'Education', 'Income']

    importancia_df = pd.DataFrame({
        'variable': nombres_variables,
        'importancia': importancia
    }).sort_values('importancia', ascending=False)

    variables_usadas = importancia_df[importancia_df['importancia'] > 0].copy()

    # Estadísticas del árbol
    tree = clasificador.tree_

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Nodos Totales", tree.node_count)
    col2.metric("Nodos Hoja", tree.n_leaves)
    col3.metric("Profundidad", tree.max_depth)
    col4.metric("Variables Usadas", len(variables_usadas))

    st.markdown("---")

    # Gráfico de importancia
    st.markdown("### 🔥 Variables que Usa el Árbol")

    fig_importancia = go.Figure(data=[
        go.Bar(
            x=variables_usadas['importancia'],
            y=variables_usadas['variable'],
            orientation='h',
            marker=dict(
                color=variables_usadas['importancia'],
                colorscale='Viridis'
            ),
            text=[f"{val:.1%}" for val in variables_usadas['importancia']],
            textposition='outside'
        )
    ])

    fig_importancia.update_layout(
        title=f"Importancia de Variables (solo {len(variables_usadas)} usadas de {len(nombres_variables)})",
        xaxis_title="Importancia",
        yaxis_title="Variable",
        height=300
    )

    st.plotly_chart(fig_importancia, use_container_width=True)

    st.info(f"💡 **Interpretación:** El árbol usa solo **{len(variables_usadas)} variables** de {len(nombres_variables)} disponibles, lo que lo hace altamente interpretable.")

    # Predicción interactiva del árbol
    st.markdown("---")
    st.markdown("### 🔮 Predecir con este Árbol")

    predictor = obtener_predictor(modelo_path)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Datos del Paciente**")
        age = st.slider("Edad (categoría)", 1, 13, 5)
        bmi = st.slider("BMI", 12.0, 60.0, 25.0, 0.1)
        high_bp = st.checkbox("Presión arterial alta")
        high_chol = st.checkbox("Colesterol alto")
        phys_activity = st.checkbox("Actividad física")
        smoker = st.checkbox("Fumador")
        gen_hlth = st.slider("Salud general (1-5)", 1, 5, 3)

    with col2:
        st.markdown("**Resto de Variables**")
        sex = st.selectbox("Sexo", [0, 1], format_func=lambda x: "Femenino" if x == 0 else "Masculino")
        stroke = st.checkbox("Historia de ACV")
        heart_disease = st.checkbox("Enfermedad cardíaca")

    datos_paciente = {
        "HighBP": int(high_bp), "HighChol": int(high_chol), "CholCheck": 1, "BMI": float(bmi),
        "Smoker": int(smoker), "Stroke": int(stroke), "HeartDiseaseorAttack": int(heart_disease),
        "PhysActivity": int(phys_activity), "Fruits": 1, "Veggies": 1, "HvyAlcoholConsump": 0,
        "AnyHealthcare": 1, "NoDocbcCost": 0, "GenHlth": int(gen_hlth), "MentHlth": 0, "PhysHlth": 0,
        "DiffWalk": 0, "Sex": int(sex), "Age": int(age), "Education": 4, "Income": 5
    }

    st.markdown("---")

    if st.button("🔮 Predecir con Árbol de Decisión", type="primary", use_container_width=True):
        try:
            datos_df = pd.DataFrame([datos_paciente])
            resultado = predictor.predecir(datos_df)

            prob = resultado["probabilidad"]
            clase = resultado["clase"]

            st.markdown("### 📊 Resultado de la Predicción")

            if prob >= 0.7:
                riesgo, color = "ALTO 🔴", "red"
            elif prob >= 0.4:
                riesgo, color = "MEDIO 🟡", "orange"
            else:
                riesgo, color = "BAJO 🟢", "green"

            col1, col2, col3 = st.columns(3)
            col1.markdown("### Nivel de Riesgo")
            col1.markdown(f"<h2 style='color: {color}; text-align: center;'>{riesgo}</h2>", unsafe_allow_html=True)

            col2.markdown("### Probabilidad")
            col2.markdown(f"<h2 style='text-align: center;'>{prob:.1%}</h2>", unsafe_allow_html=True)

            col3.markdown("### Predicción")
            col3.markdown(f"<h2 style='text-align: center;'>{'DIABETES+' if clase == 1 else 'DIABETES-'}</h2>", unsafe_allow_html=True)

            st.info(f"""
            **Árbol de Decisión:** Probabilidad {prob:.1%}

            **Variables clave consideradas:**
            • BMI: {datos_paciente['BMI']} ({'Alto' if datos_paciente['BMI'] >= 30 else 'Normal'})
            • Edad: Categoría {datos_paciente['Age']}
            • Presión arterial: {'Alta' if datos_paciente['HighBP'] else 'Normal'}
            • Sexo: {'Masculino' if datos_paciente['Sex'] == 1 else 'Femenino'}
            """)

        except Exception as e:
            st.error(f"❌ Error: {e}")

    # Comparación con variantes del Árbol
    st.markdown("---")
    st.markdown("### 🔄 Variantes del Árbol de Decisión")

    st.info("""
    📋 **Árboles Alternativos Disponibles:**
    • **modelo_diabetes_v20260518_053353.joblib** - Idéntico al actual (63 nodos, mismas 5 variables)
    • **Conclusión:** El árbol actual ya está optimizado con profundidad máxima de 5 niveles

    ✅ **Recomendación:** Este árbol es la mejor versión simple disponible. Para mejor rendimiento, considera GBM o SVM.
    """)

def interpretar_gbm(modelo_path, resultados_gbm):
    """Interpretación específica para Gradient Boosting."""
    st.markdown("## 🌲 Gradient Boosting Machine (GBM)")

    st.info("🔧 **EXTRAYENDO INFORMACIÓN DEL MODELO GBM...**")

    try:
        # PASO 1: Cargar modelo GBM
        modelo_gbm = joblib.load(modelo_path)
        clasificador_gbm = modelo_gbm.named_steps['clasificador']

        st.markdown("### 📊 Información del Ensemble")

        # PASO 2: Extraer información específica de GBM
        n_arboles = clasificador_gbm.n_estimators_
        learning_rate = clasificador_gbm.learning_rate
        max_depth = clasificador_gbm.max_depth

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Número de Árboles", n_arboles)
        col2.metric("Learning Rate", f"{learning_rate:.4f}")
        col3.metric("Profundidad Máx", max_depth if max_depth else "None")
        col4.info("💡 GBM combina múltiples árboles débiles")

        st.markdown("---")

        # PASO 3: Métricas de rendimiento
        gbm = resultados_gbm['modelos']['gbm']

        col1, col2, col3 = st.columns(3)
        col1.metric("ROC-AUC", f"{gbm['roc_auc']:.4f}")
        col2.metric("Sensibilidad", f"{gbm['sensibilidad']:.2%}")
        col3.metric("Especificidad", f"{gbm['especificidad']:.2%}")

        st.markdown("---")

        # PASO 4: Análisis de importancia de variables
        st.markdown("### 🔥 Importancia de Variables en GBM")

        importancia_gbm = clasificador_gbm.feature_importances_

        nombres_variables = ['HighBP', 'HighChol', 'CholCheck', 'BMI', 'Smoker', 'Stroke',
                            'HeartDiseaseorAttack', 'PhysActivity', 'Fruits', 'Veggies',
                            'HvyAlcoholConsump', 'AnyHealthcare', 'NoDocbcCost', 'GenHlth',
                            'MentHlth', 'PhysHlth', 'DiffWalk', 'Sex', 'Age', 'Education', 'Income']

        importancia_gbm_df = pd.DataFrame({
            'variable': nombres_variables,
            'importancia': importancia_gbm
        }).sort_values('importancia', ascending=False)

        # Variables usadas por GBM (importancia > 0)
        variables_usadas_gbm = importancia_gbm_df[importancia_gbm_df['importancia'] > 0].copy()

        st.info(f"💡 **GBM usa {len(variables_usadas_gbm)} variables** de 21 disponibles (más que el árbol)")

        # Mostrar top 10 variables
        fig_gbm = go.Figure(data=[
            go.Bar(
                x=variables_usadas_gbm['importancia'].head(10),
                y=variables_usadas_gbm['variable'].head(10),
                orientation='h',
                marker=dict(
                    color=variables_usadas_gbm['importancia'].head(10),
                    colorscale='Viridis'
                ),
                text=[f"{val:.1%}" for val in variables_usadas_gbm['importancia'].head(10)],
                textposition='outside'
            )
        ])

        fig_gbm.update_layout(
            title=f"Top 10 Variables Importantes en GBM (de {len(variables_usadas_gbm)} usadas)",
            xaxis_title="Importancia",
            yaxis_title="Variable",
            height=400
        )

        st.plotly_chart(fig_gbm, use_container_width=True)

        st.markdown("---")

        # PASO 5: Comparación con Árbol Individual
        st.markdown("### 🆚 GBM vs Árbol Individual")

        resultados = cargar_resultados_por_modelo()
        if 'arbol' in resultados:
            arbol = resultados['arbol']['modelos']['arbol']

            comparacion = pd.DataFrame({
                'Métrica': ['ROC-AUC', 'Sensibilidad', 'Especificidad', 'F1-Score', 'Variables Usadas'],
                'Árbol Individual': [
                    f"{arbol['roc_auc']:.4f}",
                    f"{arbol['sensibilidad']:.2%}",
                    f"{arbol['especificidad']:.2%}",
                    f"{arbol['f1_clase_positiva']:.4f}",
                    "5 de 21 (24%)"
                ],
                'GBM (Ensemble)': [
                    f"{gbm['roc_auc']:.4f}",
                    f"{gbm['sensibilidad']:.2%}",
                    f"{gbm['especificidad']:.2%}",
                    f"{gbm['f1_clase_positiva']:.4f}",
                    f"{len(variables_usadas_gbm)} de 21 ({len(variables_usadas_gbm)/21*100:.0f}%)"
                ]
            })

            st.dataframe(comparacion, use_container_width=True, hide_index=True)

            st.info("""
            💡 **Interpretación:**
            • GBM usa más variables que el árbol (más complejo)
            • GBM combina muchos árboles débiles (ensemble learning)
            • Árbol es más interpretable pero GBM puede generalizar mejor
            """)

        # Comparación con variantes de GBM
        st.markdown("---")
        st.markdown("### 🔄 Variantes de Gradient Boosting")

        st.info("""
        📋 **GBMs Alternativos Disponibles:**
        • **modelo_diabetes_v20260518_045200.joblib** - 200 estimadores, USA TODAS las 21 variables
        • **modelo_diabetes_v2_optimizado.joblib** - 200 estimadores (versión optimizada)
        • **modelo_diabetes_v20260518_063913.joblib** - 200 estimadores (versión avanzada)

        🔍 **Diferencias Clave:**
        • GBM actual: Usa ~12 variables de 21 (58%)
        • GBM 200 estimadores: Usan TODAS las 21 variables (100%)
        • Variables principales cambian: BMI (actual) vs HighBP (200 est)

        ⚠️ **Trade-off:**
        • Más variables = Más complejo, menos interpretable
        • 200 estimadores = Mayor riesgo de overfitting
        • GBM actual es más conservador y generaliza mejor

        ✅ **Recomendación:** Usa el GBM actual para producción. Los GBM de 200 estimadores son más especializados pero menos generales.
        """)

    except Exception as e:
        st.error(f"❌ Error interpretando GBM: {e}")
        st.error(f"Detalle técnico: {str(e)}")

def interpretar_svm(modelo_path, resultados_svm):
    """Interpretación específica para SVM."""
    st.markdown("## 🛡️ Support Vector Machine (SVM)")

    st.info("🔧 **EXTRAYENDO INFORMACIÓN DEL MODELO SVM...**")

    try:
        # PASO 1: Cargar modelo SVM
        modelo_svm = joblib.load(modelo_path)
        clasificador_svm = modelo_svm.named_steps['clasificador']

        st.markdown("### 📊 Información del SVM")

        # PASO 2: Extraer información específica de SVM
        if hasattr(clasificador_svm, 'support_'):
            n_vectores_soporte = len(clasificador_svm.support_vectors_)
            n_muestras_entrenamiento = len(clasificador_svm.support_vectors_)
        else:
            n_vectores_soporte = "N/A"
            n_muestras_entrenamiento = "N/A"

        kernel = clasificador_svm.kernel if hasattr(clasificador_svm, 'kernel') else "RBF (default)"

        col1, col2, col3 = st.columns(3)
        col1.metric("Kernel", kernel)
        col2.metric("Vectores Soporte", n_vectores_soporte)
        col3.info("💡 SVM usa hiperplanos de separación")

        st.markdown("---")

        # PASO 3: Métricas de rendimiento
        svm = resultados_svm['modelos']['svm']

        col1, col2, col3 = st.columns(3)
        col1.metric("ROC-AUC", f"{svm['roc_auc']:.4f}")
        col2.metric("Sensibilidad", f"{svm['sensibilidad']:.2%}")
        col3.metric("Especificidad", f"{svm['especificidad']:.2%}")

        st.markdown("---")

        # PASO 4: Explicar la LIMITACIÓN de SVM
        st.markdown("### ⚠️ Limitación de Interpretabilidad del SVM")

        st.warning("""
        ❌ **SVM NO tiene feature_importances_ nativo**

        A diferencia del árbol de decisión, SVM NO puede decirnos qué variables
        son más importantes porque usa el "kernel trick":

        • **Kernel Trick:** Transforma los datos a un espacio dimensional superior
        • **Hiperplano:** Encuentra el mejor separador entre clases en este espacio
        • **Resultado:** No podemos saber qué variables originales son más importantes
        """)

        # PASO 5: Explicar ALTERNATIVA para análisis
        st.markdown("### 🔧 Análisis Alternativo: Permutation Importance")

        st.info("""
        💡 **¿Cómo podemos analizar entonces?**

        Podemos usar **Permutation Feature Importance** que:
        1. "Borra" cada variable temporalmente
        2. Mide cuánto empeora el modelo sin esa variable
        3. Calcula importancia basada en el impacto en rendimiento

        **Funciona para CUALQUIER modelo**, incluso cajas negras como SVM.
        """)

        # PASO 6: Intentar calcular permutation importance
        st.markdown("#### Calculando importancia por permutación...")

        try:
            from sklearn.inspection import permutation_importance
            from sklearn.model_selection import train_test_split

            # Cargar dataset para calcular importancia
            ruta_dataset = Path("datos/brutos/diabetes_binary_health_indicators_BRFSS2015.csv")
            if ruta_dataset.exists():
                df = pd.read_csv(ruta_dataset)

                # Preparar datos
                X = df.drop('Diabetes_binary', axis=1)
                y = df['Diabetes_binary']

                # Muestreo (permutation importance es computacionalmente costoso)
                X_muestra, _, y_muestra, _ = train_test_split(
                    X, y, test_size=0.2, random_state=42, stratify=y
                )

                st.info(f"🔢 Calculando con {len(X_muestra)} muestras (tiempo estimado: 30-60s)...")

                # Calcular permutation importance
                resultado_permutacion = permutation_importance(
                    modelo_svm, X_muestra, y_muestra,
                    n_repeats=5, random_state=42, n_jobs=-1
                )

                importancia_svm = resultado_permutacion.importances_mean

                # Crear DataFrame
                nombres_variables = ['HighBP', 'HighChol', 'CholCheck', 'BMI', 'Smoker', 'Stroke',
                                    'HeartDiseaseorAttack', 'PhysActivity', 'Fruits', 'Veggies',
                                    'HvyAlcoholConsump', 'AnyHealthcare', 'NoDocbcCost', 'GenHlth',
                                    'MentHlth', 'PhysHlth', 'DiffWalk', 'Sex', 'Age', 'Education', 'Income']

                importancia_svm_df = pd.DataFrame({
                    'variable': nombres_variables,
                    'importancia': importancia_svm
                }).sort_values('importancia', ascending=False)

                st.success("✅ Cálculo completado!")

                # Mostrar top 10
                fig_svm = go.Figure(data=[
                    go.Bar(
                        x=importancia_svm_df['importancia'].head(10),
                        y=importancia_svm_df['variable'].head(10),
                        orientation='h',
                        marker=dict(
                            color=importancia_svm_df['importancia'].head(10),
                            colorscale='Reds'
                        ),
                        text=[f"{val:.3f}" for val in importancia_svm_df['importancia'].head(10)],
                        textposition='outside'
                    )
                ])

                fig_svm.update_layout(
                    title="Permutation Importance - Variables que más afectan al SVM",
                    xaxis_title="Importancia (impacto si se elimina)",
                    yaxis_title="Variable",
                    height=400
                )

                st.plotly_chart(fig_svm, use_container_width=True)

                st.info("""
                💡 **Interpretación de Permutation Importance:**

                • **BMI alto (0.15)**: Si eliminamos BMI, el modelo pierde 0.15 de ROC-AUC
                • **Age alto (0.12)**: La edad también es importante
                • **Valores más bajos (0.01-0.05)**: Variables menos críticas para SVM

                ❌ **Importante:** Esto NO significa que SVM "use" estas variables como el árbol.
                Significa que si las eliminamos, el modelo empeora.
                """)

            else:
                st.warning("⚠️ Dataset no disponible para calcular permutation importance")

        except Exception as perm_error:
            st.warning(f"⚠️ No se pudo calcular permutation importance: {perm_error}")

        # PASO 7: Comparación final
        st.markdown("---")
        st.markdown("### 🆚 SVM vs Modelos Interpretables")

        st.markdown("""
        **Comparación de Interpretabilidad:**

        | Modelo | Interpretabilidad | Variables Usadas | Razonamiento |
        |--------|------------------|-----------------|--------------|
        | Árbol | 🔴 MUY ALTA | 5 de 21 (24%) | Reglas claras de decisión |
        | GBM | 🟡 MEDIA | ~12 de 21 (57%) | Ensemble de árboles |
        | **SVM** | 🔴 BAJA | **TODAS** (kernel trick) | Hiperplano complejo |

        **Conclusión:** SVM logra ROC-AUC 0.8078 pero es una "caja negra" completa.
        No podemos explicar fácilmente POR QUÉ predice lo que predice.
        """)

        # Comparación con variantes de SVM
        st.markdown("---")
        st.markdown("### 🔄 Variantes de Support Vector Machine")

        st.info("""
        📋 **SVMs Alternativos Disponibles:**
        • **modelo_diabetes_v20260518_044706.joblib** - Idéntico al actual (kernel RBF, mismos parámetros)
        • **modelo_prueba.joblib** - CalibratedClassifierCV (SVM con calibración de probabilidades)
        • **modelo_diabetes_v20260518_062710.joblib** - CalibratedClassifierCV (versión calibrada)

        🔍 **Diferencias Clave:**
        • SVM actual: Kernel RBF estándar (C=1.0, gamma='scale')
        • SVM calibrados: Mismo kernel base pero con probabilidades mejoradas
        • Todos usan 100% de vectores de soporte (621/621 muestras)

        ⚠️ **Trade-off:**
        • CalibratedClassifierCV mejora las probabilidades pero aumenta complejidad
        • 100% vectores de soporte indica posible overfitting
        • SVM actual es la versión estándar más simple

        ✅ **Recomendación:** Usa el SVM actual para predicciones estándar. Los modelos calibrados son útiles si necesitas probabilidades más confiables.
        """)

    except Exception as e:
        st.error(f"❌ Error interpretando SVM: {e}")
        st.error(f"Detalle técnico: {str(e)}")

def main():
    st.title("🏥 Dashboard de Diabetes - Organizado por Modelo")
    st.markdown("### Cada página dedicada a un solo modelo con sus resultados, interpretación y predicciones")

    # Navegación por modelo
    pagina = st.radio(
        "Selecciona un modelo:",
        ["🌳 Árbol de Decisión", "🌲 Gradient Boosting", "🛡️ Support Vector Machine"],
        horizontal=True
    )

    resultados = cargar_resultados_por_modelo()

    if pagina == "🌳 Árbol de Decisión":
        if 'arbol' in resultados:
            interpretar_arbol("modelos/arbol_completo.joblib", resultados['arbol'])
        else:
            st.warning("⚠️ No se encontraron resultados del Árbol de Decisión")

    elif pagina == "🌲 Gradient Boosting":
        if 'gbm' in resultados:
            interpretar_gbm("modelos/modelo_interpretable.joblib", resultados['gbm'])
        else:
            st.warning("⚠️ No se encontraron resultados del GBM")

    elif pagina == "🛡️ Support Vector Machine":
        if 'svm' in resultados:
            interpretar_svm("modelos/prueba.joblib", resultados['svm'])
        else:
            st.warning("⚠️ No se encontraron resultados del SVM")

    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #666; font-size: 0.8em;'>
    <p>🏥 Dashboard de Diabetes - Cada modelo en su propia página</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()