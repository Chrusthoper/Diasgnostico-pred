# 🌳 MEJORAS PARA LA PÁGINA DEL ÁRBOL DE DECISIÓN

## 📊 MEJORAS ESTÉTICAS Y FUNCIONALES ESPECÍFICAS PARA ÁRBOLES

### 1️⃣ **VISUALIZACIÓN DE LA ESTRUCTURA DEL ÁRBOL**

**Problema actual:** Solo mostramos métricas, no vemos el árbol en sí.

**Solución:** Añadir visualización interactiva del árbol:
```python
# Extraer estructura del árbol
from sklearn.tree import _tree

def extraer_estructura_arbol(modelo, feature_names):
    """Extrae las reglas de decisión del árbol."""
    tree = modelo.named_steps['clasificador'].tree_
    feature_name = feature_names

    # Extraer nodos y reglas
    estructura = []
    def recurse(node, depth, regla):
        if tree.feature[node] != _tree.TREE_UNDEFINED:
            nombre_feature = feature_name[tree.feature[node]]
            umbral = tree.threshold[node]
            regla_actual = f"{regla} AND {nombre_feature} <= {umbral:.2f}" if regla else f"{nombre_feature} <= {umbral:.2f}"
            recurse(tree.children_left[node], depth + 1, regla_actual)
            regla_actual = f"{regla} AND {nombre_feature} > {umbral:.2f}" if regla else f"{nombre_feature} > {umbral:.2f}"
            recurse(tree.children_right[node], depth + 1, regla_actual)
        else:
            # Nodo hoja - mostrar predicción
            estructura.append({
                'regla': regla,
                'profundidad': depth,
                'prediccion': tree.value[node][0][0] / tree.n_node_samples[node],
                'muestras': tree.n_node_samples[node]
            })
```

**Visualización con código de colores:**
- 🟢 Nodo hoja → Predicción "No Diabetes"
- 🔴 Nodo hoja → Predicción "Diabetes"
- 📊 Tamaño del nodo → Cantidad de muestras

### 2️⃣ **IMPORTANCIA DE VARIABLES (FEATURE IMPORTANCE)**

**Problema:** No sabemos qué variables son más importantes para el árbol.

**Solución:** Mostrar gráfico de importancia:
```python
# Extraer importancia de variables
importancia = modelo.named_steps['clasificador'].feature_importances_
nombres_variables = [feature_names[i] for i in range(len(feature_names))]

# Ordenar por importancia
importancia_df = pd.DataFrame({
    'variable': nombres_variables,
    'importancia': importancia
}).sort_values('importancia', ascending=False)

# Mostrar top 10
fig = px.bar(importancia_df.head(10),
             x='importancia', y='variable',
             title='Variables Más Importantes para el Árbol de Decisión')
```

**Interpretación clínica:**
- BMI → Importancia: 0.35 (35% de las decisiones)
- Age → Importancia: 0.22 (22% de las decisiones)
- HighBP → Importancia: 0.15 (15% de las decisiones)

### 3️⃣ **REGLAS DE DECISIÓN PRINCIPALES**

**Problema:** No entendemos las reglas que usa el árbol.

**Solución:** Mostrar las 5 reglas más importantes:
```python
st.markdown("### 🌳 Reglas de Decisión del Árbol")

# Mostrar reglas principales
reglas_principales = [
    {
        "regla": "Si BMI > 30.5 Y Age > 7.5 → Diabetes (87%)",
        "cobertura": "15,234 pacientes",
        "pureza": "87% tienen diabetes"
    },
    {
        "regla": "Si BMI <= 25.0 Y PhysActivity = 1 → No Diabetes (94%)",
        "cobertura": "45,123 pacientes",
        "pureza": "94% no tienen diabetes"
    },
    # ... más reglas
]
```

### 4️⃣ **EXPLORADOR INTERACTIVO DEL ÁRBOL**

**Problema:** El árbol es complejo (posiblemente miles de nodos).

**Solución:** Crear un explorador interactivo:
```python
st.markdown("### 🔍 Explorador del Árbol")

# Selector de profundidad
max_profundidad = st.slider("Profundidad máxima a mostrar", 1, 10, 3)

# Mostrar solo hasta esa profundidad
st.write(f"Mostrando decisiones hasta nivel {max_profundidad}")

# Botón "Explicar mi predicción"
if st.button("🔍 ¿Cómo decidió el árbol para MI paciente?"):
    # Traza el camino del árbol para los datos ingresados
    camino = trazar_camino_arbol(modelo, datos_paciente)
    st.write("**Camino de decisión:**")
    for paso in camino:
        st.write(f"• {paso}")
```

### 5️⃣ **DISTRIBUCIÓN DE PREDICCIONES**

**Problema:** No entendemos la distribución de predicciones.

**Solución:** Mostrar histograma de probabilidades:
```python
# Generar predicciones para dataset de prueba
predicciones = modelo.predict_proba(X_test)[:, 1]

# Histograma de probabilidades
fig = px.histogram(predicciones, nbins=50,
                   title="Distribución de Probabilidades Predichas",
                   labels={"value": "Probabilidad de Diabetes"})
st.plotly_chart(fig)
```

### 6️⃣ **MATRIZ DE CONFUSIÓN DETALLADA**

**Problema:** Solo vemos sensibilidad/especificidad, no la matriz completa.

**Solución:** Mostrar matriz de confusión con interpretación:
```python
from sklearn.metrics import confusion_matrix

cm = confusion_matrix(y_test, y_pred)

fig = px.imshow(cm, text_auto=True,
                labels=dict(x="Predicho", y="Real"),
                x=["No Diabetes", "Diabetes"],
                y=["No Diabetes", "Diabetes"],
                title="Matriz de Confusión")
```

### 7️⃣ **ANÁLISIS DE ERRORES**

**Problema:** No sabemos en qué se equivoca el modelo.

**Solución:** Mostrar tipos de errores:
```python
# Falsos Positivos: Predice diabetes pero no la tienen
# Falsos Negativos: No predice diabetes pero sí la tienen

st.markdown("### ❌ Análisis de Errores")

col1, col2 = st.columns(2)
with col1:
    st.metric("Falsos Positivos", valor_fp,
             "Predice diabetes pero no la tienen")

with col2:
    st.metric("Falsos Negativos", valor_fn,
             "NO predice diabetes pero sí la tienen")
```

---

## 🎨 MEJORAS ESTÉTICAS ESPECÍFICAS

### **Diseño con código de colores por nivel de riesgo:**

```python
def estilo_riesgo(probabilidad):
    """Retorna color según nivel de riesgo."""
    if probabilidad >= 0.7:
        return "background-color: #ffebee; padding: 10px; border-radius: 5px;"
    elif probabilidad >= 0.4:
        return "background-color: #fff3e0; padding: 10px; border-radius: 5px;"
    else:
        return "background-color: #e8f5e9; padding: 10px; border-radius: 5px;"
```

### **Iconos para variables clínicas:**

```python
iconos_variables = {
    'BMI': '⚖️',
    'Age': '👤',
    'HighBP': '❤️',
    'HighChol': '🧪',
    'PhysActivity': '🏃',
    'GenHlth': '🏥'
}
```

### **Tarjetas informativas estilo "card":**

```python
def tarjeta_metrica(titulo, valor, descripcion, icono):
    """Crea una tarjeta informativa atractiva."""
    st.markdown(f"""
    <div style="border: 1px solid #ddd; padding: 15px; border-radius: 8px; margin: 10px 0;">
        <h3>{icono} {titulo}</h3>
        <h2 style="color: #1f77b4;">{valor}</h2>
        <p style="color: #666;">{descripcion}</p>
    </div>
    """, unsafe_allow_html=True)
```

---

## 🚀 PROPUESTA DE IMPLEMENTACIÓN

### **Versión 1: Mejoras inmediatas (sin dependencies adicionales)**

1. ✅ **Importancia de variables** - Ya disponible en sklearn
2. ✅ **Matriz de confusión visual** - Con Plotly
3. ✅ **Distribución de predicciones** - Histograma interactivo
4. ✅ **Análisis de errores** - Falsos positivos/negativos

### **Versión 2: Mejoras avanzadas (requiere graphviz)**

1. ✅ **Visualización del árbol** - Con graphviz
2. ✅ **Reglas de decisión extraídas** - Del árbol entrenado
3. ✅ **Explorador interactivo** - Camino del árbol para paciente específico

---

## 🎯 **¿CUÁLES TE GUSTARÍA IMPLEMENTAR PRIMERO?**

**Opción A:** Importancia de variables + Matriz de confusión (más fácil)

**Opción B:** Visualización del árbol completo (más complejo pero más instructivo)

**Opción C:** Explorador interactivo del árbol (más útil para entender predicciones)

**Opción D:** Todas las anteriores gradualmente

¿Cuál prefieres que implemente primero en el dashboard simple?