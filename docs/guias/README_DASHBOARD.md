# 🏥 DASHBOARD INTERACTIVO - Diagnóstico de Diabetes con ML

## 🚀 Cómo Iniciar el Dashboard

### Opción 1: Desde la terminal (RECOMENDADO)

```bash
# 1. Navegar al directorio del proyecto
cd /mnt/workdata/projects/Diagnostico-pred

# 2. Activar el virtual environment
source .venv/bin/activate

# 3. Iniciar el dashboard
streamlit run dashboard.py
```

### Opción 2: El dashboard ya está ejecutándose

**URLs disponibles:**
- 🏠 **Local:** http://localhost:8501
- 🌐 **Red:** http://192.168.0.28:8501
- 🌍 **Externa:** http://177.248.26.35:8501

Simplemente abre cualquiera de estas URLs en tu navegador web.

---

## 📱 Funcionalidades del Dashboard

### 🔮 Página 1: PREDICCIÓN

**Propósito:** Realizar predicciones individuales con interpretación técnica completa

**Características:**
- ✅ **Selección de modelo:** Elige entre diferentes versiones de modelos entrenados
- ✅ **Formulario interactivo:** Ingresa datos del paciente mediante sliders y selects
- ✅ **Predicción en tiempo real:** Resultados inmediatos con probabilidad y confianza
- ✅ **Análisis de factores de riesgo:** Identificación automática de factores de riesgo
- ✅ **Visualización gauge:** Gráfico circular mostrando nivel de riesgo (verde/amarillo/rojo)
- ✅ **Recomendaciones clínicas:** Sugerencias basadas en el nivel de riesgo detectado
- ✅ **Trazabilidad:** Opción de guardar decisiones en el sistema de registro clínico

**Uso típico:**
1. Selecciona el modelo que quieres usar
2. Completa el formulario con los datos del paciente
3. Haz clic en "🔮 Realizar Predicción"
4. Revisa los resultados y análisis de factores de riesgo
5. Opcionalmente guarda la decisión en el sistema de trazabilidad

### 📊 Página 2: ANÁLISIS DE DATOS

**Propósito:** Exploración técnica del dataset histórico

**Características:**
- ✅ **Métricas del dataset:** Resumen estadístico completo
- ✅ **Distribución de diabetes:** Gráfico circular mostrando prevalencia
- ✅ **Análisis demográfico:** Distribuciones por edad y otras variables
- ✅ **Box plots:** Comparación de BMI según estado de diabetes
- ✅ **Matriz de correlación:** Correlaciones entre variables principales

**Uso típico:**
1. Explora las distribuciones de las variables
2. Identifica patrones en los datos
3. Analiza correlaciones entre factores de riesgo
4. Compara distribuciones entre grupos

### 🎯 Página 3: ENTRENAMIENTO

**Propósito:** Interfaz para entrenar nuevos modelos con parámetros configurables

**Características:**
- ✅ **Configuración interactiva:** Ajusta hiperparámetros mediante sliders
- ✅ **Múltiples algoritmos:** Árboles de decisión, GBM, Regresión, SVM
- ✅ **Parámetros técnicos:**
  - `random_state` para reproducibilidad
  - `max_depth` para controlar complejidad
  - `min_samples_split` para evitar sobreajuste
  - `class_weight` para manejo de clases desbalanceadas
- ✅ **Comandos generados:** Produce el comando exacto para ejecutar

**Uso típico:**
1. Configura los parámetros deseados
2. Selecciona el tipo de modelo
3. Revisa el resumen de configuración
4. Copia el comando generado
5. Ejecútalo en una terminal para iniciar el entrenamiento

**Nota:** El entrenamiento toma 2-10 minutos dependiendo del tamaño del dataset.

### 📈 Página 4: COMPARACIÓN DE MODELOS

**Propósito:** Comparar diferentes versiones del modelo para detectar inestabilidades

**Características:**
- ✅ **Comparación técnica:** Métricas de tamaño, fecha y fingerprint
- ✅ **Detección de inestabilidad:** Alertas cuando modelos tienen estructuras distintas
- ✅ **Análisis de fingerprints:** Identifica cambios estructurales en los modelos

**Uso típico:**
1. Selecciona dos modelos para comparar
2. Revisa las métricas comparativas
3. Verifica si los fingerprints son diferentes (indica inestabilidad)
4. Toma decisiones sobre qué versión usar en producción

### 📋 Página 5: TRAZABILIDAD

**Propósito:** Sistema completo de auditoría y registro clínico

**Características:**
- ✅ **Búsqueda por paciente:** Encuentra todas las decisiones de un paciente
- ✅ **Historial completo:** Lista cronológica de todas las decisiones
- ✅ **Detección de contradicciones:** Alertas automáticas cuando versiones diferentes dan predicciones distintas
- ✅ **Reportes de auditoría:** Generación de reportes para períodos específicos
- ✅ **Cumplimiento regulatorio:** Herramientas para auditorías clínicas y regulatorias

**Uso típico:**
1. Ingresa el hash de un paciente (16 caracteres hexadecimales)
2. Revisa el historial completo de decisiones
3. Verifica si hay contradicciones entre versiones del modelo
4. Genera reportes de auditoría para períodos específicos

---

## 🛠️ Técnicas y Conceptos Implementados

### Interpretabilidad de Modelos

**Factores de Riesgo Identificados:**
- Presión arterial alta (HighBP)
- Colesterol alto (HighChol)
- Obesidad (BMI ≥ 30)
- Edad avanzada (≥ 65 años)
- Falta de actividad física
- Salud general percibida como mala

**Niveles de Riesgo:**
- 🟢 **BAJO:** Probabilidad < 40%
- 🟡 **MEDIO:** Probabilidad 40-70%
- 🔴 **ALTO:** Probabilidad ≥ 70%

### Métricas Técnicas

**Probabilidad:** Valor entre 0 y 1 que indica la confianza del modelo
**Predicción Binaria:** 0 (sin diabetes) o 1 (con diabetes)
**Confianza:** Categorización de la certeza del modelo
**Fingerprint:** Hash único que detecta cambios estructurales en el modelo

### Inmunidad del Sistema

**Trazabilidad Completa:**
- Cada decisión queda documentada inmutablemente
- Timestamp exacto de cada predicción
- Versión específica del modelo utilizada
- Fingerprint del modelo para detectar cambios

**Detección de Inestabilidad:**
- Comparación automática entre versiones
- Alertas cuando hay contradicciones en predicciones
- Análisis de fingerprints para identificar cambios estructurales

---

## 🎛️ Configuración del Sistema

### Archivos de Configuración

1. **`dashboard.py`** - Código principal del dashboard
2. **`registro_decisiones/trazabilidad.py`** - Sistema de trazabilidad
3. **`inferencia/predictor.py`** - Capa de inferencia de modelos
4. **`modelos/*.joblib`** - Modelos entrenados disponibles

### Directorios de Datos

- **`logs/decisiones/`** - Registro inmutable de decisiones clínicas
- **`modelos/`** - Modelos entrenados y versionados
- **`metadata_modelos/`** - Política de versionado y metadatos
- **`reportes/`** - Reportes de entrenamiento y comparación

---

## 🐛 Solución de Problemas

### El dashboard no carga

**Problema:** Streamlit no se inicia
**Solución:**
```bash
# Verificar que Streamlit esté instalado
source .venv/bin/activate
pip install streamlit plotly

# Reiniciar el dashboard
streamlit run dashboard.py
```

### Error cargando modelos

**Problema:** No se pueden cargar los modelos entrenados
**Solución:**
- Verifica que existan archivos `.joblib` en el directorio `modelos/`
- Revisa que los modelos tengan un tamaño mayor a 1000 bytes
- Verifica que el virtual environment esté activado

### Puerto 8501 ya está en uso

**Problema:** El puerto 8501 ya está ocupado
**Solución:**
```bash
# Usar un puerto diferente
streamlit run dashboard.py --server.port 8502
```

---

## 📊 Casos de Uso Típicos

### Caso 1: Predicción Rápida

**Escenario:** Médico necesita evaluar riesgo de diabetes de un paciente

**Flujo:**
1. Abrir dashboard en navegador
2. Ir a "🔮 Predicción"
3. Seleccionar modelo más reciente
4. Ingresar datos del paciente
5. Realizar predicción
6. Revisar factores de riesgo y recomendaciones
7. Guardar en sistema de trazabilidad

**Tiempo:** ~2 minutos

### Caso 2: Análisis Exploratorio

**Escenario:** Data scientist quiere entender patrones en los datos

**Flujo:**
1. Ir a "📊 Análisis de Datos"
2. Explorar distribuciones de variables
3. Analizar correlaciones
4. Comparar grupos demográficos
5. Identificar factores de riesgo más importantes

**Tiempo:** ~10-15 minutos

### Caso 3: Entrenamiento de Nuevo Modelo

**Escenario:** Se quiere entrenar un modelo con diferentes hiperparámetros

**Flujo:**
1. Ir a "🎯 Entrenamiento"
2. Configurar hiperparámetros deseados
3. Copiar comando generado
4. Ejecutar en terminal
5. Esperar entrenamiento (2-10 min)
6. Usar nuevo modelo en predicciones

**Tiempo:** 5-15 minutos

### Caso 4: Auditoría Clínica

**Escenario:** Comité de ética quiere revisar decisiones del modelo

**Flujo:**
1. Ir a "📋 Trazabilidad"
2. Ingresar hash de paciente
3. Revisar historial completo
4. Verificar contradicciones entre versiones
5. Generar reporte de auditoría

**Tiempo:** ~5 minutos

---

## 🔮 Próximas Mejoras Planeadas

- [ ] Comparación side-by-side de múltiples modelos
- [ ] Visualización de árboles de decisión interactiva
- [ ] Exportación de reportes en PDF
- [ ] Autenticación de usuarios
- [ ] Historial de predicciones por sesión
- [ ] Análisis de importancia de variables (SHAP values)
- [ ] Integración con sistema de historias clínicas
- [ ] Alertas en tiempo real para predicciones de alto riesgo

---

## 📞 Soporte

**Desarrollado por:** Equipo de Machine Learning - Proyecto Diabetes
**Tecnologías:** Streamlit, scikit-learn, Plotly, Python
**Documentación:** Ver `metadata_modelos/LEEME.md` para política de versionado

**Última actualización:** 2026-05-18
**Versión del Dashboard:** 1.0.0

---

## 🚀 ¡Disfruta el Dashboard!

Este dashboard proporciona una interfaz moderna e interactiva para:
- ✅ Realizar predicciones con interpretación técnica completa
- ✅ Entrenar modelos con parámetros configurables
- ✅ Explorar datos y visualizar patrones
- ✅ Comparar versiones del modelo
- ✅ Auditoría clínica con trazabilidad completa

**¡Comienza explorando en tu navegador ahora mismo!** 🎉