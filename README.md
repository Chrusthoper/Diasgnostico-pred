# diasgnostico-pred

Sistema modular de predicción de riesgo de diabetes tipo 2 mediante API REST. Entrena y despliega modelos de machine learning supervisado sobre el dataset CDC BRFSS 2015, con contextualización epidemiológica para población mexicana (IMSS / ENSANUT 2022).

**Versión:** 2.0 (Pipeline Optimizado + Umbral Óptimo) | **Python:** ≥ 3.11 | **Licencia:** MIT

## 🎯 Novedades v2.0

- ⚡ **Pipeline optimizado**: 11.4 minutos (98.5% más rápido que baseline de 12+ horas)
- 🎯 **Umbral óptimo identificado**: GBM con sensibilidad 80.0% (adecuado para tamizaje clínico)
- 📊 **Dashboard interactivo**: Análisis visual de 3 modelos (Árbol, GBM, SVM)
- 🔬 **Interpretabilidad completa**: Feature importance y permutation importance implementados

---

## Descripción del proyecto

`diasgnostico-pred` es una herramienta de modelado predictivo y despliegue de API orientada a estimar el riesgo individual de diabetes tipo 2 a partir de 21 indicadores de salud del estudio CDC BRFSS 2015.

El sistema recibe como entrada un perfil de salud del paciente (condiciones crónicas, hábitos, datos sociodemográficos) y produce como salida una probabilidad continua y una categoría de riesgo (`bajo`, `medio`, `alto`) con advertencia clínica cuando el resultado cae en zona de incertidumbre.

Está diseñado para investigadores de salud pública y equipos de desarrollo que necesiten un prototipo desplegable de tamizaje preventivo, sin exponer datos personales identificables. La arquitectura permite sustituir el dataset de entrenamiento o el modelo subyacente sin modificar la capa de inferencia ni la API.

## Lineamientos de colaboración

Este proyecto se mantiene de forma colaborativa y está dirigido a estudiantes universitarios con base en Python. Para mantener consistencia:

- **Documentación:** escribir descripciones cortas, en español claro, explicando objetivo, entrada y salida.
- **Código:** preferir docstrings breves en funciones públicas y nombres descriptivos en español.
- **Notas técnicas:** cuando una decisión no sea obvia, documentar el motivo (no solo el resultado).
- **Cambios de equipo:** al modificar un módulo, actualizar la sección correspondiente en `README.md` o en `PROYECTO.md` (documento de diseño en la raíz) si cambia su comportamiento.

---

## Características principales

### v2.0 - Pipeline Optimizado + Umbral Óptimo

- ⚡ **Entrenamiento paralelo**: 4 modelos entrenados simultáneamente en 11.4 minutos (98.5% más rápido)
- 🎯 **Umbral óptimo identificado**: GBM con umbral 0.2380 logra sensibilidad 80.0% (vs 43.7% con umbral default)
- 📊 **Dashboard interactivo**: Análisis visual completo de 3 modelos con feature importance y permutation importance
- 🔬 **Modelos comparados**: Árbol (5 variables), GBM (~12 variables), LinearSVC (todas las variables)
- 📈 **Interpretabilidad**: Feature importance nativo para árboles, permutation importance para SVM
- ✅ **Validación estadística**: Nested cross-validation, stratified K-Fold, Brier Score para calibración

### v1.0 - Sistema Base

- Entrena y compara cuatro modelos supervisados (SVM, árbol de decisión, Gradient Boosting, MLP) dentro de un `sklearn.Pipeline` que incluye preprocesamiento, eliminando el riesgo de *data leakage*.
- Expone los resultados a través de una API REST FastAPI con validación clínica de entradas (rangos, coherencia entre variables) y modo degradado automático cuando el modelo no está disponible.
- Mapea los 21 campos del dataset CDC BRFSS a nombres en español sin PII, con validación de rangos clínicamente plausibles vía Pydantic v2.
- Serializa el pipeline completo (preprocesador + estimador) en un único archivo `.joblib`, garantizando reproducibilidad entre entrenamiento e inferencia.
- Genera métricas clínicas completas: ROC-AUC, PR-AUC, sensibilidad, especificidad, F1, Brier Score, curvas de calibración y tabla comparativa en Markdown.
- Incluye análisis de sesgo distribucional CDC ↔ ENSANUT 2022 para documentar la transferibilidad del modelo a población mexicana.
- Emite advertencia automática cuando la probabilidad predicha cae dentro del margen de incertidumbre (±5% de cualquier umbral), indicando la necesidad de evaluación clínica adicional.

### Evidencia experimental reciente

El repositorio incluye una corrida académica reproducible sobre 1000 muestras para validar la ruta mínima y la transición hacia Nivel Intermedio:

- [entrenamiento/run_complete_1000.py](entrenamiento/run_complete_1000.py) ejecuta SVM, Árbol, GBM y MLP con `KNNImputer`, `SMOTE`, `GridSearchCV` y `StratifiedKFold`.
- [entrenamiento/generar_artefactos_sprint2.py](entrenamiento/generar_artefactos_sprint2.py) persiste el dataset procesado y genera el contraste regional real.
- [reportes/comparativa_1000_intermedio.md](reportes/comparativa_1000_intermedio.md) documenta la comparación académica con métricas clínicas completas.
- [reportes/contraste_regional.md](reportes/contraste_regional.md) resume el sesgo distribucional CDC vs ENSANUT.

La rama actual también incorpora el bloque de Sprint 3 ya validado en pruebas:

- [entrenamiento/fenotipado.py](entrenamiento/fenotipado.py) implementa `FenotipadoKMeans` para I4.
- [entrenamiento/optimizador.py](entrenamiento/optimizador.py) implementa `OptimizadorHiperparametros` para I5.
- [pruebas/test_fenotipado.py](pruebas/test_fenotipado.py) y [pruebas/test_optimizador.py](pruebas/test_optimizador.py) cubren esos módulos.
- `pytest pruebas/test_fenotipado.py pruebas/test_optimizador.py pruebas/test_preprocesador.py -q` pasó en verde.

La salida de `reportes/` ahora se trata como artefacto generado por el pipeline, no como documentación fuente versionada. Cada corrida produce un JSON crudo para trazabilidad y un Markdown legible para consumo humano; si hace falta reconstruir el informe, el script [scripts/generar_reporte_legible.py](scripts/generar_reporte_legible.py) rehace la síntesis desde el JSON.

Estas evidencias se usaron para actualizar [docs/evaluacion_academica.md](docs/evaluacion_academica.md) y la ruta compacta del proyecto.

---

## Requisitos del sistema

- Python 3.11 o superior
- Sistema operativo: macOS, Linux o WSL2 en Windows
- Memoria RAM recomendada: 8 GB (el dataset completo tiene ~253 000 filas)
- Sin requerimientos de GPU; todos los modelos corren en CPU

Dependencias principales declaradas en `pyproject.toml`:

| Paquete | Versión mínima | Rol |
|---|---|---|
| `fastapi` | 0.112.0 | Framework API REST |
| `uvicorn` | 0.30.0 | Servidor ASGI |
| `pydantic` | 2.8.0 | Validación de entradas y esquemas |
| `pandas` | 2.2.0 | Manipulación del dataset |
| `scikit-learn` | 1.5.0 | Modelos, preprocesamiento, métricas |
| `joblib` | 1.4.0 | Serialización de pipelines |
| `matplotlib` | 3.9.0 | Gráficas de evaluación clínica |
| `pyarrow` | 17.0.0 | Almacenamiento Parquet |
| `ucimlrepo` | 0.0.3 | Descarga automática del dataset |
| `pytest` | 8.2.0 | Suite de pruebas (dev) |
| `httpx` | 0.27.0 | Cliente HTTP para pruebas de API (dev) |

Extras opcionales: `pip install -e .[dashboard]` para Streamlit, `pip install -e .[shap]` para explicabilidad con SHAP.

---

## Instalación rápida

```bash
git clone https://github.com/tu-usuario/diasgnostico-pred.git
cd diasgnostico-pred
conda env create -f environment.yml
conda activate diagnostico-pred
```

Si prefieres instalar manualmente dentro de un entorno ya creado:

```bash
pip install -e .[dev]
```

Verificar que la instalación es correcta:

```bash
pytest
# Se esperan todas las pruebas en verde; el modelo real no es necesario para los tests de contrato.
```

### Validación completa desde cero

Para probar el programa completo en un entorno limpio, sigue este orden:

```bash
conda env create -f environment.yml
conda activate diagnostico-pred
pytest pruebas/test_cargador.py pruebas/test_predictor.py pruebas/test_api.py
python -m entrenamiento.pipeline --modo clasificacion
uvicorn api.main:app --reload
```

La corrida completa debe dejar estos artefactos como evidencia:

- `modelos/modelo_diabetes_v1.joblib`
- `reportes/metricas_sprint1.json` o el JSON crudo equivalente de la corrida
- `reportes/metricas_sprint1.md` o el Markdown legible equivalente de la corrida
- `reportes/curvas_<modelo>.png`

Para validaciones académicas más recientes, también se generan:

- `datos/procesados/dataset_procesado.parquet`
- `reportes/contraste_regional.md`
- `reportes/comparativa_1000_intermedio.md`
- `reportes/comparativa_1000_intermedio.csv`

En la práctica, los archivos dentro de `reportes/` son derivados de la ejecución. El repositorio conserva la lógica para regenerarlos, no la obligación de versionarlos uno por uno.

Si el objetivo es revisar la rúbrica hasta Nivel Intermedio, la corrida de 1000 muestras es suficiente para auditar el flujo sin tener que repetir el entrenamiento completo del dataset.

Si el entrenamiento tarda demasiado, eso es esperable en el estado actual; lo importante es que siga mostrando progreso y termine con artefactos válidos.

---

## Uso básico

### 1. Descargar el dataset y entrenar el modelo

```bash
python -m entrenamiento.pipeline --modo clasificacion
```

Nota: el pipeline **no** descarga automáticamente el dataset. Si todavía no tiene el CSV en `datos/brutos/`, primero ejecute el descargador:

```bash
python -c "from entrenamiento.descargador_dataset import descargar_y_persistir; descargar_y_persistir()"
```

Alternativamente puede pasar la ruta al CSV con `--dataset datos/brutos/mi_csv.csv`. El comando anterior descargará el dataset CDC BRFSS 2015 desde UCI ML Repository y lo guardará en `datos/brutos/`.

Después de disponer del CSV, ejecute el pipeline para entrenar y generar artefactos:

- `modelos/modelo_diabetes_v1.joblib` — pipeline serializado listo para inferencia
- `reportes/metricas_sprint1.json` — JSON crudo con métricas de todos los modelos evaluados
- `reportes/metricas_sprint1.md` — tabla comparativa en Markdown generada desde el JSON crudo
- `reportes/curvas_<modelo>.png` — curvas ROC y Precision-Recall del mejor modelo

El pipeline acepta `--salida-reporte` para el JSON crudo y `--salida-reporte-legible` para el Markdown. Si no se pasa la lista de modelos con `--modelos`, se usan por defecto `svm`, `arbol`, `gbm` y `mlp`.

Argumentos disponibles:

| Argumento | Descripción | Ejemplo |
|---|---|---|
| `--modo` | `clasificacion` o `clustering` | `--modo clasificacion` |
| `--modelos` | Modelos a entrenar, separados por coma. Si se omite, usa el catálogo por defecto | `--modelos gbm,mlp` |
| `--dataset` | Ruta alternativa al CSV | `--dataset datos/brutos/mi_csv.csv` |
| `--salida-modelo` | Ruta de destino del `.joblib` | `--salida-modelo modelos/v2.joblib` |
| `--salida-reporte` | Ruta del JSON crudo generado por el pipeline | `--salida-reporte reportes/metricas_sprint1.json` |
| `--salida-reporte-legible` | Ruta opcional del Markdown legible | `--salida-reporte-legible reportes/metricas_sprint1.md` |

### 2. Levantar la API

```bash
uvicorn api.main:app --reload
```

La API inicia en `http://localhost:8000`. Si el modelo no existe, el servicio arranca en **modo degradado**: responde en `/salud` con `estado: degradado` y retorna HTTP 503 en `/predecir`.

### 3. Ejecutar el Dashboard Interactivo (Nuevo v2.0)

```bash
streamlit run dashboard_por_modelo.py
```

Acceder a: `http://localhost:8501`

**Características del dashboard:**
- **Página de Árbol de Decisión**: Feature importance nativo, interpretabilidad máxima (5 variables)
- **Página de GBM**: Feature importance de ensemble, análisis de árboles individuales (~12 variables)
- **Página de SVM**: Permutation importance (solución para "caja negra" del kernel trick)
- **Comparación visual**: Métricas clínicas, variables usadas, interpretabilidad

---

## Ejemplos de uso

### Verificar el estado del servicio

```bash
curl http://localhost:8000/salud
```

```json
{
  "estado": "operativo",
  "version": "0.1.0",
  "detalles": {
    "modelo_cargado": true,
    "ruta_modelo": "modelo_diabetes_v1.joblib",
    "timestamp_servidor": "2026-05-14T20:30:00+00:00"
  }
}
```

### Obtener una predicción de riesgo

```bash
curl -X POST http://localhost:8000/predecir \
  -H "Content-Type: application/json" \
  -d '{
    "presion_alta": 1,
    "colesterol_alto": 1,
    "chequeo_colesterol": 1,
    "imc": 34.0,
    "fumador": 0,
    "derrame_cerebral": 0,
    "enfermedad_corazon": 0,
    "actividad_fisica": 0,
    "consume_fruta": 0,
    "consume_verdura": 1,
    "consumo_alcohol_alto": 0,
    "tiene_cobertura_medica": 1,
    "sin_medico_por_costo": 0,
    "salud_general": 4,
    "salud_mental": 5,
    "salud_fisica": 10,
    "dificultad_caminar": 0,
    "sexo": 1,
    "edad": 8,
    "educacion": 4,
    "ingreso": 3
  }'
```

```json
{
  "categoria_riesgo": "alto",
  "confianza": 0.71,
  "version": "0.1.0",
  "tiempo_ms": 12,
  "advertencia": null
}
```

### Ejemplo con zona de incertidumbre

Cuando la probabilidad cae cerca de un umbral (±5%), la API emite una advertencia clínica:

```json
{
  "categoria_riesgo": "medio",
  "confianza": 0.64,
  "version": "0.1.0",
  "tiempo_ms": 9,
  "advertencia": "Resultado en zona de incertidumbre; requiere evaluación clínica."
}
```

### Usar el predictor directamente en Python

```python
import pandas as pd
from inferencia.predictor import PredictorDiabetes

predictor = PredictorDiabetes()
predictor.cargar_modelo()

entrada = pd.DataFrame([{
    "HighBP": 1, "HighChol": 1, "CholCheck": 1, "BMI": 34.0,
    "Smoker": 0, "Stroke": 0, "HeartDiseaseorAttack": 0,
    "PhysActivity": 0, "Fruits": 0, "Veggies": 1,
    "HvyAlcoholConsump": 0, "AnyHealthcare": 1, "NoDocbcCost": 0,
    "GenHlth": 4, "MentHlth": 5, "PhysHlth": 10,
    "DiffWalk": 0, "Sex": 1, "Age": 8, "Education": 4, "Income": 3
}])

resultado = predictor.predecir(entrada)
print(resultado)
# {'probabilidad': 0.71, 'clase': 1, 'version': '0.1.0', 'tiempo_ms': 12}
```

---

## Arquitectura y organización del código

```text
diasgnostico-pred/
├── api/
│   ├── config.py           # Reexporta constantes de config.py para la capa API
│   ├── esquemas.py         # Modelos Pydantic: DatosPaciente, RespuestaPrediccion, RespuestaSalud
│   └── main.py             # Endpoints FastAPI: /salud y /predecir
├── entrenamiento/
│   ├── cargador_datos.py   # Carga, limpieza, análisis de desbalance y persistencia Parquet
│   ├── comparador_modelos.py # Catálogo de modelos (SVM, árbol, GBM, MLP, K-Means) y comparación
│   ├── evaluador.py        # Métricas clínicas, curvas ROC/PR/calibración, tabla comparativa
│   ├── pipeline.py         # Orquestador CLI: split → entrenamiento → evaluación → serialización
│   └── preprocesador.py    # ColumnTransformer por tipo de variable (continua, binaria, ordinal)
├── inferencia/
│   └── predictor.py        # PredictorDiabetes: carga .joblib, valida columnas, mide latencia
├── modelos/
│   ├── modelo_diabetes_v2_optimizado.joblib  # Modelo final v2.0 (GBM + umbral óptimo)
│   └── umbral_optimo.json                  # Configuración umbral óptimo (0.2380)
├── datos/
│   ├── brutos/             # CSV fuente CDC BRFSS 2015 (excluido de git)
│   └── procesados/         # Dataset limpio en formato Parquet
├── reportes/               # Métricas JSON, tablas Markdown, gráficas PNG
├── docs/                   # Documentación técnica v2.0
│   ├── guias/             # Guías de uso (dashboard, inicio rápido)
│   ├── analisis/          # Análisis técnicos (umbral óptimo, resumen proyecto)
│   └── reportes/          # Reportes detallados (análisis umbral, comparativas)
├── notebooks/
│   └── 01_eda_regionalizado.ipynb  # EDA con contraste CDC ↔ ENSANUT 2022
├── pruebas/                # Suite de pruebas de contrato (API, cargador, predictor, preprocesador)
├── dashboard_por_modelo.py # Dashboard interactivo v2.0 (594 líneas)
├── config.py               # Fuente única de constantes: rutas, umbrales, columnas CDC, semilla
├── pyproject.toml          # Dependencias y configuración de pytest
└── .env.example            # Variables de entorno documentadas
```

## 🔬 Mejoras Técnicas v2.0

### 1. Optimización del Pipeline

**Problema identificado**: RBF-SVM con GridSearch tomaba 12+ horas
**Análisis de complejidad**:
- RBF-SVM: O(n²) por kernel trick + GridSearch con múltiples hiperparámetros
- LinearSVC: O(n) + sin GridSearch (hiperparámetros fijos)

**Solución implementada**:
```python
# Antes (entrenamiento/comparador_modelos.py)
"svm": {
    "estimador": SVC(probability=True, kernel='rbf', class_weight='balanced'),
    "grid": {
        "clasificador__C": [0.1, 1, 10],
        "clasificador__gamma": ["scale", "auto"],
    },
}

# Después (optimizado)
"linear_svc": {
    "estimador": CalibratedClassifierCV(
        LinearSVC(C=1.0, class_weight='balanced'),
        cv=5,
        method='isotonic'
    ),
    "grid_search": False,
}
```

**Resultado**: 11.4 minutos (98.5% mejora en tiempo de entrenamiento)

### 2. Entrenamiento Paralelo

**Implementación en entrenamiento/pipeline.py**:
```python
from joblib import Parallel, delayed

# Entrenamiento paralelo de 4 modelos
resultados = Parallel(
    n_jobs=-1,      # Usar todos los CPUs disponibles
    backend="loky", # Backend robusto para multiprocessing
    verbose=10
)(
    delayed(comparador.entrenar_clasificacion)(
        x_entrenamiento=x_ent,
        y_entrenamiento=y_ent,
        modelos_a_entrenar=[nombre_modelo],
    )
    for nombre_modelo in modelos_objetivo
)
```

**Resultado**: 4 modelos entrenados simultáneamente en 12 workers

### 3. Análisis de Umbral Óptimo

**Problema**: GBM seleccionado por ROC-AUC (0.8187) tenía sensibilidad 43.7% (inaceptable)
**Solución**: Análisis de curva ROC para identificar umbral óptimo

```python
# Análisis de curva ROC
fpr, tpr, thresholds = roc_curve(y_test, y_proba)

# Buscar umbral para sensibilidad ≥ 80%
objetivo_sensibilidad = 0.80
idx_optimo = np.where(tpr >= objetivo_sensibilidad)[0]

if len(idx_optimo) > 0:
    umbral_optimo = thresholds[idx_optimo[0]]
    # Resultado: 0.2380 (vs 0.5 default)
```

**Impacto clínico**: +330 pacientes con diabetes detectados por cada 10,000 tamizados

### 4. Interpretabilidad de Modelos

**Árbol de Decisión** (interpretabilidad máxima):
```python
importancia = clasificador.feature_importances_
# 5 variables usadas de 21 (24%)
```

**GBM** (interpretabilidad media):
```python
importancia_gbm = clasificador_gbm.feature_importances_
# ~12 variables usadas de 21 (57%)
```

**SVM** (interpretabilidad baja → permutation importance):
```python
from sklearn.inspection import permutation_importance

resultado = permutation_importance(
    modelo_svm, X_test, y_test,
    n_repeats=5, random_state=42
)
# Permite analizar importancia aunque SVM no tenga feature_importances_
```

**Capas del sistema:**

- `config.py` — Fuente única de verdad para todas las constantes. Ningún módulo define *magic strings*.
- `entrenamiento/` — Pipeline de datos y modelado. Todo lo que ocurre antes de serializar el modelo.
- `inferencia/` — Carga el artefacto serializado y ejecuta predicciones. No tiene dependencia de `entrenamiento/`.
- `api/` — Expone la inferencia como servicio HTTP. No conoce los detalles del entrenamiento.

---

## Tests y garantías de calidad

Las pruebas verifican contratos de interfaz, no implementaciones internas:

```bash
pytest                   # Ejecuta toda la suite
pytest -q --tb=short     # Salida compacta con trazas de error
```

| Archivo de prueba | Qué verifica |
|---|---|
| `pruebas/test_api.py` | Códigos HTTP, mapeo de campos, modo degradado |
| `pruebas/test_predictor.py` | Compatibilidad con modelos con y sin `predict_proba` |
| `pruebas/test_cargador.py` | Carga, limpieza, detección de desbalance, persistencia Parquet |
| `pruebas/test_preprocesador.py` | Ausencia de *data leakage*, columnas binarias sin escalar, orden de ordinales |

Los tests no requieren el dataset real ni un modelo entrenado; usan modelos simulados y datasets sintéticos.

---

## Arquitectura del contrato de datos

Los 21 campos públicos de la API usan nombres en español sin PII. Pydantic aplica rangos clínicamente plausibles y detecta incoherencias entre variables:

| Campo público | Columna CDC | Rango permitido |
|---|---|---|
| `presion_alta` | `HighBP` | 0 – 1 |
| `colesterol_alto` | `HighChol` | 0 – 1 |
| `imc` | `BMI` | 10.0 – 80.0 |
| `salud_general` | `GenHlth` | 1 – 5 |
| `salud_mental` | `MentHlth` | 0 – 30 |
| `salud_fisica` | `PhysHlth` | 0 – 30 |
| `edad` | `Age` | 1 – 13 (grupos etarios CDC) |
| `educacion` | `Education` | 1 – 6 |
| `ingreso` | `Income` | 1 – 8 |
| *(12 variables binarias restantes)* | — | 0 – 1 |

Regla de coherencia clínica: `salud_fisica ≥ 20` con `dificultad_caminar = 0` es rechazado con HTTP 422.

---

## Tecnologías y dependencias principales

- Python 3.11, scikit-learn 1.5, FastAPI 0.112, Pydantic v2
- Dataset: CDC BRFSS 2015 (UCI ML Repository, id=891, ~253 000 filas, 21 variables + objetivo binario)
- Serialización: `joblib` (pipeline completo preprocesador + estimador)
- Almacenamiento procesado: Apache Parquet vía `pyarrow`
- Servidor: Uvicorn (ASGI)

---

## Asunciones clave del diseño

- El dataset CDC BRFSS 2015 es válido como proxy de entrenamiento para población mexicana, siempre que se declare el sesgo distribucional en variables de comportamiento y contexto socioeconómico.
- La sensibilidad (recall de clase positiva) tiene mayor prioridad clínica que la precisión: un falso negativo tiene consecuencias más graves que un falso positivo.
- El pipeline completo (preprocesador + estimador) se serializa como una sola unidad para garantizar que la transformación en inferencia sea idéntica a la del entrenamiento.
- La API puede operar en modo degradado sin modelo disponible; los errores de modelo nunca derriban el servidor.
- Ningún endpoint expone datos personales identificables (PII).

---

## Limitaciones conocidas

- El modelo está entrenado en datos de EE. UU. (CDC BRFSS 2015); su calibración puede ser subóptima para población mexicana sin recalibración local.
- El umbral de decisión predeterminado (`bajo < 0.33`, `alto ≥ 0.66`) está ajustado para la distribución CDC; para despliegue en contexto IMSS se recomienda reducir el umbral inferior a 0.25.
- El dataset completo pesa ~50 MB; la descarga inicial requiere conexión a internet y puede tomar varios minutos.
- El modo de clustering (`--modo clustering`) usa K-Means base y no está integrado al pipeline de inferencia en la versión actual.
- No incluye autenticación por API Key ni *rate limiting* en la versión actual (pendiente Sprint 4).

---

## Roadmap y versiones futuras

El proyecto sigue una metodología en espiral de 5 sprints. Estado actual:

| Sprint | Objetivo | Estado |
|---|---|---|
| Sprint 1 | Arquitectura base y contratos de interfaz | ✅ Completo |
| Sprint 2 | Pipeline de datos real y modelos supervisados | ✅ Completo v2.0 |
| Sprint 3 | Fenotipado metabólico (K-Means) y dashboard Streamlit | ✅ Dashboard completo v2.0 |
| Sprint 4 | Reporte académico, Docker, CI/CD | ⚠️ Pendiente |
| Sprint 5 | Observabilidad, endurecimiento y documentación final | ⚠️ Pendiente |

### v2.0 - Completado (Pipeline Optimizado + Umbral Óptimo)

**Componentes principales:**
- ✅ Pipeline optimizado (11.4 minutos vs 12+ horas)
- ✅ GBM con umbral óptimo (sensibilidad 80.0%)
- ✅ Dashboard interactivo completo (3 modelos)
- ✅ Documentación técnica exhaustiva
- ✅ Análisis de interpretabilidad completo

**Archivos clave v2.0:**
- `entrenamiento/pipeline.py` - Pipeline optimizado con paralelización
- `entrenamiento/comparador_modelos.py` - LinearSVC reemplazando RBF-SVM
- `dashboard_por_modelo.py` - Dashboard interactivo (594 líneas)
- `modelos/modelo_diabetes_v2_optimizado.joblib` - Modelo final
- `modelos/umbral_optimo.json` - Configuración umbral óptimo
- `docs/analisis/RESUMEN_FINAL_PROYECTO.md` - Resumen ejecutivo
- `docs/reportes/analisis_umbral_optimo.md` - Análisis técnico completo

Para el detalle de tickets y dependencias, consultar `docs/ROADMAP.md`.

Para la explicación por modelo, consultar [docs/implementacion_modelos/README.md](docs/implementacion_modelos/README.md).

## 📚 Documentación v2.0

**Guías de uso:**
- [Inicio Rápido](docs/guias/INICIO_RAPIDO.md) - Guía rápida de uso del sistema
- [Dashboard](docs/guias/README_DASHBOARD.md) - Guía completa del dashboard interactivo
- [Proceso Metodológico](docs/guias/proceso_analisis_explicado.md) - Metodología detallada

**Análisis técnicos:**
- [Resumen del Proyecto](docs/analisis/RESUMEN_FINAL_PROYECTO.md) - Resumen ejecutivo completo
- [Enfoque Corregido](docs/analisis/ENFOQUE_CORREGIDO.md) - Correcciones del enfoque inicial

**Reportes detallados:**
- [Análisis de Umbral Óptimo](docs/reportes/analisis_umbral_optimo.md) - Análisis técnico completo del umbral
- [Métricas Finales](reportes/metricas_v2_final.md) - Reporte legible de métricas

## 🎯 Para Producción

### Configuración del Modelo v2.0

```json
{
  "umbral_optimo": 0.2380,
  "sensibilidad": 0.80,
  "especificidad": 0.69,
  "roc_auc": 0.8187,
  "justificacion": "Ajustado para sensibilidad≥80% en contexto de tamizaje clínico de diabetes"
}
```

### Archivos Necesarios

- `modelos/modelo_diabetes_v2_optimizado.joblib` - Pipeline GBM completo (10.2 MB)
- `modelos/umbral_optimo.json` - Configuración del umbral óptimo

### Uso en Producción

```python
from inferencia.predictor import PredictorDiabetes
from pathlib import Path

# Cargar modelo v2.0
predictor = PredictorDiabetes(Path("modelos/modelo_diabetes_v2_optimizado.joblib"))
predictor.cargar_modelo()

# Predecir con umbral óptimo
datos_paciente = {
    'HighBP': 1,
    'HighChol': 1,
    'BMI': 35,
    'Age': 9,
    # ... resto de variables
}

# Usar umbral óptimo (0.2380)
resultado = predictor.predecir_con_umbral(
    datos_paciente,
    umbral=0.2380
)
```

---

## Licencia

MIT License. Permite usar, copiar, modificar y distribuir el código para cualquier propósito, incluyendo uso comercial, siempre que se mantenga el aviso de copyright original.

Este proyecto usa datos públicos del CDC BRFSS 2015 distribuidos por UCI Machine Learning Repository bajo términos de uso abierto para investigación.
