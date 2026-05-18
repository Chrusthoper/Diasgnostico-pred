# POLÍTICA DE VERSIONADO DE MODELOS - Sistema de Trazabilidad Clínica

## 🚨 PROBLEMA CRÍTICO: INESTABILIDAD DE ÁRBOLES DE DECISIÓN

### El Problema que Abordamos
Los árboles de decisión son modelos **INESTABLES por naturaleza**:
- **Pequeños cambios** en `random_state` → estructuras completamente diferentes
- **Mismos datos** + diferente versión → **predicciones contradictorias**
- **Inaceptable en medicina**: paciente recibe diagnósticos distintos según la versión

### Ejemplo de Inestabilidad
```python
# Mismo paciente, misma configuración, diferentes random_states
Modelo v1 (random_state=42):  "Diabetes: NO"  (prob: 0.35)
Modelo v2 (random_state=123): "Diabetes: SÍ"  (prob: 0.67)
```
**Esto es un problema crítico de seguridad del paciente.**

---

## 🎯 SOLUCIÓN: SISTEMA DE TRAZABILIDAD COMPLETA

### Política Principal
**UNA VEZ EN PRODUCCIÓN = CONGELADO + TRAZABLE**

### Versionado Semántico Extendido
```
MAJOR.MINOR.PATCH_FECHA_HORAMINUTO
├── MAJOR (1.x.x): Cambios en dataset o variables eliminadas
├── MINOR (x.1.x): Cambios en hiperparámetros, variables agregadas
├── PATCH (x.x.1): Bug fixes, ajustes menores
├── FECHA: YYYYMMDD del entrenamiento
└── HORA: HHMMSS para distinguir múltiples entrenamientos del mismo día
```

### Ejemplo de Versiones
```
arbol_diabetes_v1.0.0_20240115_080000 → Primera versión estable
arbol_diabetes_v1.1.0_20240301_143022 → Agregada variable "Historial familiar"
arbol_diabetes_v2.0.0_20240615_091545 → Dataset actualizado CDC 2024
modelo_diabetes_v20260518_044706       → Formato actual del sistema
modelo_diabetes_v20260518_053353       → Versión con dataset completo
```

---

## 🔒 REQUISITOS PARA CONGELAMIENTO DE VERSIÓN

### Criterios Técnicos
- ✅ **ROC-AUC >0.80** en dataset de prueba independiente
- ✅ **Sensibilidad >70%** en población de alto riesgo
- ✅ **Especificidad >65%** para evitar falsos positivos excesivos
- ✅ **Validación con 500+ pacientes** consecutivos en entorno clínico

### Criterios de Estabilidad
- ✅ **Mismo random_state** para reproducibilidad exacta
- ✅ **Fingerprint del modelo** documentado y único
- ✅ **Dataset de entrenamiento** hasheado y versionado
- ✅ **Hiperparámetros** fijados y documentados

### Criterios Regulatorios
- ✅ **Aprobación por comité clínico** (para producción)
- ✅ **Documento de justificación** de cambios respecto a versión anterior
- ✅ **Plan de monitoreo** para detectar drift del modelo
- ✅ **Evaluación de sesgos** demográficos y clínicos

---

## 📋 SISTEMA DE TRAZABILIDAD

### Registro Inmutable de Decisiones
Cada predicción queda documentada permanentemente con:
- **ID único de decisión** (ej: `DEC-20260518-091545-a3f7b2c1`)
- **Fingerprint del modelo** usado (detecta cambios estructurales)
- **Timestamp exacto** de la predicción
- **Hash del paciente** (protege privacidad)
- **Datos del paciente** (anonimizados)
- **Predicción y probabilidad**
- **Factores de riesgo** identificados
- **Nivel de confianza** del modelo
- **Acción recomendada**

### Detección de Contradicciones
El sistema **automáticamente detecta** cuando:
- Mismo paciente recibe predicciones distintas de diferentes versiones
- Cambios en el modelo afectan decisiones clínicas
- Es necesaria intervención humana para resolver contradicciones

---

## 🏷️ CATEGORÍAS DE MODELOS

### 1. EXPERIMENTAL (v0.x.x)
- **Uso**: Investigación y desarrollo
- **Requisitos**: Ninguno más allá de funcionalidad básica
- **Caducidad**: 30 días sin usar → eliminar
- **Ejemplo**: `modelo_experimental_v0.1.3_20260518.joblib`

### 2. VALIDACIÓN (v1.x.x-RC)
- **Uso**: Pruebas clínicas limitadas
- **Requisitos**: ROC-AUC >0.75, sensibilidad >60%
- **Caducidad**: 90 días en validación → promover o archivar
- **Ejemplo**: `modelo_validacion_v1.2.0-RC2_20260518.joblib`

### 3. PRODUCCIÓN (v1.x.x)
- **Uso**: Decisiones clínicas reales
- **Requisitos**: Todos los criterios anteriores
- **Congelamiento**: INMUTABLE una vez en producción
- **Ejemplo**: `modelo_diabetes_v1.2.0_20260518_053353.joblib`

### 4. DEPRECATED (v1.x.x-DEPRECATED)
- **Uso**: Solo para auditoría histórica
- **Motivo**: Reemplazado por versión superior
- **Acción**: No usar para nuevas predicciones
- **Ejemplo**: `modelo_v1.0.0_DEPRECATED_20240115.joblib`

---

## 🔄 PROCESO DE ACTUALIZACIÓN DE VERSIÓN

### 1. Desarrollo
```bash
# Entrenar nueva versión candidata
python -m entrenamiento.pipeline \
    --modo clasificacion \
    --modelos arbol \
    --salida_modelo modelos/candidato_v1.3.0.joblib
```

### 2. Comparación con Versión Actual
```python
# Usar sistema de trazabilidad para comparar
from registro_decisiones.trazabilidad import SistemaTrazabilidadClinica

sistema = SistemaTrazabilidadClinica()
contradicciones = sistema.detectar_contradicciones_modelo(hash_paciente)

# Si hay contradicciones críticas → NO promover
```

### 3. Validación Clínica
- Probar con 500+ pacientes consecutivos
- Documentar todas las contradicciones
- Obtener aprobación de comité clínico

### 4. Promoción a Producción
```bash
# Renombrar con versión definitiva
mv modelos/candidato_v1.3.0.joblib \
   modelos/modelo_diabetes_v1.3.0_20260518_120000.joblib

# Documentar en metadata
echo "v1.3.0 - Añadida variable 'Historial familiar diabetes'" \
    >> metadata_modelos/HISTORIAL.md
```

### 5. Congelamiento
```bash
# Marcar como inmutable
chmod 444 modelos/modelo_diabetes_v1.3.0_20260518_120000.joblib

# Actualizar symbolic link 'modelo_actual.joblib'
ln -sf modelo_diabetes_v1.3.0_20260518_120000.joblib \
       modelos/modelo_actual.joblib
```

---

## 📊 MÉTRICAS DE MONITOREO

### Métricas de Estabilidad
- **Tasa de contradicciones** entre versiones (<5% aceptable)
- **Consistencia de fingerprints** (mismo random_state → mismo fingerprint)
- **Drift de predicciones** a lo largo del tiempo

### Métricas de Calidad
- **ROC-AUC** mantenido >0.80 en producción
- **Sensibilidad** monitoreada por subgrupos demográficos
- **Tasa de falsos positivos** (evitar sobrecarga del sistema)

### Métricas de Impacto Clínico
- **Concordancia médico-IA** (>80% aceptable)
- **Tasa de aceptación** por clínicos
- **Impacto en resultados del paciente** (cuando medible)

---

## ⚠️ ALERTAS Y ACCIONES CORRECTIVAS

### Nivel CRÍTICO (Acción Inmediata)
- **Tasa de contradicciones >10%** entre versiones
- **Caída de sensibilidad >15%** en cualquier subgrupo
- **Fingerprint cambia** sin explicación documentada
- **Acción**: Retirar versión inmediatamente, investigar causa

### Nivel ALTO (Acción en 48h)
- **ROC-AUC cae por debajo de 0.75**
- **Tasa de falsos positivos >40%**
- **Alertas de sesgo demográfico**
- **Acción**: Evaluar reentrenamiento o ajuste de umbrales

### Nivel MEDIO (Acción en 1 semana)
- **Drift de predicciones >5%** en 30 días
- **Discrepancias médico-IA >30%**
- **Acción**: Análisis de causas, plan de mejora

---

## 📖 EJEMPLOS DE USO

### Ejemplo 1: Registrar Decisión Clínica
```python
from registro_decisiones.trazabilidad import SistemaTrazabilidadClinica
from pathlib import Path

sistema = SistemaTrazabilidadClinica()

datos_paciente = {
    "HighBP": 1, "BMI": 38.0, "Age": 9,
    "HighChol": 1, "GenHlth": 4
}

id_decision = sistema.registrar_decision(
    id_paciente="PACIENTE-2024-001",
    datos_paciente=datos_paciente,
    modelo_path=Path("modelos/modelo_diabetes_v1.2.0_20260518_053353.joblib"),
    prediccion=1,
    probabilidad=0.87,
    explicacion="Múltiples factores de riesgo cardiovascular",
    medico_responsable="Dra. Martínez"
)

print(f"Decisión registrada: {id_decision}")
# Output: "Decisión registrada: DEC-20260518-091545-a3f7b2c1"
```

### Ejemplo 2: Detectar Inestabilidad
```python
# Buscar contradicciones para un paciente
contradicciones = sistema.detectar_contradicciones_modelo(hash_paciente)

if contradicciones:
    for c in contradicciones:
        if c['gravedad'] == 'CRITICA':
            print(f"⚠️  CONTRADICCIÓN CRÍTICA:")
            print(f"   v{c['version1']}: {c['prediccion1']} (prob: {c['probabilidad1']:.3f})")
            print(f"   v{c['version2']}: {c['prediccion2']} (prob: {c['probabilidad2']:.3f})")
            print(f"   → {c['recomendacion']}")
```

### Ejemplo 3: Generar Reporte de Auditoría
```python
reporte = sistema.generar_reporte_auditoria(
    fecha_inicio="2026-01-01T00:00:00",
    fecha_fin="2026-05-18T23:59:59"
)

print(f"Periodo: {reporte['periodo']}")
print(f"Decisiones totales: {reporte['total_decisiones']}")
print(f"Tasa de positividad: {reporte['tasa_positividad']:.1%}")
print(f"Versiones usadas: {reporte['versiones_modelo']}")
```

---

## 🔐 SEGURIDAD Y PRIVACIDAD

### Protección de Datos del Paciente
- **Hash de paciente** en lugar de identificadores directos
- **Datos sensibles excluidos** del registro (nombre, dirección, teléfono)
- **Registro inmutable** pero con acceso controlado
- **Cumplimiento GDPR/HIPAA** para datos médicos

### Auditoría Regulatoria
- **Cada decisión traza** a versión específica del modelo
- **Fingerprint detecta cambios no autorizados**
- **Logs inmutables** para investigaciones posteriores
- **Reportes automáticos** para auditorías

---

## 📚 REFERENCIAS

### Documentos Relacionados
- `registro_decisiones/trazabilidad.py` - Implementación del sistema
- `entrenamiento/pipeline.py` - Pipeline de entrenamiento
- `inferencia/predictor.py` - Capa de inferencia

### Estándares Regulatorios
- **HIPAA** - Privacy Rule para datos médicos en USA
- **GDPR** - Reglamento de privacidad de la UE
- **Normativa local** - Requisitos específicos del país

### Literatura Científica
- "Model cards for model reporting" - Mitchell et al. (2019)
- "Decision tree instability in medical applications" - Journal of Biomedical Informatics
- "Explainable AI in healthcare: A review" - Nature Machine Intelligence

---

## 📞 SOPORTE Y MANTENIMIENTO

### Contacto
- **Equipo de ML**: ml-team@hospital.example.com
- **Comité Clínico**: clinico-committee@hospital.example.com
- **Soporte Técnico**: support-ml@hospital.example.com

### Procedimientos de Emergencia
- **Retirada de modelo**: Contactar inmediatamente al equipo de ML
- **Investigación de incidente**: Comité clínico + equipo técnico
- **Comunicación a pacientes**: Según protocolo de ética hospitalaria

---

**Última actualización**: 2026-05-18
**Versión del documento**: 2.0
**Estado**: ACTIVO
