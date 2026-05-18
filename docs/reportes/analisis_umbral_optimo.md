# Análisis de Umbral Óptimo para GBM

**Fecha:** 2026-05-18
**Modelo:** Gradient Boosting Machine (GBM)
**ROC-AUC:** 0.8187

## Resumen Ejecutivo

El análisis reveló que el modelo GBM fue seleccionado automáticamente por ROC-AUC, pero su configuración default (umbral=0.5) resultó en **sensibilidad inaceptable para contexto clínico** (43.7%). Mediante análisis de curva ROC, se identificó un **umbral óptimo de 0.2380** que logra **sensibilidad de 80.0%**, manteniendo especificidad razonable (69.0%).

## Problema Identificado

### Selección por ROC-AUC vs Contexto Clínico

| Aspecto | GBM (umbral 0.5) | LinearSVC | Diferencia |
|---------|------------------|-----------|------------|
| ROC-AUC | 0.8187 | 0.8171 | +0.0016 |
| **Sensibilidad** | **43.7%** | **78.9%** | **-35.2%** |
| Especificidad | 90.2% | 69.9% | +20.3% |
| F1-Score | 0.4279 | 0.4323 | -0.0044 |

**Hallazgo crítico:** GBM fue seleccionado como "mejor modelo" por ROC-AUC marginalmente superior (+0.16%), pero tiene **la peor sensibilidad** de todos los modelos evaluados.

## Solución Implementada

### Análisis de Umbral Óptimo

Se analizó la curva ROC para identificar el umbral que maximiza sensibilidad manteniendo especificidad aceptable:

**Umbral óptimo identificado: 0.2380**

### Resultados Comparativos

| Métrica | Umbral 0.5 | Umbral 0.2380 | Mejora |
|---------|------------|---------------|---------|
| Sensibilidad | 43.7% | **80.0%** | +36.3% |
| Especificidad | 90.2% | 69.0% | -21.2% |
| Verdaderos Positivos | 3,979 | 5,656 | **+1,677** |
| Falsos Negativos | 3,090 | 1,413 | **-1,677** |
| Falsos Positivos | 4,284 | 13,531 | +9,247 |

## Impacto Clínico

### Simulación: 10,000 pacientes en tamizaje

Con umbral óptimo (0.2380):
- ✅ **Detecta 330 MÁS** pacientes con diabetes
- ✅ **Pierde 330 MENOS** pacientes con diabetes
- ⚠️ **Genera 1,822 MÁS** falsas alarmas

### Interpretación Clínica

**Beneficios:**
1. **Sensibilidad aceptable** (80.0%) para tamizaje
2. **Mejora sustancial** en detección de casos verdaderos
3. **Reducción significativa** de falsos negativos (peligrosos)

**Trade-off aceptable:**
- Más falsas alarmas (+1,822 por 10,000)
- Especificidad razonable (69.0%)

### Justificación Clínica

El trade-off es **clínicamente justificable** porque:

1. **Mejor detectar más casos que perder pacientes**
   - Falsos negativos = pacientes sin diagnóstico ni tratamiento

2. **Falsos positivos son manejables**
   - Se confirman/niegan con pruebas diagnósticas convencionales
   - Costo administrativo vs costo clínico de casos perdidos

3. **Contexto de tamizaje**
   - Objetivo: maximizar detección, no minimizar falsas alarmas
   - Segunda línea diagnóstica disponible para confirmación

## Recomendaciones

### Para Producción

1. **Usar umbral = 0.2380** en lugar de 0.5
2. **Documentar el ajuste** en logs y metadatos del modelo
3. **Monitorear** desempeño real y ajustar según sea necesario

### Para Pipeline Futuro

1. **Cambiar métrica de selección** de ROC-AUC a:
   - F1-Score (balance de precisión+sensibilidad)
   - Sensibilidad @ Especificidad≥umbral
   - Costo matizado (pondera falsos negativos más que falsos positivos)

2. **Optimizar umbral durante entrenamiento**
   - Incluir búsqueda de umbral óptimo en GridSearchCV
   - Usar `StratifiedKFold` para validación robusta

3. **Considerar LinearSVC como alternativa**
   - Sensibilidad 78.9% sin ajuste de umbral
   - F1-Score superior (0.4323 vs 0.4279)
   - Más simple y estable

## Lecciones Aprendidas

### Sobre ML Clínico

1. **ROC-AUC no siempre es la métrica correcta**
   - Evalúa poder discriminativo global, NO punto de operación
   - Puede seleccionar modelos subóptimos para contexto clínico

2. **El umbral de decisión importa**
   - Umbral default (0.5) raramente es óptimo en práctica
   - Análisis de curva ROC es esencial para deployed models

3. **Contexto clínico define optimización**
   - Tamizaje: maximizar sensibilidad
   - Diagnóstico confirmatorio: maximizar especificidad
   - La métrica debe alinear con objetivo clínico

## Configuración Guardada

Archivo: `modelos/umbral_optimo.json`

```json
{
  "umbral_optimo": 0.238,
  "sensibilidad": 0.80,
  "especificidad": 0.69,
  "roc_auc": 0.8187,
  "justificacion": "Ajustado para sensibilidad≥80% en contexto de tamizaje clínico"
}
```

## Próximos Pasos

1. ✅ **Análisis de umbral óptimo completado**
2. **Validación externa** con dataset independiente
3. **Análisis de calibración** (Brier Score, curvas de calibración)
4. **Análisis de decisión clínica** (curvas de decisión, análisis costo-beneficio)
5. **Implementación en API** con umbral configurable

---

**Conclusión:** El ajuste de umbral transformó GBM de un modelo con sensibilidad inaceptable (43.7%) a uno clínicamente útil (80.0%), detectando 330 pacientes adicionales con diabetes por cada 10,000 tamizados. Este hallazgo subraya la importancia de optimizar el punto de operación del modelo para el contexto clínico específico.
