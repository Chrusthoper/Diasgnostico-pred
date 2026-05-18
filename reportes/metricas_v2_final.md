# Reporte legible de clasificación

**Fecha de generación:** 20260518_063913
**Modelo ganador:** gbm
**Origen crudo:** reportes/metricas_v2_final.json

## Resumen ejecutivo
- Se compararon 4 modelos supervisados con el mismo conjunto de prueba.
- El mejor desempeño global fue de **0.8187 ROC-AUC**.
- La prevalencia de clase positiva observada fue **0.1393**.
- El desbalance se aproximó a una razón de **6.18:1**.

## Tabla comparativa
| nombre_modelo | roc_auc | pr_auc | sensibilidad | especificidad | f1_clase_positiva | brier_score | accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- |
| gbm | 0.8187 | 0.4048 | 0.4371 | 0.9019 | 0.4279 | 0.1116 | 0.8371 |
| linear_svc | 0.8171 | 0.3915 | 0.7891 | 0.6987 | 0.4323 | 0.1801 | 0.7113 |
| mlp | 0.8000 | 0.3713 | 0.5383 | 0.8409 | 0.4270 | 0.1331 | 0.7987 |
| arbol | 0.7885 | 0.3326 | 0.6367 | 0.7772 | 0.4226 | 0.1641 | 0.7576 |

## Interpretación clínica
El modelo **gbm** concentra el mejor balance observado: ROC-AUC 0.8187, PR-AUC 0.4048, sensibilidad 0.4371, especificidad 0.9019 y Brier Score 0.1116. En un contexto de tamizaje clínico, esto sugiere que el modelo ordena correctamente el riesgo y mantiene una calibración razonable para priorización, aunque la sensibilidad debe revisarse antes de un despliegue operativo.

## Nota operativa
Este reporte se sintetiza a partir de un JSON crudo generado por el pipeline. Los artefactos crudos se mantienen fuera del repositorio para evitar versionar salidas volátiles.
