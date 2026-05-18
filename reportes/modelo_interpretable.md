# Reporte legible de clasificación

**Fecha de generación:** 20260518_045200
**Modelo ganador:** gbm
**Origen crudo:** reportes/modelo_interpretable.json

## Resumen ejecutivo
- Se compararon 2 modelos supervisados con el mismo conjunto de prueba.
- El mejor desempeño global fue de **0.7002 ROC-AUC**.
- La prevalencia de clase positiva observada fue **0.2210**.
- El desbalance se aproximó a una razón de **3.52:1**.

## Tabla comparativa
| nombre_modelo | roc_auc | pr_auc | sensibilidad | especificidad | f1_clase_positiva | brier_score | accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- |
| gbm | 0.7002 | 0.3776 | 0.2727 | 0.9167 | 0.3478 | 0.1662 | 0.7750 |
| arbol | 0.6833 | 0.3481 | 0.8182 | 0.4615 | 0.4390 | 0.2251 | 0.5400 |

## Interpretación clínica
El modelo **gbm** concentra el mejor balance observado: ROC-AUC 0.7002, PR-AUC 0.3776, sensibilidad 0.2727, especificidad 0.9167 y Brier Score 0.1662. En un contexto de tamizaje clínico, esto sugiere que el modelo ordena correctamente el riesgo y mantiene una calibración razonable para priorización, aunque la sensibilidad debe revisarse antes de un despliegue operativo.

## Nota operativa
Este reporte se sintetiza a partir de un JSON crudo generado por el pipeline. Los artefactos crudos se mantienen fuera del repositorio para evitar versionar salidas volátiles.
