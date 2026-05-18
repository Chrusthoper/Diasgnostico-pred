# Reporte legible de clasificación

**Fecha de generación:** 20260518_044706
**Modelo ganador:** svm
**Origen crudo:** reportes/prueba.json

## Resumen ejecutivo
- Se compararon 1 modelos supervisados con el mismo conjunto de prueba.
- El mejor desempeño global fue de **0.8078 ROC-AUC**.
- La prevalencia de clase positiva observada fue **0.2210**.
- El desbalance se aproximó a una razón de **3.52:1**.

## Tabla comparativa
| nombre_modelo | roc_auc | pr_auc | sensibilidad | especificidad | f1_clase_positiva | brier_score | accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- |
| svm | 0.8078 | 0.4870 | 0.0227 | 1.0000 | 0.0444 | 0.1418 | 0.7850 |

## Interpretación clínica
El modelo **svm** concentra el mejor balance observado: ROC-AUC 0.8078, PR-AUC 0.4870, sensibilidad 0.0227, especificidad 1.0000 y Brier Score 0.1418. En un contexto de tamizaje clínico, esto sugiere que el modelo ordena correctamente el riesgo y mantiene una calibración razonable para priorización, aunque la sensibilidad debe revisarse antes de un despliegue operativo.

## Nota operativa
Este reporte se sintetiza a partir de un JSON crudo generado por el pipeline. Los artefactos crudos se mantienen fuera del repositorio para evitar versionar salidas volátiles.
