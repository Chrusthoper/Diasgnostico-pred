# Reporte legible de clasificación

**Fecha de generación:** 20260518_053353
**Modelo ganador:** arbol
**Origen crudo:** reportes/arbol_completo.json

## Resumen ejecutivo
- Se compararon 1 modelos supervisados con el mismo conjunto de prueba.
- El mejor desempeño global fue de **0.8011 ROC-AUC**.
- La prevalencia de clase positiva observada fue **0.1393**.
- El desbalance se aproximó a una razón de **6.18:1**.

## Tabla comparativa
| nombre_modelo | roc_auc | pr_auc | sensibilidad | especificidad | f1_clase_positiva | brier_score | accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- |
| arbol | 0.8011 | 0.3632 | 0.7698 | 0.6862 | 0.4152 | 0.1876 | 0.6978 |

## Interpretación clínica
El modelo **arbol** concentra el mejor balance observado: ROC-AUC 0.8011, PR-AUC 0.3632, sensibilidad 0.7698, especificidad 0.6862 y Brier Score 0.1876. En un contexto de tamizaje clínico, esto sugiere que el modelo ordena correctamente el riesgo y mantiene una calibración razonable para priorización, aunque la sensibilidad debe revisarse antes de un despliegue operativo.

## Nota operativa
Este reporte se sintetiza a partir de un JSON crudo generado por el pipeline. Los artefactos crudos se mantienen fuera del repositorio para evitar versionar salidas volátiles.
