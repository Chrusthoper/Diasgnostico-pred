# Reporte legible de clasificación

**Fecha de generación:** 20260518_062710
**Modelo ganador:** linear_svc
**Origen crudo:** reportes/metricas_prueba.json

## Resumen ejecutivo
- Se compararon 4 modelos supervisados con el mismo conjunto de prueba.
- El mejor desempeño global fue de **0.7852 ROC-AUC**.
- La prevalencia de clase positiva observada fue **0.2210**.
- El desbalance se aproximó a una razón de **3.52:1**.

## Tabla comparativa
| nombre_modelo | roc_auc | pr_auc | sensibilidad | especificidad | f1_clase_positiva | brier_score | accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- |
| linear_svc | 0.7852 | 0.4353 | 0.8409 | 0.5897 | 0.5103 | 0.1962 | 0.6450 |
| mlp | 0.7398 | 0.3932 | 0.6136 | 0.7051 | 0.4615 | 0.2027 | 0.6850 |
| gbm | 0.7107 | 0.3685 | 0.2727 | 0.9038 | 0.3380 | 0.1679 | 0.7650 |
| arbol | 0.6955 | 0.3519 | 0.7955 | 0.6026 | 0.4965 | 0.2021 | 0.6450 |

## Interpretación clínica
El modelo **linear_svc** concentra el mejor balance observado: ROC-AUC 0.7852, PR-AUC 0.4353, sensibilidad 0.8409, especificidad 0.5897 y Brier Score 0.1962. En un contexto de tamizaje clínico, esto sugiere que el modelo ordena correctamente el riesgo y mantiene una calibración razonable para priorización, aunque la sensibilidad debe revisarse antes de un despliegue operativo.

## Nota operativa
Este reporte se sintetiza a partir de un JSON crudo generado por el pipeline. Los artefactos crudos se mantienen fuera del repositorio para evitar versionar salidas volátiles.
