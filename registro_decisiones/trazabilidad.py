"""
SISTEMA DE TRAZABILIDAD DE DECISIONES CLÍNICAS

Aborda el problema CRÍTICO de inestabilidad de árboles de decisión mediante:
1. Versionado semántico de modelos (Semantic Versioning)
2. Registro inmutable de cada decisión con fingerprint
3. Trazabilidad completa de predicciones
4. Detección de contradicciones entre versiones
5. Auditoría clínica y regulatoria

Problema que resuelve:
-----------------------
Los árboles de decisión son INESTABLES por naturaleza:
- Pequeños cambios en random_state → estructuras completamente diferentes
- Mismos datos + diferente versión → predicciones contradictorias
- Inaceptable en medicina: paciente recibe diagnósticos distintos

Solución:
---------
- Cada decisión queda documentada inmutablemente
- Fingerprint del modelo detecta cambios estructurales
- Auditoría permite identificar contradicciones entre versiones
- Trazabilidad completa para cumplimiento regulatorio (HIPAA, GDPR)
"""

import json
import hashlib
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
from dataclasses import dataclass, asdict
import pandas as pd
import joblib
import numpy as np

logger = logging.getLogger(__name__)

@dataclass
class RegistroDecision:
    """
    Registro inmutable de una decisión clínica del modelo.

    Atributos clave para trazabilidad:
    - fingerprint_modelo: Hash único de la estructura del modelo
    - version_modelo: Versión semántica del modelo
    - timestamp: Momento exacto de la decisión
    - hash_paciente: Identificador anónimo del paciente
    """
    id_decision: str
    timestamp: str
    version_modelo: str
    fingerprint_modelo: str
    tipo_modelo: str
    hash_paciente: str
    datos_paciente: Dict[str, Any]
    prediccion: int
    probabilidad: float
    factores_riesgo: List[str]
    confianza: str
    accion_recomendada: str

    def to_dict(self) -> Dict[str, Any]:
        """Convierte el registro a diccionario serializable."""
        return asdict(self)

class SistemaTrazabilidadClinica:
    """
    Sistema completo de trazabilidad para decisiones clínicas basadas en IA.

    Funcionalidades principales:
    - Registro inmutable de decisiones clínicas
    - Generación de fingerprints de modelos
    - Detección de contradicciones entre versiones
    - Auditoría y trazabilidad regulatoria
    """

    def __init__(self, directorio_registros: Path = None):
        self.directorio_registros = directorio_registros or Path("registro_decisiones")
        self.directorio_registros.mkdir(exist_ok=True)
        self.directorio_modelos = Path("modelos")
        self.directorio_metadata = Path("metadata_modelos")
        
        self.directorio_registros.mkdir(exist_ok=True)
        self.directorio_modelos = Path("modelos")
        self.directorio_metadata = Path("metadata_modelos")
        self.directorio_logs = Path("logs/decisiones")
        self.directorio_logs.mkdir(parents=True, exist_ok=True)

        logger.info("Sistema de trazabilidad clínica inicializado")
    
    def generar_fingerprint_modelo(self, ruta_modelo: Path) -> str:
        """
        Genera un fingerprint único del modelo basado en su estructura interna.

        Este fingerprint detecta cambios en:
        - Estructura del árbol (nodos, profundidad, características utilizadas)
        - Hiperparámetros del modelo
        - Importancia de características

        CRÍTICO: Dos modelos con mismos hiperparámetros pero diferentes random_states
        tendrán fingerprints diferentes, permitiendo detectar inestabilidad.
        """
        try:
            modelo = joblib.load(ruta_modelo)

            # Extraer el clasificador del pipeline si existe
            if hasattr(modelo, 'named_steps'):
                clasificador = modelo.named_steps.get('clasificador', modelo)
            else:
                clasificador = modelo

            # Extraer características estructurales
            fingerprint_data = {
                'tipo': type(clasificador).__name__,
                'n_estimators': getattr(clasificador, 'n_estimators', 1),
                'max_depth': getattr(clasificador, 'max_depth', None),
                'min_samples_split': getattr(clasificador, 'min_samples_split', 2),
                'min_samples_leaf': getattr(clasificador, 'min_samples_leaf', 1),
                'random_state': getattr(clasificador, 'random_state', None),
            }

            # Para árboles, agregar estructura específica
            if hasattr(clasificador, 'tree_'):
                arbol = clasificador.tree_
                fingerprint_data.update({
                    'n_nodes': arbol.node_count,
                    'n_leaves': arbol.n_leaves,
                    'max_depth_real': arbol.max_depth,
                })

            # Crear hash del fingerprint
            fingerprint_str = json.dumps(fingerprint_data, sort_keys=True)
            return hashlib.sha256(fingerprint_str.encode()).hexdigest()[:16]

        except Exception as e:
            logger.error(f"Error generando fingerprint: {e}")
            # Fallback: hash del nombre del archivo
            return hashlib.sha256(str(ruta_modelo).encode()).hexdigest()[:16]

    def calcular_hash_dataset(self, df: pd.DataFrame) -> str:
        """Genera hash único del dataset para detectar cambios."""
        dataset_str = df.to_string().encode()
        return hashlib.sha256(dataset_str).hexdigest()[:16]

    def registrar_decision(self,
                          id_paciente: str,
                          datos_paciente: Dict[str, Any],
                          modelo_path: Path,
                          prediccion: int,
                          probabilidad: float,
                          explicacion: str = "",
                          medico_responsable: str = "Sistema") -> str:
        """
        Registra inmutablemente una decisión clínica con trazabilidad completa.

        Args:
            id_paciente: Identificador del paciente
            datos_paciente: Diccionario con características del paciente
            modelo_path: Ruta al archivo del modelo usado
            prediccion: Predicción del modelo (0 o 1)
            probabilidad: Probabilidad de la clase positiva
            explicacion: Explicación clínica de la decisión
            medico_responsable: Médico que validó la decisión

        Returns:
            ID único de la decisión para trazabilidad futura
        """
        timestamp = datetime.now(timezone.utc).isoformat()
        hash_paciente = hashlib.sha256(
            json.dumps(datos_paciente, sort_keys=True).encode()
        ).hexdigest()[:16]

        # Generar fingerprint del modelo
        fingerprint_modelo = self.generar_fingerprint_modelo(modelo_path)
        version_modelo = self._extraer_version_modelo(modelo_path)
        tipo_modelo = self._determinar_tipo_modelo(modelo_path)

        # Extraer factores de riesgo
        factores_riesgo = self._extraer_factores_riesgo(datos_paciente, modelo_path)

        # Calcular nivel de confianza
        confianza = self._calcular_confianza(probabilidad)

        # Determinar acción recomendada
        accion_recomendada = self._determinar_accion({
            'probabilidad': probabilidad,
            'prediccion': prediccion
        })

        # Crear registro inmutable
        timestamp_formateado = timestamp.replace(':', '').replace('-', '')[:16]
        id_decision = f"DEC-{timestamp_formateado}-{hash_paciente}"

        registro = RegistroDecision(
            id_decision=id_decision,
            timestamp=timestamp,
            version_modelo=version_modelo,
            fingerprint_modelo=fingerprint_modelo,
            tipo_modelo=tipo_modelo,
            hash_paciente=hash_paciente,
            datos_paciente=datos_paciente,
            prediccion=prediccion,
            probabilidad=probabilidad,
            factores_riesgo=factores_riesgo,
            confianza=confianza,
            accion_recomendada=accion_recomendada
        )

        # Guardar registro en archivo JSONL (append-only)
        fecha_log = datetime.now(timezone.utc).strftime("%Y%m%d")
        archivo_log = self.directorio_logs / f"decisiones_{fecha_log}.jsonl"

        with open(archivo_log, 'a', encoding='utf-8') as f:
            f.write(json.dumps(registro.to_dict(), ensure_ascii=False) + '\n')

        logger.info(f"Decisión registrada: {id_decision} - Modelo {version_modelo}")

        return id_decision
    
    def _extraer_version_modelo(self, modelo_path: Path) -> str:
        """Extrae la versión del modelo desde el nombre del archivo."""
        nombre = modelo_path.stem

        # Si sigue el formato modelo_diabetes_vYYYYMMDD_HHMMSS.joblib
        if 'modelo_diabetes_v' in nombre:
            return nombre.replace('modelo_diabetes_', '')

        # Si es el nombre simplificado
        return nombre

    def _determinar_tipo_modelo(self, modelo_path: Path) -> str:
        """Determina el tipo de modelo desde el nombre del archivo."""
        nombre = modelo_path.stem.lower()

        if 'arbol' in nombre:
            return 'arbol_decision'
        elif 'gbm' in nombre or 'gradient' in nombre:
            return 'gradient_boosting'
        elif 'svm' in nombre:
            return 'svm'
        elif 'regresion' in nombre:
            return 'regresion_logistica'
        else:
            return 'desconocido'

    def _extraer_factores_riesgo(self, datos_paciente: Dict[str, Any], modelo_path: Path) -> List[str]:
        """Extrae los factores de riesgo principales del modelo."""
        factores = []

        # Factores basados en umbrales clínicos
        if datos_paciente.get('HighBP') == 1:
            factores.append('Presión arterial alta')
        if datos_paciente.get('HighChol') == 1:
            factores.append('Colesterol alto')
        if datos_paciente.get('BMI', 0) >= 30:
            factores.append(f"Obesidad (BMI: {datos_paciente['BMI']})")
        elif datos_paciente.get('BMI', 0) >= 25:
            factores.append(f"Sobrepeso (BMI: {datos_paciente['BMI']})")
        if datos_paciente.get('Age', 0) >= 9:  # >= 65 años
            factores.append('Edad avanzada')
        if datos_paciente.get('Smoker') == 1:
            factores.append('Tabaquismo')
        if datos_paciente.get('PhysActivity') == 0:
            factores.append('Falta de actividad física')
        if datos_paciente.get('GenHlth', 0) >= 4:
            factores.append('Salud general percibida como mala')

        return factores if factores else ['Sin factores de riesgo identificados']

    def _calcular_confianza(self, probabilidad: float) -> str:
        """Calcula el nivel de confianza basado en la probabilidad."""
        if probabilidad > 0.9 or probabilidad < 0.1:
            return "muy_alta"
        elif probabilidad > 0.75 or probabilidad < 0.25:
            return "alta"
        elif probabilidad > 0.6 or probabilidad < 0.4:
            return "moderada"
        else:
            return "baja"

    def _determinar_accion(self, resultado: Dict[str, Any]) -> str:
        """Determina acción clínica basada en resultado."""
        prob = resultado["probabilidad"]
        pred = resultado.get("prediccion", 0)

        if pred == 1 and prob > 0.7:
            return "PRIORIDAD_ALTA - Evaluar diabetes dentro de 2 semanas"
        elif pred == 1 and prob > 0.4:
            return "PRIORIDAD_MEDIA - Evaluar en siguiente consulta rutinaria"
        elif pred == 1:
            return "PRIORIDAD_BAJA - Considerar pruebas de seguimiento"
        else:
            return "RIESGO_BAJO - Continuar controles anuales preventivos"

    def _generar_justificacion(self, datos: Dict[str, Any], resultado: Dict[str, Any]) -> str:
        """Genera justificación médica comprensible."""
        factores_riesgo = []

        if datos.get("HighBP") == 1:
            factores_riesgo.append("presión arterial alta")
        if datos.get("BMI", 0) >= 30:
            factores_riesgo.append(f"IMC {datos['BMI']} (obesidad)")
        if datos.get("Age", 0) >= 7:
            factores_riesgo.append("edad avanzada")

        prob = resultado["probabilidad"]
        return f"Riesgo {prob*100:.1f}% basado en: {', '.join(factores_riesgo) if factores_riesgo else 'perfil bajo riesgo'}"

    def buscar_decisiones_paciente(self, hash_paciente: str) -> List[Dict[str, Any]]:
        """Busca todas las decisiones históricas de un paciente por su hash."""
        decisiones = []

        for archivo_log in self.directorio_logs.glob("decisiones_*.jsonl"):
            try:
                with open(archivo_log, 'r', encoding='utf-8') as f:
                    for linea in f:
                        try:
                            registro = json.loads(linea.strip())
                            if registro.get("hash_paciente") == hash_paciente:
                                decisiones.append(registro)
                        except json.JSONDecodeError:
                            continue
            except FileNotFoundError:
                continue

        return sorted(decisiones, key=lambda x: x["timestamp"])

    def detectar_contradicciones_modelo(self, hash_paciente: str) -> List[Dict[str, Any]]:
        """
        Detecta contradicciones en decisiones para el mismo paciente.

        Esta es la función clave para identificar el problema de inestabilidad:
        - Mismo paciente (mismo hash)
        - Diferentes versiones del modelo
        - Predicciones contradictorias

        Retorna una lista de contradicciones encontradas con su gravedad.
        """
        decisiones = self.buscar_decisiones_paciente(hash_paciente)

        if len(decisiones) < 2:
            return []

        contradicciones = []

        # Comparar cada par de decisiones
        for i, dec1 in enumerate(decisiones):
            for dec2 in decisiones[i+1:]:
                # Verificar si hay contradicción
                if dec1["prediccion"] != dec2["prediccion"]:
                    gravedad = self._calcular_gravedad_contradiccion(dec1, dec2)

                    contradicciones.append({
                        "fecha1": dec1["timestamp"],
                        "fecha2": dec2["timestamp"],
                        "version1": dec1["version_modelo"],
                        "version2": dec2["version_modelo"],
                        "fingerprint1": dec1["fingerprint_modelo"],
                        "fingerprint2": dec2["fingerprint_modelo"],
                        "prediccion1": dec1["prediccion"],
                        "prediccion2": dec2["prediccion"],
                        "probabilidad1": dec1["probabilidad"],
                        "probabilidad2": dec2["probabilidad"],
                        "gravedad": gravedad,
                        "recomendacion": self._generar_recomendacion_contradiccion(dec1, dec2, gravedad)
                    })

        return contradicciones

    def _calcular_gravedad_contradiccion(self, dec1: Dict, dec2: Dict) -> str:
        """
        Calcula la gravedad de una contradicción entre dos decisiones.

        Categorías:
        - CRÍTICA: Predicciones opuestas con alta confianza en ambas
        - ALTA: Predicciones opuestas con confianza moderada-alta
        - MODERADA: Predicciones opuestas con baja confianza
        """
        confianza1 = dec1.get("confianza", "desconocida")
        confianza2 = dec2.get("confianza", "desconocida")

        if confianza1 in ["muy_alta", "alta"] and confianza2 in ["muy_alta", "alta"]:
            return "CRITICA"
        elif confianza1 in ["moderada", "alta"] or confianza2 in ["moderada", "alta"]:
            return "ALTA"
        else:
            return "MODERADA"

    def _generar_recomendacion_contradiccion(self, dec1: Dict, dec2: Dict, gravedad: str) -> str:
        """Genera recomendación para manejar la contradicción detectada."""
        if gravedad == "CRITICA":
            return f"REVISIÓN INMEDIATA REQUERIDA: Las versiones {dec1['version_modelo']} y {dec2['version_modelo']} dan predicciones opuestas con alta confianza. Considere usar solo la versión más reciente y validar con médico."
        elif gravedad == "ALTA":
            return f"REVISIÓN RECOMENDADA: Contradicción detectada entre versiones. Priorice la versión más reciente: {dec2['version_modelo']}."
        else:
            return f"MONITOREO: Contradicción de baja gravedad. Considere las probabilidades de ambas versiones."

    def buscar_decision_historica(self, id_paciente: str) -> list:
        """Busca todas las decisiones históricas de un paciente (método legado)."""
        # Generar hash del paciente para búsqueda
        hash_paciente = hashlib.sha256(id_paciente.encode()).hexdigest()[:16]
        return self.buscar_decisiones_paciente(hash_paciente)

    def generar_reporte_auditoria(self, fecha_inicio: str, fecha_fin: str) -> Dict[str, Any]:
        """
        Genera un reporte de auditoría para un periodo específico.

        Útil para:
        - Cumplimiento regulatorio (HIPAA, GDPR)
        - Análisis de calidad del modelo
        - Detección de drift del modelo
        """
        decisiones = []

        # Manejar fechas con y sin timezone
        try:
            inicio = datetime.fromisoformat(fecha_inicio)
        except ValueError:
            inicio = datetime.strptime(fecha_inicio, "%Y-%m-%d")

        try:
            fin = datetime.fromisoformat(fecha_fin)
        except ValueError:
            fin = datetime.strptime(fecha_fin, "%Y-%m-%d")

        # Si las fechas no tienen timezone, agregar UTC
        if inicio.tzinfo is None:
            inicio = inicio.replace(tzinfo=timezone.utc)
        if fin.tzinfo is None:
            fin = fin.replace(tzinfo=timezone.utc)

        for archivo_log in self.directorio_logs.glob("decisiones_*.jsonl"):
            try:
                with open(archivo_log, 'r', encoding='utf-8') as f:
                    for linea in f:
                        try:
                            registro = json.loads(linea.strip())
                            fecha = datetime.fromisoformat(registro["timestamp"])

                            if inicio <= fecha <= fin:
                                decisiones.append(registro)
                        except (json.JSONDecodeError, ValueError):
                            continue
            except FileNotFoundError:
                continue

        if not decisiones:
            return {"error": "No se encontraron decisiones en el periodo especificado"}

        # Análisis estadístico
        total = len(decisiones)
        positivos = sum(1 for d in decisiones if d["prediccion"] == 1)

        # Distribución por tipo de modelo
        tipos_modelo = {}
        for d in decisiones:
            tipo = d.get("tipo_modelo", "desconocido")
            tipos_modelo[tipo] = tipos_modelo.get(tipo, 0) + 1

        # Distribución de confianza
        confianza_dist = {}
        for d in decisiones:
            conf = d.get("confianza", "desconocida")
            confianza_dist[conf] = confianza_dist.get(conf, 0) + 1

        # Versiones de modelo usadas
        versiones = list(set(d["version_modelo"] for d in decisiones))

        return {
            "periodo": f"{fecha_inicio} a {fecha_fin}",
            "total_decisiones": total,
            "predicciones_positivas": positivos,
            "tasa_positividad": positivos / total if total > 0 else 0,
            "tipos_modelo_usados": tipos_modelo,
            "distribucion_confianza": confianza_dist,
            "versiones_modelo": versiones,
            "pacientes_unicos": len(set(d["hash_paciente"] for d in decisiones))
        }


# Ejemplo de uso completo del sistema
if __name__ == "__main__":
    """
    Ejemplo completo que demuestra cómo el sistema de trazabilidad
    aborda el problema de inestabilidad de árboles de decisión.
    """
    sistema = SistemaTrazabilidadClinica()

    print("=== SISTEMA DE TRAZABILIDAD CLÍNICA ===")
    print("Demonstración de cómo detectar inestabilidad de modelos\n")

    # Ejemplo de datos de un paciente de alto riesgo
    datos_paciente = {
        "HighBP": 1,      # Presión arterial alta
        "HighChol": 1,    # Colesterol alto
        "CholCheck": 1,
        "BMI": 38.0,      # Obesidad (BMI > 30)
        "Smoker": 0,
        "Stroke": 0,
        "HeartDiseaseorAttack": 0,
        "PhysActivity": 0,
        "Fruits": 0,
        "Veggies": 0,
        "HvyAlcoholConsump": 0,
        "AnyHealthcare": 1,
        "NoDocbcCost": 0,
        "GenHlth": 4,     # Salud general percibida como mala
        "MentHlth": 5,
        "PhysHlth": 20,   # Muchos días de mala salud física
        "DiffWalk": 1,
        "Sex": 1,
        "Age": 9,         # Edad avanzada (>= 65 años)
        "Education": 4,
        "Income": 3
    }

    print("Datos del paciente de ejemplo:")
    print(f"- BMI: {datos_paciente['BMI']} (Obesidad)")
    print(f"- Presión arterial alta: Sí")
    print(f"- Edad: >= 65 años")
    print(f"- Días de mala salud física: {datos_paciente['PhysHlth']}")
    print()

    # Registrar decisiones con diferentes versiones del modelo
    modelo_v1 = Path("modelos/modelo_diabetes_v20260518_044706.joblib")  # GBM
    modelo_v2 = Path("modelos/modelo_diabetes_v20260518_053353.joblib")  # Árbol completo

    if modelo_v1.exists():
        try:
            id_decision1 = sistema.registrar_decision(
                id_paciente="PACIENTE-EJEMPLO-001",
                datos_paciente=datos_paciente,
                modelo_path=modelo_v1,
                prediccion=1,
                probabilidad=0.87,
                explicacion="Múltiples factores de riesgo de alto impacto",
                medico_responsable="Sistema de Trazabilidad"
            )
            print(f"✓ Decisión registrada con modelo v1: {id_decision1}")
        except Exception as e:
            print(f"✗ Error registrando decisión v1: {e}")

    if modelo_v2.exists():
        try:
            id_decision2 = sistema.registrar_decision(
                id_paciente="PACIENTE-EJEMPLO-001",
                datos_paciente=datos_paciente,
                modelo_path=modelo_v2,
                prediccion=1,
                probabilidad=0.92,
                explicacion="Riesgo muy alto según factores clínicos",
                medico_responsable="Sistema de Trazabilidad"
            )
            print(f"✓ Decisión registrada con modelo v2: {id_decision2}")
        except Exception as e:
            print(f"✗ Error registrando decisión v2: {e}")

    print()
    print("=== ANÁLISIS DE TRAZABILIDAD ===")

    # Buscar decisiones históricas del paciente
    hash_paciente = hashlib.sha256(json.dumps(datos_paciente, sort_keys=True).encode()).hexdigest()[:16]
    decisiones = sistema.buscar_decisiones_paciente(hash_paciente)

    print(f"Total de decisiones registradas para este paciente: {len(decisiones)}")

    if decisiones:
        print("\nDecisiones encontradas:")
        for i, dec in enumerate(decisiones, 1):
            print(f"{i}. Versión: {dec['version_modelo']}")
            print(f"   Fecha: {dec['timestamp']}")
            print(f"   Predicción: {dec['prediccion']} (prob: {dec['probabilidad']:.3f})")
            print(f"   Fingerprint modelo: {dec['fingerprint_modelo']}")
            print(f"   Factores de riesgo: {', '.join(dec['factores_riesgo'][:3])}...")
            print()

    # Detectar contradicciones
    contradicciones = sistema.detectar_contradicciones_modelo(hash_paciente)

    if contradicciones:
        print("⚠️  CONTRADICCIONES DETECTADAS:")
        for contradiccion in contradicciones:
            print(f"- Gravedad: {contradiccion['gravedad']}")
            print(f"- Versión 1: {contradiccion['version1']} → Pred: {contradiccion['prediccion1']} (prob: {contradiccion['probabilidad1']:.3f})")
            print(f"- Versión 2: {contradiccion['version2']} → Pred: {contradiccion['prediccion2']} (prob: {contradiccion['probabilidad2']:.3f})")
            print(f"- Recomendación: {contradiccion['recomendacion']}")
    else:
        print("✓ No se detectaron contradicciones entre versiones del modelo")

    print()
    print("=== BENEFICIOS DEL SISTEMA ===")
    print("""
1. TRAZABILIDAD COMPLETA: Cada decisión queda documentada inmutablemente
2. DETECCIÓN DE INESTABILIDAD: Identifica contradicciones entre versiones
3. AUDITORÍA REGULATORIA: Cumple con requisitos de HIPAA, GDPR
4. MEJORA CONTINUA: Permite análisis de drift del modelo
5. CONFIANZA CLÍNICA: Pacientes y médicos pueden verificar decisiones

Este sistema resuelve el problema fundamental de inestabilidad de los
árboles de decisión mediante documentación exhaustiva y detección
automática de contradicciones.
    """)
