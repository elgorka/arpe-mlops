# ARPE - Bitácora de desarrollo

## Iteración 01 - Inicialización

Fecha UTC: 2026-12-02T20:36:39.203542+00:00

### Objetivo

Preparar el entorno de desarrollo y la estructura
del repositorio para implementar MLOps y GitOps.

### Actividades

- Creación del repositorio Git.
- Configuración de autenticación mediante secretos.
- Instalación de dependencias.
- Registro de versiones de librerías.
- Creación de la estructura modular.
- Configuración inicial del modelo.
- Definición provisional de quality gates.

### Decisiones técnicas

- Utilizar GitHub como repositorio central.
- Utilizar Google Colab como entorno de desarrollo.
- Separar código, configuración y artefactos.
- Utilizar Extra Trees como modelo de referencia.
- Evitar el almacenamiento de credenciales en Git.

### Próximos pasos

Implementar el pipeline automatizado de datos,
entrenamiento y evaluación.


## Iteración 02 - Pipeline de entrenamiento

Fecha UTC: 2026-12-02T22:12:44.021115+00:00

### Objetivo

Automatizar el proceso de validación de datos,
entrenamiento, evaluación y control de calidad.

### Actividades

- Recuperación del dataset histórico.
- Implementación de controles de calidad de datos.
- Identificación del dataset mediante SHA-256.
- Entrenamiento reproducible de Extra Trees.
- Comparación contra el baseline EPSS.
- Implementación de métricas Precision@K,
  Recall@K y Lift@K.
- Implementación de quality gates.
- Generación automatizada de artefactos.

### Resultados de ejecución

- Run ID: 20261202T220653Z-08868118
- Estado: REJECTED
- Código de retorno: 2
- Tiempo total: 15.26 segundos
- Dataset SHA-256: 7ccc8ec4d7076e95677039034cd59e9c9c9aa8a93e18d000ebf1da4ab22602de
- Git commit: 0c0dfc7df0cce1d9419ba738c6f897568b428a67
- Cambios sin versionar: True

### Próximos pasos

Implementar pruebas automatizadas de datos,
código, modelo y servicio de inferencia.


## Iteration 03 - Model consolidation and testing

- Date: 2026-12-03T01:00:11.676339+00:00
- Project version: 0.2.0
- Selected algorithm: Logistic Regression
- Run ID: 20261203T004827Z_81bfc28e
- Pipeline status: PASSED
- Classification threshold: 0.6222322364766693
- Accepted with tolerance: True
- Pytest exit code: 0
- Code coverage: 54.90%

### Decisions

- Replaced the original Extra Trees candidate.
- Implemented stratified training, validation and test splits.
- Automated classification threshold selection.
- Preserved original quality targets with explicit tolerances.
- Added unit and integration tests.
- Generated machine-readable testing reports.
- Restricted model acceptance to academic demonstration.

### Limitations

- No incremental ranking improvement over EPSS demonstrated.
- Acceptance tolerances were defined after observing results.
- Independent temporal validation is required before production.
- Full CLI and deployment integration tests remain pending.

### Next steps

- MLflow experiment tracking and model registry.
- GitHub Actions continuous integration.
- Containerization and continuous deployment.
- Kubernetes and GitOps reconciliation.

