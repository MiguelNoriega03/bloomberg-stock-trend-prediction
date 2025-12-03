# bloomberg-stock-trend-prediction

Modelo de IA de predicción de tendencias de acciones impulsado por datos de Bloomberg e indicadores macroeconómicos. Predice movimientos futuros de precios de acciones usando arquitectura CNN-1D + BiLSTM con secuencias históricas de 60 días.

## Inicio Rápido

### Instalación

#### Opción A: gestor de paquetes uv (recomendado)

```bash
# Instalar uv vía Homebrew (macOS)
brew install uv

# Sincronizar entorno
uv sync
```

#### Opción B: pip

```bash
pip install -r requirements.txt
```

---

## Usando el Modelo Pre-entrenado (Recomendado)

**El modelo ya esta entrenado y listo para usar!** Descarga los pesos pre-entrenados desde GitHub Releases en lugar de entrenar desde cero.

### Paso 1: Descargar Modelo Pre-entrenado

Descargar el modelo desde [GitHub Releases](https://github.com/MiguelNoriega03/bloomberg-stock-trend-prediction/releases):

```bash
# Crear directorio de checkpoints
mkdir -p src/model/checkpoints

# Descargar último modelo (v2.0)
curl -L -o model.tar.gz \
  https://github.com/MiguelNoriega03/bloomberg-stock-trend-prediction/releases/download/v2.0/best-model-v2.0.tar.gz

# Extraer a carpeta de checkpoints
tar -xzf model.tar.gz -C src/model/checkpoints/

# Limpiar
rm model.tar.gz

# Verificar instalación
ls -lh src/model/checkpoints/*.ckpt
```

**O descargar manualmente:**
1. Ir a [página de Releases](https://github.com/MiguelNoriega03/bloomberg-stock-trend-prediction/releases)
2. Descargar `best-model-v2.0.tar.gz` (~30 MB comprimido)
3. Extraer a `src/model/checkpoints/`

> **Nota:** Si el release aun no esta publicado, necesitaras entrenar el modelo tu mismo (ver seccion "Entrenamiento del Modelo" abajo) o contactar a los mantenedores del repositorio para acceso a los pesos pre-entrenados.

### Paso 2: Cargar y Usar el Modelo

```python
from src.model.utils import cargar_modelo
import numpy as np

# Cargar modelo pre-entrenado (descargado desde GitHub Releases)
model = cargar_modelo("src/model/checkpoints/best-model-v2.0.ckpt")

# Ejemplo: Crear datos de entrada de muestra (30 dias, 50 features)
# En producción, reemplazar con tus datos preprocesados reales
X_sample = np.random.randn(1, 30, 50)

# Hacer predicciones
predictions = model.predict(X_sample)
predicted_class = predictions.argmax(axis=1)[0]
confidence = predictions[0].max()

print(f"Tendencia predicha: {'Alcista' if predicted_class == 1 else 'Bajista'}")
print(f"Confianza: {confidence:.2%}")
```

### Rendimiento del Modelo (v2.0 - Clasificación Binaria)

| Métrica | Valor |
|--------|-------|
| **Precisión en Test** | 85.67% |
| **Precisión en Validación** | 85.67% |
| **F1 Score** | 0.857 |
| **Parámetros** | 7.7M (~88 MB sin comprimir) |
| **Arquitectura** | CNN-BiLSTM + Atención |
| **Datos de Entrenamiento** | MSFT (2020-2025) |
| **Horizonte de Predicción** | 5 días hacia adelante |
| **Clases** | Binario (Bajista/Alcista) |

### Cuándo Usar el Modelo Pre-entrenado

**Usar el modelo pre-entrenado cuando:**
- Hacer predicciones en datos de acciones de MSFT
- Evaluar rendimiento del modelo
- Construir una aplicación/dashboard de trading
- Prototipado rapido o demos
- No tienes acceso a datos de Bloomberg

**Re-entrenar el modelo cuando:**
- Tienes datos actualizados/nuevos de Bloomberg
- Quieres predecir acciones diferentes (AAPL, NVDA, etc.)
- Necesitas horizontes de predicción diferentes (10 días, 30 días)
- Quieres experimentar con hiperparámetros

---

## Preprocesamiento del Dataset

### Pipeline Completo (Recomendado)

Ejecutar todo el flujo de preprocesamiento con un solo comando:

```bash
uv run python -m src.preprocessing.pipeline
```

Esto ejecuta todos los pasos de preprocesamiento:

1. Parsear Bloomberg Excel → archivos CSV
2. Combinar datasets con prefijos de features
3. Analizar frecuencias de features (opcional)
4. Construir secuencias de series de tiempo (60 días lookback, 10 días forward)
5. Generar gráficos de análisis (precio, volatilidad, indicadores macro, etc.)
6. Guardar dataset final como arrays `.npy`

**Salida:**

- `datasets/npy/msft_10day_prediction_X.npy` - Secuencias de entrada (6433, 60, 237)
- `datasets/npy/msft_10day_prediction_y.npy` - Etiquetas one-hot (6433, 12)
- `datasets/analysis/*.png` - 19 gráficos de análisis

---

## Módulos de Preprocesamiento

### 1. `parse_excel_dataset.py` - Parser de Excel de Bloomberg

**Propósito:** Parsear archivos Excel de Bloomberg a datasets CSV limpios

**Clases:**

- `BloombergExcelParser` - Extrae series de tiempo de hojas de Excel
- `DatasetCombiner` - Combina archivos CSV con columnas prefijadas

**Uso:**

```bash
uv run python -m src.preprocessing.parse_excel_dataset
```

**Salida:** Archivos CSV individuales en `crude-datasets/` (ej: `MSFT_CRUDE.csv`, `INDICATORS_CRUDE.csv`)

---

### 2. `csv_feature_freq_analyzer.py` - Analizador de Calidad de Features

**Propósito:** Analizar frecuencias de features y métricas de calidad de datos

**Clase:**

- `FeatureFrequencyAnalyzer` - Detecta patrones diarios/semanales/mensuales/trimestrales, calcula porcentajes de nulos

**Uso:**

```bash
uv run python -m src.preprocessing.csv_feature_freq_analyzer
```

**Salida:** Tablas en terminal + reportes CSV opcionales en `datasets/analysis/`

---

### 3. `stock_dataset_builder.py` - Constructor de Dataset de Series de Tiempo

**Propósito:** Construir datasets listos para entrenamiento con ingeniería de features

**Clase:**

- `StockDatasetBuilder` - Pipeline completo para creación de secuencias

**Features:**

- Filtrado de calendario de trading NYSE
- Indicadores técnicos (retornos, momentum, volatilidad, ROC)
- Derivados de ratios macro (cambio de desempleo, aceleración de inflación)
- Forward-fill para propagación de datos trimestrales/mensuales
- Normalización Z-score
- Etiquetas one-hot codificadas con bins de retorno configurables
- Selección de features con patrones glob

**Uso:**

```bash
uv run python -m src.preprocessing.stock_dataset_builder
```

**Ejemplos de Selección de Features:**

```python
# Seleccionar solo acciones específicas
builder = StockDatasetBuilder(
    feature_columns=["MSFT_*", "AAPL_*", "SPY_*"]
)

# Seleccionar solo features de precio y volumen
builder = StockDatasetBuilder(
    feature_columns=["*_PX_LAST", "*_PX_VOLUME"]
)

# Seleccionar solo indicadores macro
builder = StockDatasetBuilder(
    feature_columns=["INDICATORS_*"]
)

# Excluir features trimestrales (reducir dispersión de datos)
builder = StockDatasetBuilder(
    feature_columns=["*_PX_*", "*_VOL_*", "INDICATORS_*"]  # Sin fundamentales trimestrales
)

# Comportamiento por defecto - usar todos los 237 features
builder = StockDatasetBuilder()  # feature_columns=None
```

---

### 4. `dataset_analyzer.py` - Análisis Estadístico y Visualización

**Propósito:** Generar análisis integral de datasets y gráficos

**Clase:**

- `DatasetAnalyzer` - Herramientas de análisis estadístico y visualización

**El análisis incluye:**

- Fluctuación de precio (retornos, volatilidad, ratio de Sharpe, asimetría)
- Distribución de etiquetas a través de bins de retorno
- Correlaciones de features con precio objetivo
- Comparaciones de indicadores macroeconómicos
- Tendencias fundamentales trimestrales

**Gráficos generados:**

- Historial de precios
- Distribuciones de retornos diarios/forward
- Volatilidad rolling
- Distribución de etiquetas (gráfico de barras)
- Retornos acumulativos
- Tendencias de volumen
- Indicadores macro vs precio (6 gráficos)
- Fundamentales trimestrales vs precio (6 gráficos)

---

### 5. `pipeline.py` - Orquestación Completa de Preprocesamiento

**Propósito:** Automatización de preprocesamiento end-to-end en una sola función

**Función:**

- `ejecutar_preprocesamiento()` - Ejecuta todos los pasos de preprocesamiento secuencialmente

**Configuración:**

```python
X, y = ejecutar_preprocesamiento(
    target_ticker="MSFT",
    sequence_length=60,    # Días de datos históricos
    horizon=10,            # Días adelante a predecir
    return_bins=[...],     # Bins de retorno personalizados
    skip_excel_parsing=True,  # Omitir si los CSVs ya existen
    analyze_features=False    # Omitir análisis de frecuencia de features
)
```

**Ejecución simple:**

```bash
uv run python -m src.preprocessing.pipeline
```

El pipeline automáticamente:

1. Parsea archivos Excel (si es necesario)
2. Combina CSVs con prefijos de features
3. Analiza frecuencias de features (opcional)
4. Construye secuencias de series de tiempo
5. Genera 19 gráficos de análisis
6. Guarda dataset como archivos `.npy`

---

## Especificaciones del Dataset

**Entrada (X):**

- Forma: `(# muestras de días de trading, # secuencias hist., # features)`
- N muestras de días de entrenamiento
- Secuencias históricas de N días
- N features (precios, indicadores técnicos, factores macro, fundamentales)

**Salida (y):**

- Forma: `(# secuencias históricas de N días, # etiqueta codificada one-hot)`
- Etiquetas codificadas one-hot
- N bins de retorno:

**Los features incluyen:**

- Precios de acciones (MSFT, AAPL, GOOG, AMZN, NVDA, IBM, QQQ, SPY)
- Indicadores técnicos (retornos, momentum, volatilidad, medias móviles)
- Indicadores macroeconómicos (VIX, desempleo, GDP, inflación, tasas Fed, DXY)
- Fundamentales trimestrales (ingresos, EPS, EBITDA, flujo de caja, márgenes)
- Features de tiempo (día de la semana, mes, trimestre)

---

## Entrenamiento del Modelo (Opcional - Solo Usuarios Avanzados)

> **IMPORTANTE:** El modelo pre-entrenado ya esta disponible via [GitHub Releases](https://github.com/MiguelNoriega03/bloomberg-stock-trend-prediction/releases). Solo necesitas entrenar si tienes datos nuevos o quieres experimentar con configuraciones diferentes.

> **NO HACER COMMIT DE CHECKPOINTS DEL MODELO:** Los archivos del modelo son grandes (~88 MB) y estan excluidos de Git. Siempre usa GitHub Releases para compartir modelos entrenados.

### Arquitectura CNN-BiLSTM

El modelo implementa una arquitectura híbrida de deep learning:

**Arquitectura:**

1. **Capas CNN (2x)**: Extraer patrones temporales de secuencias
   - 32 filtros → 64 filtros
   - BatchNormalization + ReLU + Dropout (0.2)
2. **Capa BiLSTM**: Capturar dependencias temporales bidireccionales
   - 64 unidades ocultas por dirección (128 total)
   - Dropout (0.2)
3. **Mecanismo de Atención**: Enfocarse en pasos de tiempo importantes
4. **Capas Dense**: Cabeza de clasificación
   - 64 unidades → 2 clases (sigmoid para clasificación binaria)

**Entrada:** `(batch, 30, 50)` - 30 días de 50 features seleccionados
**Salida:** `(batch, 2)` - Probabilidades para Bajista/Alcista

### Entrenar el Modelo

```bash
# Entrenar modelo con configuración por defecto
uv run python -m src.model.train
```

**Features de Entrenamiento:**

- División automática train/val/test (70%/15%/15%)
- Entrenamiento de precisión mixta (FP16)
- Early stopping (patience=15)
- Programación de learning rate (ReduceLROnPlateau)
- Gradient clipping
- Logging de TensorBoard
- Checkpointing cada 10 épocas

**Salidas:**

- Checkpoints del modelo: `model/checkpoints/`
- Logs de entrenamiento: `model/logs/`
- Divisiones de datos: `datasets/npy/train_*.npy`, `val_*.npy`, `test_*.npy`

### Monitorear Entrenamiento

Ver progreso de entrenamiento con TensorBoard:

```bash
tensorboard --logdir model/logs
```

Abrir http://localhost:6006 para ver:

- Curvas de pérdida de training/validación
- Métricas de accuracy y F1-score
- Programación de learning rate
- Grafo del modelo

### Evaluación del Modeloodelo

```python
from src.model.utils import cargar_modelo, evaluar_modelo
import numpy as np

# Cargar modelo entrenado
model = cargar_modelo("model/checkpoints/best_model.ckpt")

# Cargar datos de test
X_test = np.load("datasets/npy/test_X.npy")
y_test = np.load("datasets/npy/test_y.npy")

# Evaluar
results = evaluar_modelo(
    model, X_test, y_test,
    save_dir="model/evaluation"
)
```

### Hacer Predicciones

```python
from src.model.utils import cargar_modelo, predecir_muestra
import numpy as np

# Cargar modelo
model = cargar_modelo("model/checkpoints/best_model.ckpt")

# Cargar muestra de test local
X_local = np.load("datasets/npy/local_test_X.npy")

# Predecir
prediction = predecir_muestra(model, X_local[0])

print(f"Clase predicha: {prediction['predicted_class']}")
print(f"Confianza: {prediction['confidence']:.4f}")
print(f"Retorno esperado: {prediction['interpretation']}")
```

---

## Contribuyendo

**IMPORTANTE PARA CONTRIBUIDORES:**

### Política de Archivos Grandes

**NO hacer commit de archivos grandes a Git!** Esto mantiene el repositorio ligero y rápido para todos.

**Nunca hacer commit:**
- Checkpoints del modelo (`*.ckpt`, `*.pth`) - ~88 MB cada uno
- Archivos de dataset (`*.npy`, `*.csv`) - cientos de MB
- Logs y outputs de entrenamiento
- Cualquier cosa en `datasets/`, `checkpoints/`, `logs/`

**En su lugar:**
- Compartir modelos entrenados vía [GitHub Releases](https://github.com/MiguelNoriega03/bloomberg-stock-trend-prediction/releases)
- Usar el script: `./scripts/prepare_release.sh` para empaquetar modelos
- Mantener el repo < 200 MB (actualmente ~178 MB)

### Before Creating a PR

```bash
# 1. Verificar tamaño del repositorio
du -sh .git
# Debería ser < 200 MB. Si > 500 MB, commiteaste archivos grandes!

# 2. Verificar que archivos grandes están ignorados
git check-ignore datasets/ src/model/checkpoints/*.ckpt
# Debería confirmar que están ignorados

# 3. Verificar qué estás commiteando
git status
# Asegúrate que no aparezcan archivos .ckpt, .npy, o de dataset!
```

**Ver [CONTRIBUTING.md](CONTRIBUTING.md) para guías detalladas.**

---

## Desarrollo

```bash
# Agregar nueva dependencia
uv add package_name

# Eliminar dependencia
uv remove package_name

# Generar requirements.txt
uv pip freeze > requirements.txt

# Preparar modelo para release
./scripts/prepare_release.sh
```

---

## Licencia

Licencia MIT - ver archivo [LICENSE](LICENSE) para detalles.

---

## Recursos Adicionales

- **Descargas de Modelos:** [GitHub Releases](https://github.com/MiguelNoriega03/bloomberg-stock-trend-prediction/releases)
- **Guías de Contribución:** [CONTRIBUTING.md](CONTRIBUTING.md)
- **Changelog del Proyecto:** [CHANGELOG.md](CHANGELOG.md)

---

**Hecho con PyTorch Lightning + Datos del Terminal Bloomberg**
