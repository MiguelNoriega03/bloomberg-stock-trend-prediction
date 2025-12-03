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
- Rolling volatility
- Label distribution (bar chart)
- Cumulative returns
- Volume trends
- Macro indicators vs price (6 plots)
- Quarterly fundamentals vs price (6 plots)

---

### 5. `pipeline.py` - Complete Preprocessing Orchestration

**Purpose:** End-to-end preprocessing automation in a single function

**Function:**

- `run_preprocessing()` - Executes all preprocessing steps sequentially

**Configuration:**

```python
X, y = run_preprocessing(
    target_ticker="MSFT",
    sequence_length=60,    # Days of historical data
    horizon=10,            # Days ahead to predict
    return_bins=[...],     # Custom return bins
    skip_excel_parsing=True,  # Skip if CSVs already exist
    analyze_features=False    # Skip feature frequency analysis
)
```

**Simple execution:**

```bash
uv run python -m src.preprocessing.pipeline
```

The pipeline automatically:

1. Parses Excel files (if needed)
2. Combines CSVs with feature prefixes
3. Analyzes feature frequencies (optional)
4. Builds time series sequences
5. Generates 19 analysis plots
6. Saves dataset as `.npy` files

---

## Dataset Specifications

**Input (X):**

- Shape: `(# trading day samples, # hist. sequences, # features)`
- N training day samples
- N-day historical sequences
- N features (prices, technical indicators, macro factors, fundamentals)

**Output (y):**

- Shape: `(# N-day historical sequences, # one hot encoded label)`
- One-hot encoded labels
- N return bins:

**Features include:**

- Stock prices (MSFT, AAPL, GOOG, AMZN, NVDA, IBM, QQQ, SPY)
- Technical indicators (returns, momentum, volatility, moving averages)
- Macroeconomic indicators (VIX, unemployment, GDP, inflation, Fed rates, DXY)
- Quarterly fundamentals (revenue, EPS, EBITDA, cash flow, margins)
- Time features (day of week, month, quarter)

---

## Entrenamiento del Modelo (Opcional - Solo Usuarios Avanzados)

> **IMPORTANTE:** El modelo pre-entrenado ya esta disponible via [GitHub Releases](https://github.com/MiguelNoriega03/bloomberg-stock-trend-prediction/releases). Solo necesitas entrenar si tienes datos nuevos o quieres experimentar con configuraciones diferentes.

> **NO HACER COMMIT DE CHECKPOINTS DEL MODELO:** Los archivos del modelo son grandes (~88 MB) y estan excluidos de Git. Siempre usa GitHub Releases para compartir modelos entrenados.

### CNN-BiLSTM Architecture

The model implements a hybrid deep learning architecture:

**Architecture:**

1. **CNN Layers (2x)**: Extract temporal patterns from sequences
   - 32 filters → 64 filters
   - BatchNormalization + ReLU + Dropout (0.2)
2. **BiLSTM Layer**: Capture bidirectional temporal dependencies
   - 64 hidden units per direction (128 total)
   - Dropout (0.2)
3. **Attention Mechanism**: Focus on important time steps
4. **Dense Layers**: Classification head
   - 64 units → 2 classes (sigmoid for binary classification)

**Input:** `(batch, 30, 50)` - 30 days of 50 selected features
**Output:** `(batch, 2)` - Probabilities for Bajista/Alcista

### Training the Model

```bash
# Train model with default configuration
uv run python -m src.model.train
```

**Training Features:**

- Automatic train/val/test split (70%/15%/15%)
- Mixed precision training (FP16)
- Early stopping (patience=15)
- Learning rate scheduling (ReduceLROnPlateau)
- Gradient clipping
- TensorBoard logging
- Checkpointing every 10 epochs
- Mixed precision training (FP16)
- Early stopping (patience=15)
- Learning rate scheduling (ReduceLROnPlateau)
- Gradient clipping
- TensorBoard logging

**Outputs:**

- Model checkpoints: `model/checkpoints/`
- Training logs: `model/logs/`
- Data splits: `datasets/npy/train_*.npy`, `val_*.npy`, `test_*.npy`

### Monitoring Training

View training progress with TensorBoard:

```bash
tensorboard --logdir model/logs
```

Open http://localhost:6006 to see:

- Training/validation loss curves
- Accuracy and F1-score metrics
- Learning rate schedule
- Model graph

### Model Evaluation

```python
from src.model.utils import load_model, evaluate_model
import numpy as np

# Load trained model
model = load_model("model/checkpoints/best_model.ckpt")

# Load test data
X_test = np.load("datasets/npy/test_X.npy")
y_test = np.load("datasets/npy/test_y.npy")

# Evaluate
results = evaluate_model(
    model, X_test, y_test,
    save_dir="model/evaluation"
)
```

### Making Predictions

```python
from src.model.utils import load_model, predict_sample
import numpy as np

# Load model
model = load_model("model/checkpoints/best_model.ckpt")

# Load local test sample
X_local = np.load("datasets/npy/local_test_X.npy")

# Predict
prediction = predict_sample(model, X_local[0])

print(f"Predicted class: {prediction['predicted_class']}")
print(f"Confidence: {prediction['confidence']:.4f}")
print(f"Expected return: {prediction['interpretation']}")
```

---

## Contribuyendo

**IMPORTANTE PARA CONTRIBUIDORES:**

### Large Files Policy

**NO hacer commit de archivos grandes a Git!** Esto mantiene el repositorio ligero y rapido para todos.

**Nunca hacer commit:**
- Model checkpoints (`*.ckpt`, `*.pth`) - ~88 MB each
- Dataset files (`*.npy`, `*.csv`) - hundreds of MB
- Logs and training outputs
- Anything in `datasets/`, `checkpoints/`, `logs/`

**En su lugar:**
- Compartir modelos entrenados via [GitHub Releases](https://github.com/MiguelNoriega03/bloomberg-stock-trend-prediction/releases)
- Usar el script: `./scripts/prepare_release.sh` para empaquetar modelos
- Mantener el repo < 200 MB (actualmente ~178 MB)

### Before Creating a PR

```bash
# 1. Check repository size
du -sh .git
# Should be < 200 MB. If > 500 MB, you committed large files!

# 2. Verify large files are ignored
git check-ignore datasets/ src/model/checkpoints/*.ckpt
# Should confirm they're ignored

# 3. Check what you're committing
git status
# Make sure no .ckpt, .npy, or dataset files appear!
```

**See [CONTRIBUTING.md](CONTRIBUTING.md) for detailed guidelines.**

---

## Desarrollo

```bash
# Add new dependency
uv add package_name

# Remove dependency
uv remove package_name

# Generate requirements.txt
uv pip freeze > requirements.txt

# Prepare model for release
./scripts/prepare_release.sh
```

---

## Licencia

MIT License - see [LICENSE](LICENSE) file for details.

---

## Recursos Adicionales

- **Model Downloads:** [GitHub Releases](https://github.com/MiguelNoriega03/bloomberg-stock-trend-prediction/releases)
- **Contributing Guidelines:** [CONTRIBUTING.md](CONTRIBUTING.md)
- **Project Changelog:** [CHANGELOG.md](CHANGELOG.md)

---

**Hecho con PyTorch Lightning + Datos del Terminal Bloomberg**
