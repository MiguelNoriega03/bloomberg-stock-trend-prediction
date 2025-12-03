# bloomberg-stock-trend-prediction

Stock trend prediction AI model powered by Bloomberg data and macroeconomic indicators. Predicts future stock price movements using CNN-1D + BiLSTM architecture with 60-day historical sequences.

## Quick Start

### Installation

#### Option A: uv package manager (recommended)

```bash
# Install uv via Homebrew (macOS)
brew install uv

# Sync environment
uv sync
```

#### Option B: pip

```bash
pip install -r requirements.txt
```

---

## 🚀 Using the Pre-trained Model (Recommended)

**The model is already trained and ready to use!** Download the pre-trained weights from GitHub Releases instead of training from scratch.

### Step 1: Download Pre-trained Model

Download the model from [GitHub Releases](https://github.com/MiguelNoriega03/bloomberg-stock-trend-prediction/releases):

```bash
# Create checkpoints directory
mkdir -p src/model/checkpoints

# Download latest model (v2.0)
curl -L -o model.tar.gz \
  https://github.com/MiguelNoriega03/bloomberg-stock-trend-prediction/releases/download/v2.0/best-model-v2.0.tar.gz

# Extract to checkpoints folder
tar -xzf model.tar.gz -C src/model/checkpoints/

# Clean up
rm model.tar.gz

# Verify installation
ls -lh src/model/checkpoints/*.ckpt
```

**Or download manually:**
1. Go to [Releases page](https://github.com/MiguelNoriega03/bloomberg-stock-trend-prediction/releases)
2. Download `best-model-v2.0.tar.gz` (~30 MB compressed)
3. Extract to `src/model/checkpoints/`

> **📝 Note:** If the release is not yet published, you'll need to train the model yourself (see "Model Training" section below) or contact the repository maintainers for access to the pre-trained weights.

### Step 2: Load and Use Model

```python
from src.model.utils import load_model
import numpy as np

# Load pre-trained model (downloaded from GitHub Releases)
model = load_model("src/model/checkpoints/best-model-v2.0.ckpt")

# Example: Create sample input (30 days, 50 features)
# In production, replace with your actual preprocessed data
X_sample = np.random.randn(1, 30, 50)

# Make predictions
predictions = model.predict(X_sample)
predicted_class = predictions.argmax(axis=1)[0]
confidence = predictions[0].max()

print(f"Predicted trend: {'Alcista 📈' if predicted_class == 1 else 'Bajista 📉'}")
print(f"Confidence: {confidence:.2%}")
```

### Model Performance (v2.0 - Binary Classification)

| Metric | Value |
|--------|-------|
| **Test Accuracy** | 85.67% ✅ |
| **Validation Accuracy** | 85.67% |
| **F1 Score** | 0.857 |
| **Parameters** | 7.7M (~88 MB uncompressed) |
| **Architecture** | CNN-BiLSTM + Attention |
| **Training Data** | MSFT (2020-2025) |
| **Prediction Horizon** | 5 days forward |
| **Classes** | Binary (Bajista/Alcista) |

### When to Use Pre-trained Model

✅ **Use the pre-trained model when:**
- Making predictions on MSFT stock data
- Evaluating model performance
- Building a trading application/dashboard
- Quick prototyping or demos
- You don't have Bloomberg data access

⚠️ **Retrain the model when:**
- You have updated/new Bloomberg data
- You want to predict different stocks (AAPL, NVDA, etc.)
- You need different prediction horizons (10 days, 30 days)
- You want to experiment with hyperparameters

---

## Dataset Preprocessing

### Complete Pipeline (Recommended)

Run the entire preprocessing workflow with a single command:

```bash
uv run python -m src.preprocessing.pipeline
```

This executes all preprocessing steps:

1. Parse Bloomberg Excel → CSV files
2. Combine datasets with feature prefixes
3. Analyze feature frequencies (optional)
4. Build time series sequences (60 days lookback, 10 days forward)
5. Generate analysis plots (price, volatility, macro indicators, etc.)
6. Save final dataset as `.npy` arrays

**Output:**

- `datasets/npy/msft_10day_prediction_X.npy` - Input sequences (6433, 60, 237)
- `datasets/npy/msft_10day_prediction_y.npy` - One-hot labels (6433, 12)
- `datasets/analysis/*.png` - 19 analysis plots

---

## Preprocessing Modules

### 1. `parse_excel_dataset.py` - Bloomberg Excel Parser

**Purpose:** Parse Bloomberg Excel files into clean CSV datasets

**Classes:**

- `BloombergExcelParser` - Extracts time series from Excel sheets
- `DatasetCombiner` - Merges CSV files with prefixed columns

**Usage:**

```bash
uv run python -m src.preprocessing.parse_excel_dataset
```

**Output:** Individual CSV files in `crude-datasets/` (e.g., `MSFT_CRUDE.csv`, `INDICATORS_CRUDE.csv`)

---

### 2. `csv_feature_freq_analyzer.py` - Feature Quality Analyzer

**Purpose:** Analyze feature frequencies and data quality metrics

**Class:**

- `FeatureFrequencyAnalyzer` - Detects daily/weekly/monthly/quarterly patterns, calculates null percentages

**Usage:**

```bash
uv run python -m src.preprocessing.csv_feature_freq_analyzer
```

**Output:** Terminal tables + optional CSV reports in `datasets/analysis/`

---

### 3. `stock_dataset_builder.py` - Time Series Dataset Builder

**Purpose:** Build training-ready datasets with feature engineering

**Class:**

- `StockDatasetBuilder` - Complete pipeline for sequence creation

**Features:**

- NYSE trading calendar filtering
- Technical indicators (returns, momentum, volatility, ROC)
- Macro ratio derivatives (unemployment change, inflation acceleration)
- Forward-fill for quarterly/monthly data propagation
- Z-score normalization
- One-hot encoded labels with configurable return bins
- Feature selection with glob patterns

**Usage:**

```bash
uv run python -m src.preprocessing.stock_dataset_builder
```

**Feature Selection Examples:**

```python
# Select only specific stocks
builder = StockDatasetBuilder(
    feature_columns=["MSFT_*", "AAPL_*", "SPY_*"]
)

# Select only price and volume features
builder = StockDatasetBuilder(
    feature_columns=["*_PX_LAST", "*_PX_VOLUME"]
)

# Select only macro indicators
builder = StockDatasetBuilder(
    feature_columns=["INDICATORS_*"]
)

# Exclude quarterly features (reduce data sparsity)
builder = StockDatasetBuilder(
    feature_columns=["*_PX_*", "*_VOL_*", "INDICATORS_*"]  # No quarterly fundamentals
)

# Default behavior - use all 237 features
builder = StockDatasetBuilder()  # feature_columns=None
```

---

### 4. `dataset_analyzer.py` - Statistical Analysis & Visualization

**Purpose:** Generate comprehensive dataset analysis and plots

**Class:**

- `DatasetAnalyzer` - Statistical analysis and visualization tools

**Analysis includes:**

- Price fluctuation (returns, volatility, Sharpe ratio, skewness)
- Label distribution across return bins
- Feature correlations with target price
- Macroeconomic indicator comparisons
- Quarterly fundamental trends

**Plots generated:**

- Price history
- Daily/forward returns distributions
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

## 🔧 Model Training (Optional - Advanced Users Only)

> **⚠️ IMPORTANT:** The pre-trained model is already available via [GitHub Releases](https://github.com/MiguelNoriega03/bloomberg-stock-trend-prediction/releases). You only need to train if you have new data or want to experiment with different configurations.

> **⚠️ DO NOT COMMIT MODEL CHECKPOINTS:** Model files are large (~88 MB) and excluded from Git. Always use GitHub Releases to share trained models.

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

## 👥 Contributing

**⚠️ IMPORTANT FOR CONTRIBUTORS:**

### Large Files Policy

**DO NOT commit large files to Git!** This keeps the repository lightweight and fast for everyone.

❌ **Never commit:**
- Model checkpoints (`*.ckpt`, `*.pth`) - ~88 MB each
- Dataset files (`*.npy`, `*.csv`) - hundreds of MB
- Logs and training outputs
- Anything in `datasets/`, `checkpoints/`, `logs/`

✅ **Instead:**
- Share trained models via [GitHub Releases](https://github.com/MiguelNoriega03/bloomberg-stock-trend-prediction/releases)
- Use the script: `./scripts/prepare_release.sh` to package models
- Keep the repo < 200 MB (currently ~178 MB)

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

## 🔧 Development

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

## 📄 License

MIT License - see [LICENSE](LICENSE) file for details.

---

## 📚 Additional Resources

- **Model Downloads:** [GitHub Releases](https://github.com/MiguelNoriega03/bloomberg-stock-trend-prediction/releases)
- **Contributing Guidelines:** [CONTRIBUTING.md](CONTRIBUTING.md)
- **Project Changelog:** [CHANGELOG.md](CHANGELOG.md)

---

**Made with ❤️ using PyTorch Lightning + Bloomberg Terminal Data**
