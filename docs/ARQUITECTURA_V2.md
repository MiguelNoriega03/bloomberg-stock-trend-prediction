# Arquitectura del Modelo v2.0

## Resumen

El modelo v2.0 es una arquitectura híbrida CNN-BiLSTM-Transformer para predicción de tendencias de acciones (clasificación binaria). Alcanzó **85.67% de accuracy** en validación después de 99 épocas de entrenamiento.

**Checkpoint:** `src/model/checkpoints/continued-best-epoch=epoch=99-accval_acc=0.8567-lossval_loss=0.4391.ckpt`

**Parámetros totales:** 7,665,731 (7.7M)

## Configuración de Datos

- **Secuencia temporal:** 30 timesteps
- **Features:** 50 características
- **Clases:** 2 (clasificación binaria: bajista/alcista)
- **Batch size:** 16
- **División:** 80% train, 10% val, 10% test

## Arquitectura Detallada

### 1. Capas Convolucionales (5 capas)

Extracción de características locales en series temporales:

```python
conv1: Conv1d(50 → 128, kernel=5) + BatchNorm1d + ReLU + Dropout(0.3)
conv2: Conv1d(128 → 256, kernel=5) + BatchNorm1d + ReLU + Dropout(0.3)
conv3: Conv1d(256 → 256, kernel=5) + BatchNorm1d + ReLU + Dropout(0.3)
conv4: Conv1d(256 → 256, kernel=5) + BatchNorm1d + ReLU + Dropout(0.3)
conv5: Conv1d(256 → 256, kernel=5) + BatchNorm1d + ReLU + Dropout(0.3)
```

**Salida:** `(batch, 256, 30)` → `(batch, 30, 256)` (transpuesto para LSTM)

### 2. Capas BiLSTM (3 capas)

Captura de dependencias temporales bidireccionales:

```python
LSTM(
    input_size=256,
    hidden_size=256,
    num_layers=3,
    bidirectional=True,
    dropout=0.3
)
```

**Salida:** `(batch, 30, 512)` (bidireccional: 256 × 2)

### 3. Capa Transformer (1 capa)

Mecanismo de atención multi-head para relaciones globales:

```python
TransformerEncoderLayer(
    d_model=512,
    nhead=4,
    dim_feedforward=1024,
    dropout=0.3
)
```

**Salida:** `(batch, 30, 512)`

### 4. Mecanismo de Atención

Ponderación de timesteps relevantes:

```python
attention: Linear(512 → 1)
attention_weights = softmax(attention(lstm_out), dim=1)  # (batch, 30, 1)
attended = sum(attention_weights * lstm_out, dim=1)      # (batch, 512)
```

**Salida:** `(batch, 512)`

### 5. Capas Densas (4 capas)

Clasificación final con regularización:

```python
fc1: Linear(512 → 256) + BatchNorm1d + ReLU + Dropout(0.35)
fc2: Linear(256 → 128) + BatchNorm1d + ReLU + Dropout(0.35)
fc3: Linear(128 → 64) + BatchNorm1d + ReLU + Dropout(0.35)
fc4: Linear(64 → 2)  # Sin activación (logits)
```

**Salida:** `(batch, 2)` logits

### 6. Función de Pérdida

```python
CrossEntropyLoss(label_smoothing=0.1)
```

Label smoothing reduce sobreajuste al penalizar predicciones excesivamente confiadas.

## Hiperparámetros de Entrenamiento

### Optimización

- **Optimizador:** AdamW
- **Learning rate:** 0.0001
- **Weight decay:** 0.005 (regularización L2)
- **Scheduler:** ReduceLROnPlateau (factor=0.5, patience=5)

### Regularización

- **CNN dropout:** 0.3
- **LSTM dropout:** 0.3 (entre capas)
- **Dense dropout:** 0.35
- **Label smoothing:** 0.1
- **Gradient clipping:** 1.0
- **Batch size:** 16 (pequeño para mejor generalización)
- **Accumulate gradients:** 4 batches (batch efectivo: 64)

### Entrenamiento

- **Max épocas:** 443
- **Early stopping patience:** 15 épocas
- **Mejor checkpoint:** Época 99 (85.67% val_acc)

## Comparación con Modelo Anterior

| Componente | Modelo Anterior | Modelo v2.0 |
|-----------|-----------------|-------------|
| Parámetros | 93K | 7.7M |
| CNN layers | 2 | 5 |
| CNN filters | 32→64 | 128→256×4 |
| LSTM layers | 1 | 3 |
| LSTM hidden | 64 | 256 |
| Transformer | ❌ | ✅ (4 heads) |
| Dense layers | 1 | 4 |
| Dense hidden | 64 | 256→128→64 |
| Classes | 12 | 2 |
| Features | 237 | 50 |
| Sequence | 60 | 30 |
| Accuracy | ~60% | 85.67% |

## Uso del Modelo

### Cargar Checkpoint

```python
from src.model.utils import cargar_modelo

# Cargar modelo v2.0 automáticamente desde checkpoint
modelo = cargar_modelo(
    "src/model/checkpoints/continued-best-epoch=epoch=99-accval_acc=0.8567-lossval_loss=0.4391.ckpt"
)

# El modelo ya incluye el config correcto
config = modelo.config
print(f"Secuencia: {config.sequence_length}, Features: {config.n_features}")
```

### Inferencia

```python
import torch
import numpy as np

# Preparar datos (30 timesteps, 50 features)
X = np.random.randn(1, 30, 50).astype(np.float32)
X_tensor = torch.FloatTensor(X)

# Predecir
modelo.eval()
with torch.no_grad():
    logits = modelo(X_tensor)
    probs = torch.softmax(logits, dim=1)
    clase = torch.argmax(probs, dim=1).item()
    confianza = probs[0, clase].item()

print(f"Predicción: {'Bajista' if clase == 0 else 'Alcista'} ({confianza:.2%})")
```

### Evaluación

```python
from src.model.utils import evaluar_modelo

# Evaluar en conjunto de prueba
metricas = evaluar_modelo(
    modelo, 
    X_test,  # (n_samples, 30, 50)
    y_test,  # (n_samples,) o (n_samples, 2) one-hot
    return_bins=[-np.inf, 0, np.inf]  # Bins para 2 clases
)

print(f"Accuracy: {metricas['overall_accuracy']:.2%}")
print(f"Por clase: {metricas['per_class_accuracy']}")
```

## Requisitos de Datos

Para reproducir el 85.67% de accuracy, los datos deben tener:

1. **30 timesteps** de historia
2. **50 features** (características técnicas/fundamentales)
3. **Clasificación binaria** (0: bajista, 1: alcista)
4. Normalización apropiada (los datos de entrenamiento originales)

## Arquitectura en Código

### ModelConfig (config.py)

```python
@dataclass
class ModelConfig:
    # Datos
    sequence_length: int = 30
    n_features: int = 50
    n_classes: int = 2
    
    # CNN
    cnn_filters_1: int = 128
    cnn_filters_2: int = 256
    cnn_filters_3: int = 256
    cnn_filters_4: int = 256
    cnn_filters_5: int = 256
    cnn_dropout: float = 0.3
    
    # LSTM
    lstm_hidden_size: int = 256
    lstm_num_layers: int = 3
    lstm_dropout: float = 0.3
    
    # Transformer
    use_transformer: bool = True
    transformer_heads: int = 4
    transformer_layers: int = 1
    
    # Dense
    dense_hidden_1: int = 256
    dense_hidden_2: int = 128
    dense_hidden_3: int = 64
    dense_dropout: float = 0.35
    
    # Entrenamiento
    learning_rate: float = 0.0001
    weight_decay: float = 0.005
    label_smoothing: float = 0.1
```

### Flujo Forward

```
Input (batch, 30, 50)
  ↓
Transpose → (batch, 50, 30)
  ↓
5× CNN + BatchNorm + ReLU + Dropout → (batch, 256, 30)
  ↓
Transpose → (batch, 30, 256)
  ↓
3× BiLSTM → (batch, 30, 512)
  ↓
Transformer (4 heads) → (batch, 30, 512)
  ↓
Attention → (batch, 512)
  ↓
4× Dense + BatchNorm + ReLU + Dropout → (batch, 2)
  ↓
Logits (batch, 2)
```

## Notas Técnicas

### PyTorch Compatibility

El modelo usa `weights_only=False` al cargar checkpoints Lightning (PyTorch 2.6+). El checkpoint incluye un `criterion.weight` extra que se ignora con `strict=False`.

### Memory Footprint

- **Modelo:** ~30 MB (7.7M params × 4 bytes)
- **Checkpoint completo:** 87.8 MB (incluye optimizer states)
- **Batch inference:** ~50 MB por batch de 16

### Performance

- **Inferencia:** ~10ms por sample en CPU
- **Entrenamiento:** ~500ms por batch (GPU recomendada)

## Referencias

- **Checkpoint:** Época 99, val_acc=0.8567, val_loss=0.4391
- **Fecha entrenamiento:** Original (fecha desconocida)
- **Framework:** PyTorch Lightning
- **Python:** 3.13.9
- **PyTorch:** 2.9.1
