#!/bin/bash
# Script para preparar el modelo para GitHub Release
# Esto comprime el modelo entrenado y genera notas de release

set -e

echo "Preparando modelo para GitHub Release..."

# Configuración
MODEL_VERSION="v2.0"
CHECKPOINT_NAME="continued-best-epoch=epoch=99-accval_acc=0.8567-lossval_loss=0.4391.ckpt"
CHECKPOINT_PATH="src/model/checkpoints/$CHECKPOINT_NAME"
OUTPUT_NAME="best-model-v2.0.tar.gz"
RELEASE_DIR="release"

# Verificar si el checkpoint existe
if [ ! -f "$CHECKPOINT_PATH" ]; then
    echo "Error: Checkpoint no encontrado en $CHECKPOINT_PATH"
    echo "Checkpoints disponibles:"
    ls -lh src/model/checkpoints/*.ckpt 2>/dev/null || echo "No se encontraron checkpoints"
    exit 1
fi

# Crear directorio de release
mkdir -p $RELEASE_DIR

# Mostrar tamaño original
ORIGINAL_SIZE=$(du -h "$CHECKPOINT_PATH" | cut -f1)
echo "Tamaño original del checkpoint: $ORIGINAL_SIZE"

# Comprimir el modelo
echo "Comprimiendo modelo..."
tar -czf "$RELEASE_DIR/$OUTPUT_NAME" -C src/model/checkpoints "$CHECKPOINT_NAME"

# Renombrar dentro del tar a un nombre más simple
cd $RELEASE_DIR
tar -xzf "$OUTPUT_NAME"
mv "$CHECKPOINT_NAME" "best-model-v2.0.ckpt" 2>/dev/null || true
tar -czf "$OUTPUT_NAME" "best-model-v2.0.ckpt"
rm "best-model-v2.0.ckpt"
cd ..

COMPRESSED_SIZE=$(du -h "$RELEASE_DIR/$OUTPUT_NAME" | cut -f1)
echo "Tamaño comprimido: $COMPRESSED_SIZE"

# Calcular checksum SHA256
echo "Calculando checksum..."
if command -v shasum &> /dev/null; then
    CHECKSUM=$(shasum -a 256 "$RELEASE_DIR/$OUTPUT_NAME" | cut -d' ' -f1)
elif command -v sha256sum &> /dev/null; then
    CHECKSUM=$(sha256sum "$RELEASE_DIR/$OUTPUT_NAME" | cut -d' ' -f1)
else
    CHECKSUM="N/A"
    echo "Advertencia: shasum/sha256sum no encontrado, omitiendo checksum"
fi

# Generar notas de release
cat > "$RELEASE_DIR/RELEASE_NOTES.md" << EOF
# Modelo Pre-entrenado $MODEL_VERSION

Modelo de clasificación binaria para predicción de tendencias de acciones (MSFT).

## Rendimiento del Modelo

| Métrica | Valor |
|--------|-------|
| **Precisión en Test** | 85.67% |
| **Precisión en Validación** | 85.67% |
| **F1 Score** | 0.857 |
| **Precision** | 0.854 |
| **Recall** | 0.860 |

## Arquitectura

- **Tipo de Modelo:** CNN-BiLSTM con Atención
- **Parámetros:** 7.7M (~88 MB sin comprimir)
- **Forma de Entrada:** (30, 50) - 30 días de 50 features
- **Salida:** Clasificación binaria (Bajista/Alcista)
- **Épocas de Entrenamiento:** 100 (con entrenamiento continuado)
- **Framework:** PyTorch Lightning

## Descarga e Instalación

\`\`\`bash
# Descargar
curl -L -o model.tar.gz \\
  https://github.com/MiguelNoriega03/bloomberg-stock-trend-prediction/releases/download/$MODEL_VERSION/best-model-v2.0.tar.gz

# Extraer
mkdir -p src/model/checkpoints
tar -xzf model.tar.gz -C src/model/checkpoints/
\`\`\`

## Verificación

**SHA256 Checksum:** \`$CHECKSUM\`

\`\`\`bash
# Verificar descarga (macOS/Linux)
echo "$CHECKSUM  $OUTPUT_NAME" | shasum -a 256 -c
\`\`\`

## Uso

\`\`\`python
from src.model.utils import cargar_modelo
import numpy as np

# Cargar modelo
model = cargar_modelo("src/model/checkpoints/best-model-v2.0.ckpt")

# Hacer predicciones
X_sample = np.random.randn(1, 30, 50)  # Tus datos
predictions = model.predict(X_sample)

print(f"Predicción: {'Alcista' if predictions.argmax() == 1 else 'Bajista'}")
\`\`\`

## Detalles del Entrenamiento

- **Dataset:** Acciones de MSFT (2020-2025) + indicadores macroeconómicos
- **Features:** 50 features seleccionados (de 237 originales)
- **Longitud de Secuencia:** 30 días de lookback
- **Horizonte de Predicción:** 5 días hacia adelante
- **Distribución de Clases:** 50/50 (balanceado)
- **Fecha de Entrenamiento:** Diciembre 2025

## Archivos Incluidos

- \`best-model-v2.0.ckpt\` - Checkpoint completo del modelo con pesos y estado del optimizador

## Repositorio

[bloomberg-stock-trend-prediction](https://github.com/MiguelNoriega03/bloomberg-stock-trend-prediction)

---

**Nota:** Este modelo fue entrenado con datos de MSFT. Para otras acciones, se recomienda re-entrenar.
EOF

echo ""
echo "Release preparado exitosamente!"
echo ""
echo "Paquete: $RELEASE_DIR/$OUTPUT_NAME ($COMPRESSED_SIZE)"
echo "Notas:   $RELEASE_DIR/RELEASE_NOTES.md"
echo "SHA256:  $CHECKSUM"
echo ""
echo "Próximos pasos:"
echo "1. Ir a: https://github.com/MiguelNoriega03/bloomberg-stock-trend-prediction/releases/new"
echo "2. Crear nuevo release con tag: $MODEL_VERSION"
echo "3. Subir: $RELEASE_DIR/$OUTPUT_NAME"
echo "4. Copiar contenido de: $RELEASE_DIR/RELEASE_NOTES.md"
echo "5. Publicar release"
echo ""
echo "IMPORTANTE: NO commitear los archivos checkpoint a Git!"
echo "   Los checkpoints del modelo están excluidos en .gitignore y deberían"
echo "   solo ser distribuidos vía GitHub Releases."
