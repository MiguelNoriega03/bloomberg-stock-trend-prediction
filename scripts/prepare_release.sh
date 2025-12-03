#!/bin/bash
# Script to prepare model for GitHub Release
# This compresses the trained model and generates release notes

set -e

echo "🚀 Preparing model for GitHub Release..."

# Configuration
MODEL_VERSION="v2.0"
CHECKPOINT_NAME="continued-best-epoch=epoch=99-accval_acc=0.8567-lossval_loss=0.4391.ckpt"
CHECKPOINT_PATH="src/model/checkpoints/$CHECKPOINT_NAME"
OUTPUT_NAME="best-model-v2.0.tar.gz"
RELEASE_DIR="release"

# Check if checkpoint exists
if [ ! -f "$CHECKPOINT_PATH" ]; then
    echo "❌ Error: Checkpoint not found at $CHECKPOINT_PATH"
    echo "Available checkpoints:"
    ls -lh src/model/checkpoints/*.ckpt 2>/dev/null || echo "No checkpoints found"
    exit 1
fi

# Create release directory
mkdir -p $RELEASE_DIR

# Display original size
ORIGINAL_SIZE=$(du -h "$CHECKPOINT_PATH" | cut -f1)
echo "📊 Original checkpoint size: $ORIGINAL_SIZE"

# Compress the model
echo "🗜️  Compressing model..."
tar -czf "$RELEASE_DIR/$OUTPUT_NAME" -C src/model/checkpoints "$CHECKPOINT_NAME"

# Rename inside the tar to a simpler name
cd $RELEASE_DIR
tar -xzf "$OUTPUT_NAME"
mv "$CHECKPOINT_NAME" "best-model-v2.0.ckpt" 2>/dev/null || true
tar -czf "$OUTPUT_NAME" "best-model-v2.0.ckpt"
rm "best-model-v2.0.ckpt"
cd ..

COMPRESSED_SIZE=$(du -h "$RELEASE_DIR/$OUTPUT_NAME" | cut -f1)
echo "✅ Compressed size: $COMPRESSED_SIZE"

# Calculate SHA256 checksum
echo "🔐 Calculating checksum..."
if command -v shasum &> /dev/null; then
    CHECKSUM=$(shasum -a 256 "$RELEASE_DIR/$OUTPUT_NAME" | cut -d' ' -f1)
elif command -v sha256sum &> /dev/null; then
    CHECKSUM=$(sha256sum "$RELEASE_DIR/$OUTPUT_NAME" | cut -d' ' -f1)
else
    CHECKSUM="N/A"
    echo "⚠️  Warning: shasum/sha256sum not found, skipping checksum"
fi

# Generate release notes
cat > "$RELEASE_DIR/RELEASE_NOTES.md" << EOF
# Pre-trained Model $MODEL_VERSION

Binary classification model for stock trend prediction (MSFT).

## 📊 Model Performance

| Metric | Value |
|--------|-------|
| **Test Accuracy** | 85.67% |
| **Validation Accuracy** | 85.67% |
| **F1 Score** | 0.857 |
| **Precision** | 0.854 |
| **Recall** | 0.860 |

## 🏗️ Architecture

- **Model Type:** CNN-BiLSTM with Attention
- **Parameters:** 7.7M (~88 MB uncompressed)
- **Input Shape:** (30, 50) - 30 days of 50 features
- **Output:** Binary classification (Bajista/Alcista)
- **Training Epochs:** 100 (with continued training)
- **Framework:** PyTorch Lightning

## 📥 Download & Installation

\`\`\`bash
# Download
curl -L -o model.tar.gz \\
  https://github.com/MiguelNoriega03/bloomberg-stock-trend-prediction/releases/download/$MODEL_VERSION/best-model-v2.0.tar.gz

# Extract
mkdir -p src/model/checkpoints
tar -xzf model.tar.gz -C src/model/checkpoints/
\`\`\`

## 🔐 Verification

**SHA256 Checksum:** \`$CHECKSUM\`

\`\`\`bash
# Verify download (macOS/Linux)
echo "$CHECKSUM  $OUTPUT_NAME" | shasum -a 256 -c
\`\`\`

## 📖 Usage

\`\`\`python
from src.model.utils import load_model
import numpy as np

# Load model
model = load_model("src/model/checkpoints/best-model-v2.0.ckpt")

# Make predictions
X_sample = np.random.randn(1, 30, 50)  # Your data
predictions = model.predict(X_sample)

print(f"Prediction: {'Alcista 📈' if predictions.argmax() == 1 else 'Bajista 📉'}")
\`\`\`

## 📚 Training Details

- **Dataset:** MSFT stock (2020-2025) + macroeconomic indicators
- **Features:** 50 selected features (from 237 original)
- **Sequence Length:** 30 days lookback
- **Prediction Horizon:** 5 days forward
- **Class Distribution:** 50/50 (balanced)
- **Training Date:** December 2025

## 📄 Files Included

- \`best-model-v2.0.ckpt\` - Full model checkpoint with weights and optimizer state

## 🔗 Repository

[bloomberg-stock-trend-prediction](https://github.com/MiguelNoriega03/bloomberg-stock-trend-prediction)

---

**Note:** This model was trained on MSFT data. For other stocks, retraining is recommended.
EOF

echo ""
echo "✅ Release prepared successfully!"
echo ""
echo "📦 Package: $RELEASE_DIR/$OUTPUT_NAME ($COMPRESSED_SIZE)"
echo "📝 Notes:   $RELEASE_DIR/RELEASE_NOTES.md"
echo "🔐 SHA256:  $CHECKSUM"
echo ""
echo "📋 Next steps:"
echo "1. Go to: https://github.com/MiguelNoriega03/bloomberg-stock-trend-prediction/releases/new"
echo "2. Create new release with tag: $MODEL_VERSION"
echo "3. Upload: $RELEASE_DIR/$OUTPUT_NAME"
echo "4. Copy content from: $RELEASE_DIR/RELEASE_NOTES.md"
echo "5. Publish release"
echo ""
echo "⚠️  IMPORTANT: Do NOT commit the checkpoint files to Git!"
echo "   Model checkpoints are excluded in .gitignore and should only"
echo "   be distributed via GitHub Releases."
