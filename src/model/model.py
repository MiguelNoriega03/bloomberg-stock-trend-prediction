"""Modelo CNN-BiLSTM con Transformer para prediccion de acciones - Arquitectura v2.0."""

import torch
import torch.nn as nn
import lightning as L
from torchmetrics import Accuracy, F1Score, ConfusionMatrix

from src.model.config import ModelConfig


class CNNBiLSTMModel(L.LightningModule):
    """Modelo CNN-BiLSTM con Transformer v2.0 para prediccion de tendencias.
    
    Arquitectura v2.0 (7.7M parametros):
        - 5 capas CNN con BatchNorm (128 -> 256 -> 256 -> 256 -> 256)
        - 3 capas BiLSTM bidireccionales (256 hidden units)
        - 1 capa Transformer (4 heads, 1 layer)
        - Mecanismo de atencion
        - 4 capas densas con BatchNorm (512 -> 256 -> 128 -> 64 -> n_classes)
    """
    
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.save_hyperparameters(vars(config))
        self.config = config
        
        # 5 Capas CNN con BatchNorm
        self.conv1 = nn.Conv1d(
            in_channels=config.n_features,
            out_channels=config.cnn_filters_1,
            kernel_size=config.cnn_kernel_size,
            padding="same"
        )
        self.bn1 = nn.BatchNorm1d(config.cnn_filters_1)
        
        self.conv2 = nn.Conv1d(
            in_channels=config.cnn_filters_1,
            out_channels=config.cnn_filters_2,
            kernel_size=config.cnn_kernel_size,
            padding="same"
        )
        self.bn2 = nn.BatchNorm1d(config.cnn_filters_2)
        
        self.conv3 = nn.Conv1d(
            in_channels=config.cnn_filters_2,
            out_channels=config.cnn_filters_3,
            kernel_size=config.cnn_kernel_size,
            padding="same"
        )
        self.bn3 = nn.BatchNorm1d(config.cnn_filters_3)
        
        self.conv4 = nn.Conv1d(
            in_channels=config.cnn_filters_3,
            out_channels=config.cnn_filters_4,
            kernel_size=config.cnn_kernel_size,
            padding="same"
        )
        self.bn4 = nn.BatchNorm1d(config.cnn_filters_4)
        
        self.conv5 = nn.Conv1d(
            in_channels=config.cnn_filters_4,
            out_channels=config.cnn_filters_5,
            kernel_size=config.cnn_kernel_size,
            padding="same"
        )
        self.bn5 = nn.BatchNorm1d(config.cnn_filters_5)
        
        self.cnn_dropout = nn.Dropout(config.cnn_dropout)
        
        # 3 Capas BiLSTM bidireccionales
        self.lstm = nn.LSTM(
            input_size=config.cnn_filters_5,
            hidden_size=config.lstm_hidden_size,
            num_layers=config.lstm_num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=config.lstm_dropout if config.lstm_num_layers > 1 else 0
        )
        
        # Dimension de salida LSTM (bidireccional)
        lstm_output_dim = config.lstm_hidden_size * 2
        
        # Transformer (opcional)
        self.use_transformer = config.use_transformer
        if self.use_transformer:
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=lstm_output_dim,
                nhead=config.transformer_heads,
                dim_feedforward=lstm_output_dim * 2,
                dropout=config.lstm_dropout,
                batch_first=True
            )
            self.transformer = nn.TransformerEncoder(
                encoder_layer,
                num_layers=config.transformer_layers
            )
        
        # Mecanismo de atencion
        self.attention = nn.Linear(lstm_output_dim, 1)
        
        # 4 Capas densas con BatchNorm
        self.fc1 = nn.Linear(lstm_output_dim, config.dense_hidden_1)
        self.bn_fc1 = nn.BatchNorm1d(config.dense_hidden_1)
        
        self.fc2 = nn.Linear(config.dense_hidden_1, config.dense_hidden_2)
        self.bn_fc2 = nn.BatchNorm1d(config.dense_hidden_2)
        
        self.fc3 = nn.Linear(config.dense_hidden_2, config.dense_hidden_3)
        self.bn_fc3 = nn.BatchNorm1d(config.dense_hidden_3)
        
        self.fc4 = nn.Linear(config.dense_hidden_3, config.n_classes)
        
        self.dense_dropout = nn.Dropout(config.dense_dropout)
        
        # Funcion de perdida con label smoothing
        self.criterion = nn.CrossEntropyLoss(label_smoothing=config.label_smoothing)
        
        # Metricas
        self.train_acc = Accuracy(task="multiclass", num_classes=config.n_classes)
        self.val_acc = Accuracy(task="multiclass", num_classes=config.n_classes)
        self.test_acc = Accuracy(task="multiclass", num_classes=config.n_classes)
        
        self.val_f1 = F1Score(task="multiclass", num_classes=config.n_classes, average="weighted")
        self.test_f1 = F1Score(task="multiclass", num_classes=config.n_classes, average="weighted")
        
        self.test_confusion = ConfusionMatrix(task="multiclass", num_classes=config.n_classes)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass con arquitectura v2.0.
        
        Args:
            x: Tensor de entrada (batch_size, sequence_length, n_features)
            
        Returns:
            Logits de salida (batch_size, n_classes)
        """
        # Transponer para CNN: (batch, features, seq_len)
        x = x.transpose(1, 2)
        
        # 5 Capas CNN con BatchNorm, ReLU y Dropout
        x = torch.relu(self.bn1(self.conv1(x)))
        x = self.cnn_dropout(x)
        
        x = torch.relu(self.bn2(self.conv2(x)))
        x = self.cnn_dropout(x)
        
        x = torch.relu(self.bn3(self.conv3(x)))
        x = self.cnn_dropout(x)
        
        x = torch.relu(self.bn4(self.conv4(x)))
        x = self.cnn_dropout(x)
        
        x = torch.relu(self.bn5(self.conv5(x)))
        x = self.cnn_dropout(x)
        
        # Transponer para LSTM: (batch, seq_len, features)
        x = x.transpose(1, 2)
        
        # 3 Capas BiLSTM
        lstm_out, _ = self.lstm(x)
        
        # Transformer (opcional)
        if self.use_transformer:
            lstm_out = self.transformer(lstm_out)
        
        # Atencion: calcular pesos de atencion sobre secuencia temporal
        attention_weights = torch.softmax(self.attention(lstm_out), dim=1)
        attended = torch.sum(attention_weights * lstm_out, dim=1)
        
        # 4 Capas densas con BatchNorm, ReLU y Dropout
        x = torch.relu(self.bn_fc1(self.fc1(attended)))
        x = self.dense_dropout(x)
        
        x = torch.relu(self.bn_fc2(self.fc2(x)))
        x = self.dense_dropout(x)
        
        x = torch.relu(self.bn_fc3(self.fc3(x)))
        x = self.dense_dropout(x)
        
        # Capa de salida (sin activacion)
        logits = self.fc4(x)
        
        return logits
    
    def training_step(self, batch, batch_idx):
        """Paso de entrenamiento."""
        x, y = batch
        logits = self(x)
        
        # Manejar one-hot o indices de clase
        if y.dim() > 1 and y.size(1) > 1:
            y = torch.argmax(y, dim=1)
        
        loss = self.criterion(logits, y)
        
        # Metricas
        preds = torch.argmax(logits, dim=1)
        self.train_acc(preds, y)
        
        self.log('train_loss', loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log('train_acc', self.train_acc, on_step=False, on_epoch=True, prog_bar=True)
        
        return loss
    
    def validation_step(self, batch, batch_idx):
        """Paso de validacion."""
        x, y = batch
        logits = self(x)
        
        # Manejar one-hot o indices de clase
        if y.dim() > 1 and y.size(1) > 1:
            y = torch.argmax(y, dim=1)
        
        loss = self.criterion(logits, y)
        
        preds = torch.argmax(logits, dim=1)
        self.val_acc(preds, y)
        self.val_f1(preds, y)
        
        self.log('val_loss', loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log('val_acc', self.val_acc, on_step=False, on_epoch=True, prog_bar=True)
        self.log('val_f1', self.val_f1, on_step=False, on_epoch=True, prog_bar=False)
    
    def test_step(self, batch, batch_idx):
        """Paso de prueba."""
        x, y = batch
        logits = self(x)
        
        # Manejar one-hot o indices de clase
        if y.dim() > 1 and y.size(1) > 1:
            y = torch.argmax(y, dim=1)
        
        loss = self.criterion(logits, y)
        
        preds = torch.argmax(logits, dim=1)
        self.test_acc(preds, y)
        self.test_f1(preds, y)
        self.test_confusion.update(preds, y)
        
        self.log('test_loss', loss, on_step=False, on_epoch=True)
        self.log('test_acc', self.test_acc, on_step=False, on_epoch=True)
        self.log('test_f1', self.test_f1, on_step=False, on_epoch=True)
    
    def predict_step(self, batch, batch_idx):
        """Paso de prediccion."""
        x, y = batch
        logits = self(x)
        probs = torch.softmax(logits, dim=1)
        preds = torch.argmax(logits, dim=1)
        
        # Manejar one-hot o indices de clase
        if y.dim() > 1 and y.size(1) > 1:
            y = torch.argmax(y, dim=1)
        
        return {
            "predictions": preds,
            "probabilities": probs,
            "ground_truth": y
        }
    
    def configure_optimizers(self):
        """Configurar optimizador y scheduler."""
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay
        )
        
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=0.5,
            patience=5,
            verbose=True
        )
        
        return {
            'optimizer': optimizer,
            'lr_scheduler': {
                'scheduler': scheduler,
                'monitor': 'val_loss',
                'interval': 'epoch',
                'frequency': 1
            }
        }

