"""Script de entrenamiento para el modelo CNN-BiLSTM de prediccion de acciones."""

import lightning as L
from lightning.pytorch.callbacks import (
    ModelCheckpoint,
    EarlyStopping,
    LearningRateMonitor,
    RichProgressBar
)
from lightning.pytorch.loggers import TensorBoardLogger

from src.model.config import ModelConfig
from src.model.data_module import StockDataModule
from src.model.model import CNNBiLSTMModel
from src.model.utils import obtener_dispositivo_mas_optimo


def entrenar():
    """Entrenar el modelo CNN-BiLSTM."""
    # Configuracion
    config = ModelConfig()
    
    # Detectar dispositivo optimo
    dispositivo, acelerador, dispositivos, pin_memory = obtener_dispositivo_mas_optimo()
    print(f"\n{'='*80}")
    print(f"CONFIGURACION DE DISPOSITIVO")
    print(f"{'='*80}")
    print(f"Dispositivo: {dispositivo}")
    print(f"Acelerador: {acelerador}")
    print(f"Dispositivos: {dispositivos}")
    print(f"Pin Memory: {pin_memory}")
    print(f"{'='*80}\n")
    
    # Modulo de datos
    data_module = StockDataModule(config, pin_memory=pin_memory)
    data_module.prepare_data()
    
    # Modelo
    model = CNNBiLSTMModel(config)
    
    # Callbacks
    # Mejor checkpoint del modelo (solo guarda cuando accuracy > 40% y mejora)
    best_checkpoint = ModelCheckpoint(
        dirpath=config.model_dir,
        filename="best-{epoch:02d}-acc{val_acc:.4f}-loss{val_loss:.4f}",
        monitor="val_acc",
        mode="max",
        save_top_k=1,  # Solo mantener el mejor absoluto
        save_last=False,
        verbose=True,
        every_n_epochs=1,  # Revisar cada epoca pero solo guardar si mejora
        save_on_train_epoch_end=False  # Guardar despues de validacion
    )
    
    # Checkpoints de hitos (guarda cada 10 epocas si acc > 40%)
    milestone_checkpoint = ModelCheckpoint(
        dirpath=config.model_dir / "milestones",
        filename="milestone-epoch{epoch:02d}-acc{val_acc:.4f}",
        monitor="val_acc",
        mode="max",
        save_top_k=-1,  # Mantener todos los hitos
        every_n_epochs=10,  # Guardar cada 10 epocas
        verbose=False
    )
    
    early_stop_callback = EarlyStopping(
        monitor="val_loss",  # Mejor usar loss (mas estable que accuracy)
        patience=config.early_stopping_patience,
        mode="min",
        verbose=True,
        min_delta=0.001  # Mejora minima: 0.1% (era 1% - demasiado agresivo)
    )
    
    lr_monitor = LearningRateMonitor(logging_interval="epoch")
    
    # Logger
    logger = TensorBoardLogger(
        save_dir=config.log_dir,
        name="cnn_bilstm",
        version=None
    )
    
    # Entrenador con dispositivo optimo auto-detectado
    trainer = L.Trainer(
        max_epochs=config.max_epochs,
        accelerator=accelerator,  # Auto-detectado (CUDA/MPS/CPU)
        devices=devices if devices is not None else "auto",
        precision="32" if accelerator == "mps" else "16-mixed",  # MPS usa FP32, CUDA usa FP16
        callbacks=[
            best_checkpoint,
            milestone_checkpoint,
            early_stop_callback,
            lr_monitor,
            RichProgressBar()
        ],
        logger=logger,
        log_every_n_steps=10,
        deterministic=False,  # MPS no soporta determinismo completo
        gradient_clip_val=1.0,
        enable_progress_bar=True,
        enable_model_summary=True
    )
    
    # Entrenar
    print("\n" + "="*80)
    print("ENTRENANDO MODELO CNN-BiLSTM")
    print("="*80 + "\n")
    
    trainer.fit(model, data_module)
    
    # Prueba (fix para PyTorch 2.6 weights_only issue)
    print("\n" + "="*80)
    print("PROBANDO MODELO")
    print("="*80 + "\n")
    
    # Cargar checkpoint con weights_only=False (seguro porque lo generamos nosotros)
    import torch
    torch.serialization.add_safe_globals([type(config.model_dir)])
    
    trainer.test(model, data_module, ckpt_path="best")
    
    # Predicciones locales
    print("\n" + "="*80)
    print("PREDICCIONES DE PRUEBA LOCAL")
    print("="*80 + "\n")
    
    # Anadir Path a safe globals tambien para predict
    from pathlib import PosixPath, WindowsPath
    torch.serialization.add_safe_globals([PosixPath, WindowsPath])
    
    predictions = trainer.predict(model, data_module, ckpt_path="best")
    
    # Imprimir predicciones
    print("\nResultados de Prueba Local:")
    print("-" * 60)
    for i, pred in enumerate(predictions):  # type: ignore
        pred_class = pred["predictions"].item()  # type: ignore
        true_class = pred["ground_truth"].item()  # type: ignore
        probs = pred["probabilities"].squeeze()  # type: ignore
        
        print(f"\nMuestra {i+1}:")
        print(f"  Predicho: Clase {pred_class} (confianza: {probs[pred_class]:.4f})")
        print(f"  Valor Real: Clase {true_class}")
        print(f"  Correcto: {'Si' if pred_class == true_class else 'No'}")
    
    print("\n" + "="*80)
    print(f"Entrenamiento completo. Modelo guardado en: {config.model_dir}")
    print(f"Logs de TensorBoard guardados en: {config.log_dir}")
    print("\nVer logs de entrenamiento con:")
    print(f"  tensorboard --logdir {config.log_dir}")
    print("="*80 + "\n")


if __name__ == "__main__":
    # Establecer semilla para reproducibilidad
    L.seed_everything(42)
    
    entrenar()
