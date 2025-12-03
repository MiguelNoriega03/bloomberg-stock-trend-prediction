"""Funciones de utilidad para evaluacion y visualizacion del modelo."""

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from torchmetrics import ConfusionMatrix

from src.model.model import CNNBiLSTMModel
from src.model.config import ModelConfig


def obtener_dispositivo_mas_optimo():
    cuda_available = torch.cuda.is_available()
    mps_available = getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available()

    if cuda_available:
        device = torch.device("cuda")
        accelerator = "gpu"
        devices = 1
    elif mps_available:
        device = torch.device("mps")
        accelerator = "mps"
        devices = 1
    else:
        device = torch.device("cpu")
        accelerator = "cpu"
        devices = None

    pin_memory = True if cuda_available else False
    return device, accelerator, devices, pin_memory


def cargar_modelo(checkpoint_path: str | Path) -> CNNBiLSTMModel:
    """
    Cargar modelo entrenado desde checkpoint.
    
    Args:
        checkpoint_path: Ruta al archivo checkpoint
        
    Returns:
        Modelo cargado
    
    Nota:
        PyTorch 2.6+ cambió weights_only=True por defecto.
        Lightning checkpoints contienen objetos Python que requieren weights_only=False.
        Solo usar con checkpoints confiables.
    """
    import torch
    import inspect
    from src.model.config import ModelConfig
    
    # Cargar checkpoint con weights_only=False (necesario para Lightning)
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    
    # Extraer hiperparámetros y filtrar solo los válidos para ModelConfig
    hparams = checkpoint.get('hyper_parameters', {})
    
    # Obtener parámetros válidos de ModelConfig
    valid_params = set(inspect.signature(ModelConfig.__init__).parameters.keys()) - {'self'}
    
    # Filtrar solo parámetros válidos
    filtered_hparams = {k: v for k, v in hparams.items() if k in valid_params}
    
    # Crear config desde hiperparámetros filtrados
    config = ModelConfig(**filtered_hparams)
    
    # Crear modelo
    model = CNNBiLSTMModel(config)
    
    # Cargar pesos (con strict=False para permitir arquitecturas diferentes)
    model.load_state_dict(checkpoint['state_dict'], strict=False)
    model.eval()
    
    return model


def predecir_muestra(
    model: CNNBiLSTMModel,
    X: np.ndarray,
    return_bins: list[float] | None = None
) -> dict:
    """
    Hacer prediccion para una sola muestra.
    
    Args:
        model: Modelo entrenado
        X: Secuencia de entrada (seq_length, n_features) o (1, seq_length, n_features)
        return_bins: Bordes de bins para interpretar predicciones
        
    Returns:
        Diccionario con resultados de prediccion
    """
    if return_bins is None:
        return_bins = [-np.inf, -6.11, -3.81, -2.22, -1.05, -0.20, 0.64, 
                       1.42, 2.25, 3.31, 4.60, 6.71, np.inf]
    
    # Asegurar forma correcta
    if X.ndim == 2:
        X = X[np.newaxis, :]  # Agregar dimension de batch
    
    # Convertir a tensor
    X_tensor = torch.FloatTensor(X)
    
    # Predecir
    with torch.no_grad():
        logits = model(X_tensor)
        probs = torch.softmax(logits, dim=1)
        pred_class = torch.argmax(probs, dim=1).item()
        confidence = probs[0, pred_class].item()  # type: ignore
    
    # Interpretar prediccion
    bin_start = return_bins[pred_class]  # type: ignore
    bin_end = return_bins[pred_class + 1]  # type: ignore
    
    return {
        "predicted_class": pred_class,
        "confidence": confidence,
        "all_probabilities": probs[0].numpy(),
        "bin_range": (bin_start, bin_end),
        "interpretation": f"Retorno esperado: {bin_start:.2f}% a {bin_end:.2f}%"
    }


def graficar_matriz_confusion(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    return_bins: list[float] | None = None,
    save_path: str | Path | None = None
):
    """
    Graficar matriz de confusion.
    
    Args:
        y_true: Etiquetas reales (indices de clase)
        y_pred: Etiquetas predichas (indices de clase)
        return_bins: Bordes de bins para etiquetas
        save_path: Ruta para guardar grafico
    """
    if return_bins is None:
        return_bins = [-np.inf, -6.11, -3.81, -2.22, -1.05, -0.20, 0.64, 
                       1.42, 2.25, 3.31, 4.60, 6.71, np.inf]
    
    # Crear etiquetas
    labels = []
    for i in range(len(return_bins) - 1):
        start = return_bins[i]
        end = return_bins[i + 1]
        if np.isinf(start):
            labels.append(f"< {end:.1f}%")
        elif np.isinf(end):
            labels.append(f"> {start:.1f}%")
        else:
            labels.append(f"{start:.1f}% a {end:.1f}%")
    
    # Calcular matriz de confusion
    cm_metric = ConfusionMatrix(task="multiclass", num_classes=len(labels))
    cm = cm_metric(torch.tensor(y_pred), torch.tensor(y_true)).numpy()
    
    # Graficar
    plt.figure(figsize=(14, 12))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        cbar_kws={"label": "Count"}
    )
    plt.xlabel("Predicho", fontsize=12)
    plt.ylabel("Real", fontsize=12)
    plt.title("Matriz de Confusion - Prediccion de Retornos de Acciones", fontsize=14, pad=20)
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Matriz de confusion guardada en {save_path}")
    else:
        plt.show()
    
    plt.close()


def graficar_distribucion_prediccion(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    return_bins: list[float] | None = None,
    save_path: str | Path | None = None
):
    """
    Graficar distribucion de predicciones vs valores reales.
    
    Args:
        y_true: Etiquetas reales (indices de clase)
        y_pred: Etiquetas predichas (indices de clase)
        return_bins: Bordes de bins para etiquetas
        save_path: Ruta para guardar grafico
    """
    if return_bins is None:
        return_bins = [-np.inf, -6.11, -3.81, -2.22, -1.05, -0.20, 0.64, 
                       1.42, 2.25, 3.31, 4.60, 6.71, np.inf]
    
    # Contar distribuciones
    true_counts = np.bincount(y_true, minlength=len(return_bins) - 1)
    pred_counts = np.bincount(y_pred, minlength=len(return_bins) - 1)
    
    # Crear etiquetas
    labels = [f"Bin {i}" for i in range(len(return_bins) - 1)]
    
    # Graficar
    fig, ax = plt.subplots(figsize=(14, 6))
    
    x = np.arange(len(labels))
    width = 0.35
    
    ax.bar(x - width/2, true_counts, width, label="Valores Reales", alpha=0.8)
    ax.bar(x + width/2, pred_counts, width, label="Predicciones", alpha=0.8)
    
    ax.set_xlabel("Bin de Retorno", fontsize=12)
    ax.set_ylabel("Conteo", fontsize=12)
    ax.set_title("Distribucion: Predicciones vs Valores Reales", fontsize=14, pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Grafico de distribucion guardado en {save_path}")
    else:
        plt.show()
    
    plt.close()


def evaluar_modelo(
    model: CNNBiLSTMModel,
    X_test: np.ndarray,
    y_test: np.ndarray,
    return_bins: list[float] | None = None,
    save_dir: str | Path | None = None
) -> dict:
    """
    Evaluacion completa del modelo.
    
    Args:
        model: Modelo entrenado
        X_test: Datos de prueba
        y_test: Etiquetas de prueba (codificacion one-hot o indices de clase)
        return_bins: Bordes de bins para interpretacion
        save_dir: Directorio para guardar graficos
        
    Returns:
        Diccionario con metricas de evaluacion
    """
    if return_bins is None:
        return_bins = [-np.inf, -6.11, -3.81, -2.22, -1.05, -0.20, 0.64, 
                       1.42, 2.25, 3.31, 4.60, 6.71, np.inf]
    
    if save_dir:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
    
    # Convertir a tensores
    X_tensor = torch.FloatTensor(X_test)
    
    # Manejar one-hot o indices de clase
    if y_test.ndim > 1 and y_test.shape[1] > 1:
        # One-hot encoding
        y_indices = np.argmax(y_test, axis=1)
    else:
        # Indices de clase
        y_indices = y_test.flatten()
    
    # Predecir
    model.eval()
    with torch.no_grad():
        logits = model(X_tensor)
        probs = torch.softmax(logits, dim=1)
        preds = torch.argmax(logits, dim=1).numpy()
    
    # Calcular metricas
    accuracy = np.mean(preds == y_indices)
    
    # Precision por clase
    per_class_acc = []
    for i in range(len(return_bins) - 1):
        mask = y_indices == i
        if mask.sum() > 0:
            class_acc = np.mean(preds[mask] == i)
            per_class_acc.append(class_acc)
        else:
            per_class_acc.append(0.0)
    
    # Graficar matriz de confusion
    if save_dir:
        graficar_matriz_confusion(
            y_indices,
            preds,
            return_bins,
            save_dir / "confusion_matrix.png"
        )
        graficar_distribucion_prediccion(
            y_indices,
            preds,
            return_bins,
            save_dir / "prediction_distribution.png"
        )
    
    results = {
        "overall_accuracy": accuracy,
        "per_class_accuracy": per_class_acc,
        "predictions": preds,
        "probabilities": probs.numpy()
    }
    
    print("\n" + "="*80)
    print("RESULTADOS DE EVALUACION")
    print("="*80)
    print(f"\nPrecision General: {accuracy:.4f}")
    print("\nPrecision por Clase:")
    for i, acc in enumerate(per_class_acc):
        print(f"  Clase {i}: {acc:.4f}")
    print("="*80 + "\n")
    
    return results
