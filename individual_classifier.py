import numpy as np
from pathlib import Path
from PIL import Image
from aditional_functions import preprocess_for_knn
import joblib

BASE_DIR = Path(__file__).resolve().parent

# Importar el modelo KNN entrenado
MODEL_PATH = BASE_DIR / "knn_mnist.joblib"
if not MODEL_PATH.exists():
    raise FileNotFoundError(f"No se encontró el modelo KNN: {MODEL_PATH}. Ejecutar primero train_knn.py.")
knn1 = joblib.load(MODEL_PATH)
print("Clasificador KNN cargado.")

# Modelo MLP entrenado
MODEL_PATH = BASE_DIR / "mlp_mnist.joblib"
mlp1 = joblib.load(MODEL_PATH)
mlp1 = mlp1["model"]
print("Clasificador MLP cargado.")

# Modelo VGG16 entrenado
MODEL_PATH = BASE_DIR / "vgg16_mnist.joblib"
vgg1 = joblib.load(MODEL_PATH)
print("Clasificador VGG16 cargado.")

