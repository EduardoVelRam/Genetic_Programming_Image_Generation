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

# ==========================================================
# CONFIGURACIÓN
# ==========================================================

target_class = 0  # Dígito cuya probabilidad interesa conocer

BASE_DIR = Path(__file__).resolve().parent
INPUT_DIR = BASE_DIR / "img_entrada"

# Buscar imágenes en la carpeta
extensions = {".png", ".jpg", ".jpeg", ".bmp"}

images = sorted([
    path for path in INPUT_DIR.iterdir()
    if path.suffix.lower() in extensions
])

if not images:
    raise FileNotFoundError("No se encontraron imágenes en img_entrada.")

if target_class not in range(10):
    raise ValueError("El dígito objetivo debe estar entre 0 y 9.")

# ==========================================================
# CARGAR IMAGEN
# ==========================================================

image_path = images[0]

image = Image.open(image_path).convert("L")
image = image.resize((28, 28))
image = np.asarray(image, dtype=np.float32)

# Preprocesamiento para KNN y MLP
image_processed = preprocess_for_knn(image)

