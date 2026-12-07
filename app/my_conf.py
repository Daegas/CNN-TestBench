from pathlib import Path

# --------------------------------------------------------------------------
# Configuracion
# --------------------------------------------------------------------------
PROJECT_PATH = Path(__file__).parent.parent
BASE_DIR = Path(__file__).parent
DATA_DIR = PROJECT_PATH / "shared" / "data"
DB_FILE = DATA_DIR / "jsons" / "registry.json"
KNOWN_ARCHS_FILE = DATA_DIR / "jsons" / "known_archs.json"
MODELS_DIR = DATA_DIR / "model_results"
ARCH_IMG = "architecture.svg"

DEFAULT_N_LAYERS = 0
DEFAULT_N_EPOCHS = 0
SEED_OPTS = ["2026", "2027", "2028"]
LR_OPTS = ["0.01", "0.1"]
DEFAULT_SAMPLES = 0  # fijo, solo informativo
DEFAULT_BATCH_SIZE = 0  # fijo, solo informativo
DEFAULT_KERNEL_SIZE = 0  # fijo, solo informativo
PLOT_H_GREEN = 280   # alto de cada gráfica (loss y lr); ajusta hasta que las dos llenen la tarjeta

# imagen (relativa a data/) y tamano de cada dataset
DATASETS = {
    "Fashion-MNIST": {"img": "datasets/fashion_mnist.png", "size": "28x28"},
    "CIFAR-10": {"img": "datasets/cifar10.png", "size": "32x32"},
}

# Cada CSV trae n_layers capas + la capa "stem" (20 -> 21 columnas). Solo se usa para
# dibujar el eje X ANTES de cargar la corrida; al cargar, manda el numero real de columnas.
PRELOAD_EXTRA_LAYERS = 1

# Los CSV de neuronas muertas traen la FRACCION de neuronas muertas por capa (0 a 1).
# True = mostrarla como porcentaje; False = mostrarla como fraccion tal cual.
DEAD_AS_PERCENT = True

