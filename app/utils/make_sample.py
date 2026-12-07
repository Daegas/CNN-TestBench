"""
Genera datos de ejemplo para probar app.py sin entrenar nada.

Uso (desde la carpeta donde está app.py):
    pip install numpy pandas pillow
    python make_sample.py

Crea:
    data/architectures.json
    data/img/arch_<nombre>.png                 (imágenes placeholder de arquitectura)
    data/datasets/fashion_mnist.png            (imagen ejemplo del dataset)
    data/datasets/cifar10.png
    data/results/<arch>/run_XXX_{loss,dead,grad}.csv   (CSV anchos)

Solo se generan algunas combinaciones de configuración (ver GEN_* abajo).
Las demás combinaciones no existen en el JSON, así que sirven para probar
la ruta de run_training() (que por ahora es un placeholder).
"""
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

DATA_DIR = Path(__file__).parent / "data"

ARCHS = ["simple_cnn", "resnet_like", "vgg_small"]

# Combinaciones a generar (amplía las listas si quieres más corridas)
GEN_DATASETS = ["Fashion-MNIST", "CIFAR-10"]
GEN_N_LAYERS = [20, 35, 50]
GEN_N_EPOCHS = [1, 5, 10]
GEN_SEEDS = [2026]
GEN_LRS = [0.01]
SAMPLES = 5000


# --------------------------------------------------------------------------
# Imágenes placeholder
# --------------------------------------------------------------------------
def make_arch_image(name: str, path: Path, seed: int):
    rng = np.random.default_rng(seed)
    w, h = 800, 260
    img = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(img)
    n_blocks = 6
    bw = w // (n_blocks * 2)
    for i in range(n_blocks):
        bh = int(rng.integers(60, 200))
        x0 = 30 + i * (bw * 2)
        y0 = (h - bh) // 2
        d.rectangle([x0, y0, x0 + bw, y0 + bh], fill=(123, 44, 191), outline="black", width=2)
        if i < n_blocks - 1:
            d.line([x0 + bw, h // 2, x0 + bw * 2, h // 2], fill="black", width=2)
    d.text((10, 8), f"arquitectura: {name} (placeholder)", fill="black")
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)


def make_dataset_images():
    (DATA_DIR / "datasets").mkdir(parents=True, exist_ok=True)

    # Fashion-MNIST: silueta simple de camiseta en 28x28, ampliada
    fm = Image.new("L", (28, 28), 0)
    d = ImageDraw.Draw(fm)
    d.polygon([(8, 4), (20, 4), (26, 10), (22, 13), (20, 11), (20, 25), (8, 25), (8, 11), (6, 13), (2, 10)], fill=200)
    fm.resize((112, 112), Image.NEAREST).save(DATA_DIR / "datasets" / "fashion_mnist.png")

    # CIFAR-10: bloques de color 32x32, ampliado
    rng = np.random.default_rng(10)
    base = rng.integers(0, 255, size=(4, 4, 3), dtype=np.uint8)
    cf = Image.fromarray(base).resize((32, 32), Image.BILINEAR)
    cf.resize((128, 128), Image.NEAREST).save(DATA_DIR / "datasets" / "cifar10.png")


# --------------------------------------------------------------------------
# Historiales sintéticos
# --------------------------------------------------------------------------
def synth_run(rng, n_epochs, n_layers, lr, dataset):
    layer_idx = np.arange(1, n_layers + 1)

    # loss: una por época, decae con ruido
    start = 2.3 if dataset == "CIFAR-10" else 1.8
    decay = 0.35 if lr >= 0.1 else 0.22
    loss = 0.15 + start * np.exp(-decay * np.arange(n_epochs)) + rng.normal(0, 0.02, n_epochs)

    # neuronas muertas por capa: crece con la época y con la profundidad
    max_dead = 400
    frac = (layer_idx / n_layers) * 0.5
    dead = np.zeros((n_epochs, n_layers), dtype=int)
    for e in range(n_epochs):
        growth = (e + 1) / n_epochs
        mean = max_dead * frac * growth
        dead[e] = np.clip(rng.normal(mean, 8), 0, max_dead).astype(int)

    # norma del gradiente: se desvanece hacia las primeras capas (de ~1e-2 a ~1e-16)
    depth_span = 14 * n_layers / 50
    base_exp = -2 - depth_span * (1 - layer_idx / n_layers)
    grad = np.zeros((n_epochs, n_layers))
    for e in range(n_epochs):
        jitter = rng.normal(0, 0.15, n_layers) - 0.05 * e
        grad[e] = 10 ** (base_exp + jitter) * rng.uniform(0.5, 1.0, n_layers)

    return loss, dead, grad


def write_wide_csv(path: Path, arr: np.ndarray, float_format=None):
    cols = [f"layer_{i}" for i in range(1, arr.shape[1] + 1)]
    df = pd.DataFrame(arr, columns=cols)
    df.insert(0, "epoch", np.arange(1, arr.shape[0] + 1))
    df.to_csv(path, index=False, float_format=float_format)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    DATA_DIR.mkdir(exist_ok=True)
    make_dataset_images()

    db = {}
    for a_i, arch in enumerate(ARCHS):
        img_rel = f"img/arch_{arch}.png"
        make_arch_image(arch, DATA_DIR / img_rel, seed=a_i)
        (DATA_DIR / "results" / arch).mkdir(parents=True, exist_ok=True)

        runs = []
        combos = product(GEN_DATASETS, GEN_N_LAYERS, GEN_N_EPOCHS, GEN_SEEDS, GEN_LRS)
        for r_i, (dataset, n_layers, n_epochs, seed, lr) in enumerate(combos, start=1):
            rng = np.random.default_rng(seed + a_i * 1000 + r_i)
            loss, dead, grad = synth_run(rng, n_epochs, n_layers, lr, dataset)

            stem = f"results/{arch}/run_{r_i:03d}"
            loss_df = pd.DataFrame({"epoch": np.arange(1, n_epochs + 1), "loss": loss})
            loss_df.to_csv(DATA_DIR / f"{stem}_loss.csv", index=False, float_format="%.6f")
            write_wide_csv(DATA_DIR / f"{stem}_dead.csv", dead)
            write_wide_csv(DATA_DIR / f"{stem}_grad.csv", grad, float_format="%.6e")

            runs.append(
                {
                    "config": {
                        "dataset": dataset,
                        "n_layers": n_layers,
                        "seed": seed,
                        "learning_rate": lr,
                        "n_epochs": n_epochs,
                        "samples": SAMPLES,
                    },
                    "results": {
                        "loss_history_file": f"{stem}_loss.csv",
                        "death_neurons_history_file": f"{stem}_dead.csv",
                        "gradient_history_file": f"{stem}_grad.csv",
                    },
                }
            )
        db[arch] = {"img_file": img_rel, "runs": runs}

    with open(DATA_DIR / "architectures.json", "w", encoding="utf-8") as f:
        json.dump(db, f, indent=2, ensure_ascii=False)

    n_runs = sum(len(v["runs"]) for v in db.values())
    print(f"Listo: {len(db)} arquitecturas, {n_runs} corridas en {DATA_DIR}")


if __name__ == "__main__":
    main()