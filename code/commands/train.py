#
 # 1) Registrar una arquitectura → imprime el hash
# $ python -m commands.train register \
#     --blocks "2,T,R,N" "2,T,R,N" "2,T,R,N" "2,T,R,N" "2,T,R,N" \
#              "2,T,R,N" "2,T,R,N" "2,T,R,N" "2,T,R,N" "2,T,R,N" \
#     --block_channels 32 --optimizer Adam --scheduler none
# a1b2c3d4e5

# # 2) Entrenar esa arquitectura (idempotente por run_config)
# $ python -m commands.train train --arch a1b2c3d4e5 --lr 0.001 --epochs 1 --samples 5000

# # 3) Otro run con distinto lr → mismo id, run_002
# $ python -m commands.train train --arch a1b2c3d4e5 --lr 0.01 --epochs 1 --samples 5000

from pathlib import Path
import sys
import time
import json
import hashlib
import argparse
from datetime import datetime
import csv
from xml.sax.saxutils import escape
import numpy as np

import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, random_split
import torch.optim.lr_scheduler as lr_scheduler

# ------------------------------------------------------------------
# Rutas
# ------------------------------------------------------------------
PROJECT_PATH = Path(__file__).parent.parent.parent
MODELS_PATH = PROJECT_PATH / "code" / "models" 
print(f"[info] MODELS_PATH={MODELS_PATH}")
sys.path.insert(0, str(MODELS_PATH))  # para importar modelos desde models/

DATA_PATH = PROJECT_PATH / "code" / "data"
REGISTRY_PATH = PROJECT_PATH / "shared" / "data" / "jsons" / "registry.json"
KNOWN_ARCHS_PATH = PROJECT_PATH / "shared" / "data" / "jsons" / "known_archs.json"
RESULTS_DIR = PROJECT_PATH / "shared" / "data" / "model_results"
print(f"[info] RESULTS_DIR={RESULTS_DIR}")


DATASETS = {
    "fashion": {
        "name": "Fashion-MNIST",
        "cls": torchvision.datasets.FashionMNIST,
        "in_channels": 1,
        "input_shape": (1, 1, 28, 28),
        "mean": None, "std": None,
    },
    "cifar10": {
        "name": "CIFAR-10",
        "cls": torchvision.datasets.CIFAR10,
        "in_channels": 3,
        "input_shape": (1, 3, 32, 32),
        "mean": (0.4914, 0.4822, 0.4465),
        "std":  (0.2470, 0.2435, 0.2616),
    },
}

# ------------------------------------------------------------------
# Configs
# -----------------------------------------------------------------
ORDER = ["svg_file", "description", "metrics", "runs"]

SCHEDULERS_CONFIG = {
    "none": {},
    "warmup+cosine": {"warmup_epochs": 2},
}

OPTIMIZERS_CONFIG = {
    "sgd": {"momentum": 0.9},
}


SAMPLES = 5000  # fijo, solo informativo
BATCH_SIZE_DEFAULT = 64  # fijo, solo informativo
KERNEL_SIZE_DEFAULT = 3  # fijo, solo informativo




# ------------------------------------------------------------------
# Códigos de bloque → módulos PyTorch
# ------------------------------------------------------------------
DEPTH_MAP = {"2": 2, "5": 5}
TYPE_MAP  = {"T": "traditional", "R": "residual"}
ACT_MAP   = {
    "R": nn.ReLU,
    "L": nn.LeakyReLU,
    "G": nn.GELU,
    "S": nn.SiLU,
}

class LayerNorm2d(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.norm = nn.LayerNorm(channels)

    def forward(self, x):
        x = x.permute(0, 2, 3, 1)  # NCHW -> NHWC
        x = self.norm(x)
        return x.permute(0, 3, 1, 2)  # NHWC -> NCHW


NORM_MAP = {
    "N": None,
    "B": nn.BatchNorm2d,
    "L": LayerNorm2d,
}


def _hash(obj) -> str:
    payload = json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()
    return hashlib.sha256(payload).hexdigest()[:10]



# ------------------------------------------------------------------
# Construcción dinámica del modelo a partir del code de bloques
# ------------------------------------------------------------------

    
class GenericBlock(nn.Module):
    """
    Un bloque descrito por ["n_conv", "T|R", "R|L|G|S", "N|B|L"].
    - n_conv: 2 o 5 convoluciones 3x3
    - tipo:   tradicional (secuencial) o residual (identidad)
    - activación y normalización aplicadas tras cada conv
    """
    def __init__(self, in_ch, out_ch, n_conv, is_residual, act_cls, norm_factory):
        super().__init__()
        layers = []
        c_in = in_ch
        for _ in range(n_conv):
            layers.append(nn.Conv2d(c_in, out_ch, KERNEL_SIZE_DEFAULT, 1, 1))
            if norm_factory is not None:
                layers.append(norm_factory(out_ch))
            layers.append(act_cls())
            c_in = out_ch

        self.body = nn.Sequential(*layers)
        self.is_residual = is_residual

        if is_residual and in_ch != out_ch:
            # proyección 1x1 para que la identidad funcione
            self.proj = nn.Conv2d(in_ch, out_ch, 1, 1, 0)
        else:
            self.proj = None

    def forward(self, x):
        out = self.body(x)
        if self.is_residual:
            identity = x if self.proj is None else self.proj(x)
            out = out + identity
        return out


class DynamicCNN(nn.Module):
    def __init__(self, description, in_channels=1, num_classes=10):
        super().__init__()
        channels = description["block_channels"]
        self.optimizer_name = description["optimizer"]
        self.scheduler_name = description["scheduler"]

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, channels, 3, 1, 1),
            nn.ReLU(),
        )

        blocks = []
        for key in sorted(description["blocks"], key=int):
            code = description["blocks"][key]
            n_conv = DEPTH_MAP[code[0]]
            is_residual = TYPE_MAP[code[1]] == "residual"
            act_cls = ACT_MAP[code[2]]
            norm_factory = NORM_MAP[code[3]]

            blocks.append(
                GenericBlock(
                    channels, channels,
                    n_conv=n_conv,
                    is_residual=is_residual,
                    act_cls=act_cls,
                    norm_factory=norm_factory,
                )
            )

        self.blocks = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(channels, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.blocks(x)
        x = self.pool(x)
        x = self.flatten(x)
        return self.fc(x)


def build_model_from_description(description, in_channels=1):
    return DynamicCNN(description, in_channels=in_channels)

@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss, correct, total = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)
        running_loss += loss.item() * images.size(0)
        correct += (outputs.argmax(1) == labels).sum().item()
        total += labels.size(0)
    return running_loss / total, correct / total

# ------------------------------------------------------------------
# Registry
# ------------------------------------------------------------------
def load_registry() -> dict:
    if REGISTRY_PATH.exists():
        return json.loads(REGISTRY_PATH.read_text())
    return {}
    


def save_registry(registry: dict) -> None:
    def _reorder(entry: dict, order: list[str]) -> dict:
        ordered = {k: entry[k] for k in order if k in entry}
        for k, v in entry.items():
            if k not in ordered:
                ordered[k] = v
        return ordered

    registry = {
        k: _reorder(entry, ORDER)
        for k, entry in sorted(registry.items())
    }

    REGISTRY_PATH.parent.mkdir(parents=True, exist_ok=True)
    REGISTRY_PATH.write_text(json.dumps(registry, indent=2, ensure_ascii=False))


def find_or_create_id(registry: dict, description: dict) -> str:
    for existing_id, entry in registry.items():
        if entry["description"] == description:
            return existing_id
    new_id = _hash(description)
    base, i = new_id, 1
    while new_id in registry:
        new_id = f"{base}_{i}"
        i += 1
    registry[new_id] = {"description": description}
    return new_id


def find_or_create_run(registry: dict, entry_id: str, run_config: dict) -> dict:
    runs = registry[entry_id]["runs"]
    for run in runs:
        if run["config"] == run_config:
            print(f"[info] Run ya registrado: {run_config}")
            return run

    id = f"run_{len(runs) + 1:03d}"
    new_run = {
    "id" : id,
    "config": run_config,
    "results": {
        "gradient_history_file":  f"{entry_id}/run_{id}_grad.csv",
        "dead_history_file":  f"{entry_id}/run_{id}_dead_history.csv",
        "loss_history_file":  f"{entry_id}/run_{id}_loss_history.csv",
        "learning_rate_history_file":  f"{entry_id}/run_{id}_lr_history.csv",
    },
    "meta": {
        "created_at": datetime.now().isoformat(),
        "last_run_at": None,
        "run_index": id,
    },
    }
    runs.append(new_run)
    return new_run


# ------------------------------------------------------------------
# Parseo de la CLI → description
# ------------------------------------------------------------------
def description_from_cli(args) -> dict:
    """
    --blocks "2,T,R,N" "2,R,R,N" ...  → dict {"0": [...], "1": [...]}
    """
    blocks = {}
    layers = 0
    for i, code_str in enumerate(args.blocks):
        parts = [p.strip() for p in code_str.split(",")]
        if len(parts) != 4:
            raise ValueError(f"Bloque {i} mal formado: {code_str} (esperado 4 códigos)")
        if parts[0] not in DEPTH_MAP:
            raise ValueError(f"Profundidad inválida en bloque {i}: {parts[0]}")
        if parts[1] not in TYPE_MAP:
            raise ValueError(f"Tipo inválido en bloque {i}: {parts[1]}")
        if parts[2] not in ACT_MAP:
            raise ValueError(f"Activación inválida en bloque {i}: {parts[2]}")
        if parts[3] not in NORM_MAP:
            raise ValueError(f"Normalización inválida en bloque {i}: {parts[3]}")
        blocks[str(i)] = parts
        layers += int(DEPTH_MAP[parts[0]])


    return {
        "scheduler": args.scheduler,
        "block_channels": args.block_channels,
        "blocks": blocks,
        "optimizer": args.optimizer,
    }

def load_known_archs():
    if KNOWN_ARCHS_PATH.exists():
        return json.loads(KNOWN_ARCHS_PATH.read_text())
    return {}

# ------------------------------------------------------------------
# Datos / entrenamiento 
# ------------------------------------------------------------------
def build_loaders(dataset_key, samples, batch_size, seed):
    cfg = DATASETS[dataset_key]
    tfs = [transforms.ToTensor()]
    if cfg["mean"] is not None:
        tfs.append(transforms.Normalize(cfg["mean"], cfg["std"]))
    transform = transforms.Compose(tfs)

    train_full = cfg["cls"](root=DATA_PATH, train=True, download=True, transform=transform)
    test_dataset = cfg["cls"](root=DATA_PATH, train=False, download=True, transform=transform)

    n_val = 5000
    train_dataset, val_dataset = random_split(
        train_full, [len(train_full) - n_val, n_val],
        generator=torch.Generator().manual_seed(seed))

    if samples is not None:
        train_dataset, _ = random_split(
            train_dataset, [samples, len(train_dataset) - samples],
            generator=torch.Generator().manual_seed(seed))

    return (
        DataLoader(train_dataset, batch_size=batch_size, shuffle=True),
        DataLoader(val_dataset,   batch_size=batch_size, shuffle=False),
        DataLoader(test_dataset,  batch_size=batch_size, shuffle=False),
    )


def train_one_epoch(model, loader, criterion, optimizer, device):

    model.train()

    running_loss, correct, total = 0.0, 0, 0

    conv_layers = {
        name: module
        for name, module in model.named_modules()
        if isinstance(module, nn.Conv2d)
    }

    grad_history = {
        name: []
        for name in conv_layers
    }

    for images, labels in loader:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()

        # Registrar gradientes antes de actualizar los pesos
        for name, module in conv_layers.items():
            grad_history[name].append(
                module.weight.grad.norm().item()
            )

        optimizer.step()

        running_loss += loss.item() * images.size(0)
        correct += (outputs.argmax(1) == labels).sum().item()
        total += labels.size(0)

    epoch_loss = running_loss / total
    epoch_accuracy = correct / total

    # Promedio de las normas por capa durante la época
    grad_stats = {
        name: float(np.mean(values))
        for name, values in grad_history.items()
    }

    return epoch_loss, epoch_accuracy, grad_stats

def record_gradients(model, loader, criterion, device):
    model.train()
    conv_layers = {n: m for n, m in model.named_modules() if isinstance(m, nn.Conv2d)}
    history = {n: [] for n in conv_layers}
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        model.zero_grad()
        loss = criterion(model(images), labels)
        loss.backward()
        for n, m in conv_layers.items():
            history[n].append(m.weight.grad.norm().item())
    return history


def measure_dead_channels(model, loader, device, threshold=1e-8):

    model.eval()

    activation_types = (
        nn.ReLU,
        nn.LeakyReLU,
        nn.GELU,
        nn.SiLU
    )

    activation_layers = {
        name: module
        for name, module in model.named_modules()
        if isinstance(module, activation_types)
    }

    max_activity = {}

    handles = []

    def make_hook(name):

        def hook(module, inputs, output):

            # Máxima magnitud observada por canal
            channel_max = (
                output.detach()
                .abs()
                .amax(dim=(0, 2, 3))
                .cpu()
                .numpy()
            )

            if name not in max_activity:
                max_activity[name] = np.zeros_like(channel_max)

            max_activity[name] = np.maximum(
                max_activity[name],
                channel_max
            )

        return hook

    for name, module in activation_layers.items():

        handles.append(
            module.register_forward_hook(make_hook(name))
        )

    try:
        with torch.no_grad():

            for images, labels in loader:

                images = images.to(device)
                model(images)

    finally:
        for handle in handles:
            handle.remove()

    results = {}

    for name, values in max_activity.items():

        dead_fraction = np.mean(values <= threshold)

        results[name] = float(dead_fraction)

    return results

def calculate_arch_metrics(description):
    """
    Calcula métricas de la arquitectura: n_layers, n_params, dead_channels, grad_norms.
    """
    model = build_model_from_description(description)
    n_layers = sum(1 for m in model.modules() if isinstance(m, nn.Conv2d))
    n_params = sum(p.numel() for p in model.parameters())

    metrics = {
        "n_layers": n_layers,
        "n_params": n_params,
    }

    if "runs" not in description:
        print("[info] No hay runs registrados; no se pueden calcular métricas de entrenamiento.")
        return metrics

    #TODO: Calcular métricas de entrenamiento a partir de los resultados de los runs, como train_loss, val_loss, etc.    


    return metrics

import numpy as np
from datetime import datetime


def _mean_of_series(history: dict[str, list[float]]) -> float:
    """Media de todas las normas, promediando primero por capa."""
    if not history:
        return 0.0
    per_layer = [float(np.mean(v)) for v in history.values() if len(v) > 0]
    return float(np.mean(per_layer)) if per_layer else 0.0


def _max_of_series(history: dict[str, list[float]]) -> float:
    if not history:
        return 0.0
    per_layer = [float(np.max(v)) for v in history.values() if len(v) > 0]
    return float(np.max(per_layer)) if per_layer else 0.0


def calculate_run_metrics(
    run: dict,
    model: torch.nn.Module,
    loss_history: list[list[float]],
    grad_history: dict[str, list[float]],
    dead_history: dict[str, list[float]],
    wall_time_sec: float,
    device: torch.device,
    val_loss: float,
    val_accuracy: float,
    best_epoch: int,
    best_val_loss: float,
    best_val_accuracy: float,
) -> dict:
    """
    Agrega métricas escalares de un run a partir de los historiales ya
    calculados. NO entrena, NO evalúa, NO escribe a disco.

    `loss_history`: [[epoch, train_loss, train_acc, lr], ...]
    `grad_history`: {capa: [norma_L2_epoch_1, ...]}
    `dead_history`: {capa: [mean_zero_epoch_1, ...]}
    """
    if not loss_history:
        raise ValueError("loss_history vacío: el run no tiene épocas")

    run_config = run["config"]

    final_train_loss = float(loss_history[-1][1])
    final_train_acc  = float(loss_history[-1][2])
    final_lr         = float(loss_history[-1][3])

    n_params = int(sum(p.numel() for p in model.parameters()))
    n_epochs = int(run_config["n_epochs"])

    return {
        # --- resultado ---
        "final_train_loss":     final_train_loss,
        "final_train_accuracy": final_train_acc,
        "final_lr":             final_lr,
        "val_loss":             float(val_loss),
        "val_accuracy":         float(val_accuracy),
        "best_epoch":           int(best_epoch),
        "best_val_loss":        float(best_val_loss),
        "best_val_accuracy":    float(best_val_accuracy),
        "generalization_gap":   float(final_train_acc - val_accuracy),

        # --- coste ---
        "wall_time_sec":  float(wall_time_sec),
        "sec_per_epoch":  float(wall_time_sec / n_epochs) if n_epochs else 0.0,
        "device":         str(device),
        "params_total":   n_params,

        # --- salud del entrenamiento ---
        "grad_norm_global_mean": _mean_of_series(grad_history),
        "grad_norm_global_max":  _max_of_series(grad_history),
        "dead_zero_fraction_mean": _mean_of_series(dead_history),

        # --- metadatos ---
        "computed_at": datetime.now().isoformat(timespec="seconds"),
    }

# ------------------------------------------------------------------
# Guardado de resultados
# ------------------------------------------------------------------

def save_layer_history_csv(history, out_path: Path):

    print(f"[info] Guardando resultados en {out_path}")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    layers = list(history.keys())
    n_epochs = len(next(iter(history.values())))

    with open(out_path, "w", newline="") as f:

        writer = csv.writer(f)
        writer.writerow(["epoch"] + layers)

        for epoch in range(n_epochs):

            writer.writerow(
                [epoch + 1] +
                [history[layer][epoch] for layer in layers]
            )


def save_loss_history_csv(loss_history, out_path: Path):
    print(f"[info] Guardando loss history en {out_path}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "loss", "accuracy"])
        for row in loss_history:
            writer.writerow(row)


# ------------------------------------------------------------------
# Diagrama SVG de la arquitectura
# ------------------------------------------------------------------
def generate_architecture_svg(description: dict, arch_id: str, out_path: Path):
    """Genera una ficha SVG compacta a partir de la descripción registrada."""
    model = build_model_from_description(description)
    model_params = sum(p.numel() for p in model.parameters())
    conv_layers_count = sum(1 for m in model.modules() if isinstance(m, nn.Conv2d))
    width, height = 280, 250

    scheduler = str(description.get("scheduler", "none"))
    optimizer = str(description.get("optimizer", "Adam"))

    scheduler_labels = {
        "none": "NONE", "warmup": "WU", "cosine": "CA", "cosineannealing": "CA",
        "step": "SD", "stepLR": "SD", "warmup+ca": "WU+CA"
    }
    optimizer_labels = {
        "adam": "ADAM", "sgd": "SGD", "sgd+momentum": "SGD+M", "sgd_momentum": "SGD+M",
        "adamw": "ADAMW", "rmsprop": "RMS",
    }
    sched_label = scheduler_labels.get(scheduler.lower(), scheduler.upper())
    optim_label = optimizer_labels.get(optimizer.lower(), optimizer.upper())

    blocks = [
        "".join(description["blocks"][key])
        for key in sorted(description["blocks"], key=int)
    ]

    if len(blocks) > 12:
        shown_blocks = blocks[:5] + ["..."] + blocks[-5:]
    else:
        shown_blocks = blocks

    # ---- Paleta por carácter (fallback) ----
    digit_gradient = ["#020617", "#030712", "#050c1a", "#081020", "#0b1424", "#0f172a"]
    letter_fill = {"T": "#1d3557", "t": "#1d3557", "R": "#173b35", "r": "#173b35"}
    letter4_fill = {
        "R": "#34d399", "r": "#34d399", "L": "#60a5fa", "l": "#60a5fa",
        "G": "#f59e0b", "g": "#f59e0b", "S": "#f472b6", "s": "#f472b6",
    }
    n_fill = "#1a2433"
    b_fill, b_line = "#0f172a", "#475569"
    l_fill, l_line = "#0f172a", "#7c3aed"

    # ---- Overrides por (posición, carácter) ----
    # clave: (pos, ch) -> (fill, stroke, line_color_or_None)
    COLOR_MAP = {
        (0, "2"): ("#0b3d2e", "#34d399", None),
        (0, "T"): ("#1d3557", "#60a5fa", None),
        (0, "L"): ("#60a5fa", "none", None),
        (0, "N"): ("#1a2433", "#334155", None),
        # ... añade aquí los que quieras
    }

    def color_for(pos: int, ch: str):
        """Devuelve (fill, stroke, line_color) según (pos, ch) o fallback por carácter."""
        if (pos, ch) in COLOR_MAP:
            return COLOR_MAP[(pos, ch)]

        up = ch.upper()
        if ch.isdigit():
            v = int(ch)
            return digit_gradient[min(v, len(digit_gradient) - 1)], "#1e293b", None
        if up in letter_fill:
            stroke = "#34d399" if up == "R" else "#60a5fa"
            return letter_fill[up], stroke, None
        if up in letter4_fill:
            return letter4_fill[up], "none", None
        if up == "N":
            return n_fill, "#334155", None
        if up == "B":
            return b_fill, "#334155", b_line
        if up == "L":
            return l_fill, "#334155", l_line
        return "#1d3557", "#334155", None

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="280" height="250" rx="10" fill="#101827"/>',
        '<style>text{font-family:Arial,Helvetica,sans-serif}</style>',
        '<text x="10" y="12" fill="#94a3b8" font-size="7" letter-spacing=".7">SCHEDULER</text>',
        '<rect x="10" y="19" width="125" height="15" rx="4" fill="#4c1d95" stroke="#7c3aed"/>',
        f'<text x="72.5" y="30" fill="#e2e8f0" font-size="9" text-anchor="middle" font-weight="bold">{escape(sched_label)}</text>',
        '<text x="145" y="12" fill="#94a3b8" font-size="7" letter-spacing=".7">OPTIMIZER</text>',
        '<rect x="145" y="19" width="125" height="15" rx="4" fill="#831843" stroke="#ec4899"/>',
        f'<text x="207.5" y="30" fill="#e2e8f0" font-size="9" text-anchor="middle" font-weight="bold">{escape(optim_label)}</text>',

        '<rect x="105" y="43" width="70" height="15" rx="4" fill="#334155"/>',
        '<text x="140" y="53.5" fill="#f8fafc" font-size="8" text-anchor="middle">INPUT</text>',
        '<text x="100" y="53.5" fill="#94a3b8" font-size="7" text-anchor="end">28×28</text>',

        '<path d="M140 58 V63" stroke="#94a3b8" stroke-width="1" fill="none"/>',
        '<path d="M137 61 L140 64 L143 61" stroke="#94a3b8" stroke-width="1" fill="none"/>',

        '<rect x="105" y="65" width="70" height="15" rx="4" fill="#334155"/>',
        '<text x="140" y="75.5" fill="#f8fafc" font-size="8" text-anchor="middle">STEM</text>',
        '<text x="100" y="72" fill="#94a3b8" font-size="6.5" text-anchor="end">Conv 3×3 (1 → 32) + ReLU</text>',
        '<text x="100" y="80" fill="#94a3b8" font-size="6.5" text-anchor="end">32 × 28 × 28</text>',

        '<path d="M140 80 V84" stroke="#94a3b8" stroke-width="1"/>',
    ]

    y = 85
    block_h = 9
    gap = 1

    for i, code in enumerate(shown_blocks):
        if code == "...":
            parts.append(f'<text x="140" y="{y+7}" fill="#94a3b8" font-size="8" text-anchor="middle">⋮</text>')
            y += 11
            continue

        # Índice a la izquierda (0, 1, 2, ...)
        parts.append(
            f'<text x="99" y="{y+6.7}" fill="#64748b" font-size="6.2" '
            f'text-anchor="end">{i}</text>'
        )

        n = len(code)
        inner_gutter = 1.2 if n > 1 else 0.0
        sub_w = (76 - inner_gutter * (n - 1)) / n if n > 0 else 76

        for j, ch in enumerate(code):
            x = 102 + j * (sub_w + inner_gutter)
            fill, stroke, line_color = color_for(j, ch)

            parts.append(
                f'<rect x="{x}" y="{y}" width="{sub_w}" height="{block_h}" rx="1.6" '
                f'fill="{fill}" stroke="{stroke}" stroke-width=".6"/>'
            )

            if line_color:
                for k in (1, 2):
                    ly = y + block_h * k / 3.0
                    parts.append(
                        f'<line x1="{x+0.4}" y1="{ly}" x2="{x+sub_w-0.4}" y2="{ly}" '
                        f'stroke="{line_color}" stroke-width=".5" stroke-opacity=".55"/>'
                    )

            parts.append(
                f'<text x="{x + sub_w/2}" y="{y+6.7}" fill="#f8fafc" font-size="6.8" '
                f'text-anchor="middle" font-weight="bold">{escape(ch)}</text>'
            )

        y += block_h + gap
        if i < len(shown_blocks) - 1:
            parts.append(f'<path d="M140 {y-1} V{y+1}" stroke="#64748b" stroke-width=".8"/>')
            y += 1

    end_y = max(y + 3, 202)
    if end_y > 222:
        end_y = 222
    parts.extend([
        f'<path d="M140 {min(y, end_y-3)} V{end_y}" stroke="#94a3b8" stroke-width="1" fill="none"/>',
        f'<path d="M137 {end_y-3} L140 {end_y} L143 {end_y-3}" stroke="#94a3b8" stroke-width="1" fill="none"/>',

        # AdaptiveAvgPool2d(1)
        f'<rect x="82" y="{end_y+2}" width="116" height="12" rx="3" fill="#164e63"/>',
        f'<text x="140" y="{end_y+10.5}" fill="#cffafe" font-size="7" text-anchor="middle">AdaptiveAvgPool2d(1)</text>',
        f'<text x="78" y="{end_y+10.5}" fill="#94a3b8" font-size="6.5" text-anchor="end">32 × 1 × 1</text>',

        f'<path d="M140 {end_y+14} V{end_y+18}" stroke="#94a3b8" stroke-width="1"/>',

        # Flatten + Linear
        f'<rect x="105" y="{end_y+19}" width="70" height="12" rx="3" fill="#713f12"/>',
        f'<text x="140" y="{end_y+27.5}" fill="#fef3c7" font-size="7" text-anchor="middle">Flatten + Linear</text>',
        f'<text x="100" y="{end_y+27.5}" fill="#94a3b8" font-size="6.5" text-anchor="end">(32 → 10)</text>',

        f'<text x="8" y="244" fill="#64748b" font-size="8" text-anchor="start">Params: {model_params:,} | Conv: {conv_layers_count}</text>',
        f'<text x="270" y="244" fill="#64748b" font-size="6" text-anchor="end">{escape(arch_id)}</text>',
        '</svg>',
    ])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(parts), encoding="utf-8")
    print(f"[info] SVG generado en {out_path}")
    
def get_optimizer_class(name, **kwargs):
    name = name.lower()
    if name == "adam":
        return torch.optim.Adam
    elif name == "sgd":
        return torch.optim.SGD
    else:
        raise ValueError(f"Optimizer desconocido: {name}")

def get_scheduler(optimizer, name, epochs, **kwargs):
    name = name.lower()

    if name == "none":
        return None
    # warmup
    elif name == "warmup":
        return lr_scheduler.LinearLR(
            optimizer,
            start_factor=kwargs.get("start_factor", 0.1),
            total_iters=kwargs.get("total_iters", 5)
        )
    elif name == "step":
        return lr_scheduler.StepLR(
            optimizer,
            step_size=kwargs.get("step_size", 5),
            gamma=kwargs.get("gamma", 0.1)
        )

    elif name in ("cosine", "cosineannealing"):
        return lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=kwargs.get("T_max", epochs)
        )
    elif name == "warmup_cosine" or name == "warmup+cosine":
        warmup_epochs = kwargs.get("warmup_epochs", 5)
        if warmup_epochs >= epochs:
            raise ValueError(
                "warmup_epochs debe ser menor que epochs."
            )

        warmup = lr_scheduler.LinearLR(
            optimizer,
            start_factor=kwargs.get("start_factor", 0.1),
            end_factor=1.0,
            total_iters=warmup_epochs
        )

        cosine = lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=epochs - warmup_epochs,
            eta_min=kwargs.get("eta_min", 1e-6)
        )

        return lr_scheduler.SequentialLR(
            optimizer,
            schedulers=[warmup, cosine],
            milestones=[warmup_epochs]
        )

    else:
        raise ValueError(f"Scheduler desconocido: {name}")


# ------------------------------------------------------------------
# Comando principal
# ------------------------------------------------------------------

def cmd_train(args):
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    torch.manual_seed(args.seed)

    registry = load_registry()


    # `--arch` es el hash (id) registrado
    if args.arch not in registry:
        raise SystemExit(
            f"[error] id '{args.arch}' no existe en registry.json. "
            f"Regístralo antes con --register."
        )

    description = registry[args.arch]["description"]
    ds = DATASETS[args.dataset]

    run_config = {
        "dataset": ds["name"],
        "seed": args.seed,
        "batch_size": args.batch_size,
        "kernel_size": KERNEL_SIZE_DEFAULT,
        "learning_rate": args.lr,
        "n_epochs": args.epochs,
        "samples": args.samples,
    }

    
    scheduler_name = description.get("scheduler", "none")
    run_config["scheduler_config"] = SCHEDULERS_CONFIG.get(scheduler_name.lower(), {})
    optimizer = description.get("optimizer", "adam")
    run_config["optimizer_config"] = OPTIMIZERS_CONFIG.get(optimizer.lower(), {})

    run = find_or_create_run(registry, args.arch, run_config)
    print(f"[info] Run configurado: {run_config}")

  
    grad_rel  = run["results"].get("gradient_history_file")
    dead_rel = run["results"].get("dead_history_file")
    loss_rel  = run["results"].get("loss_history_file")
    lr_rel = run["results"].get("learning_rate_history_file")

    if grad_rel is None and dead_rel is None and loss_rel is None and lr_rel is None:
        raise SystemExit(f"[error] run sin rutas de resultados: {run}")

    grad_path  = RESULTS_DIR / Path(grad_rel) if grad_rel else None
    dead_path = RESULTS_DIR / Path(dead_rel) if dead_rel else None
    loss_path  = RESULTS_DIR / Path(loss_rel) if loss_rel else None
    lr_path = RESULTS_DIR / Path(lr_rel) if lr_rel else None

    if grad_path and dead_path and loss_path and grad_path.exists() and dead_path.exists()  and loss_path.exists() and not args.force:
        print(f"[skip] run ya completo: {grad_path.parent.name}")
        return

    

    train_loader, val_loader, _ = build_loaders(args.dataset, args.samples, args.batch_size, args.seed)
    model = build_model_from_description(description, in_channels=ds["in_channels"]).to(device)


    criterion = nn.CrossEntropyLoss()

    optimizer_name = description["optimizer"].lower()

    optimizer_cls = get_optimizer_class(optimizer_name)

    optimizer = optimizer_cls(
        model.parameters(),
        lr=args.lr,
        **OPTIMIZERS_CONFIG.get(optimizer_name, {})
    )


    scheduler = get_scheduler(
        optimizer,
        scheduler_name,
        epochs=args.epochs,
        **SCHEDULERS_CONFIG.get(scheduler_name.lower(), {})
    )
    # add scheduler_cofig to run_config

    loss_history = []

    # Identificar capas convolucionales
    conv_layers = [
        name
        for name, module in model.named_modules()
        if isinstance(module, nn.Conv2d)
    ]

    lr_history = {
        name: [] for name in conv_layers
    }

    # Identificar capas de activación
    activation_types = (
        nn.ReLU,
        nn.LeakyReLU,
        nn.GELU,
        nn.SiLU
    )

    activation_layers = [
        name
        for name, module in model.named_modules()
        if isinstance(module, activation_types)
    ]

    # Historiales: una lista por capa
    grad_history = {
        name: [] for name in conv_layers
    }

    dead_history = {
        name: [] for name in activation_layers
    }

    t0 = time.perf_counter()

    best_val_loss = float("inf")
    best_val_acc = 0.0
    best_epoch = 0

    if args.inspect:
        inspect_architecture(model, input_shape=ds["input_shape"], optimizer_class_name=optimizer_cls.__name__, scheduler_class_name=scheduler.__class__.__name__ if scheduler else None)
        return

    # ----------------------------------------------------------
    # Begin training
    # ----------------------------------------------------------
    #print model summary
    print(f"[info] Entrenando modelo {args.arch} en {device}...")

    for epoch in range(args.epochs):
        loss, acc, grad_stats = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )
        current_lr = optimizer.param_groups[0]["lr"]
        for name in conv_layers:
            lr_history[name].append(current_lr)

        loss_history.append([epoch + 1, loss, acc, current_lr])

        for name, value in grad_stats.items():
            grad_history[name].append(value)

        # Validación por época (no uses train_loader aquí)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_acc = val_acc
            best_epoch = epoch + 1

        # Canales muertos tras la época
        dead_stats = measure_dead_channels(model, train_loader, device)
        for name, value in dead_stats.items():
            dead_history[name].append(value)

        if scheduler is not None:
            scheduler.step()

        print(
            f"[{args.arch}] epoch {epoch+1}/{args.epochs} "
            f"loss={loss:.4f} acc={acc:.4f} "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} lr={current_lr:.2e}"
        )

    wall_time = time.perf_counter() - t0

    # Guardar series
    save_loss_history_csv(loss_history, loss_path)
    save_layer_history_csv(grad_history, grad_path)
    save_layer_history_csv(dead_history, dead_path)
    save_layer_history_csv(lr_history, lr_path)

    run.setdefault("meta", {})["last_run_at"] = datetime.now().isoformat()
    run["metrics"] = calculate_run_metrics(
        run=run,
        model=model,
        loss_history=loss_history,
        grad_history=grad_history,
        dead_history=dead_history,
        wall_time_sec=wall_time,
        device=device,
        val_loss=val_loss,
        val_accuracy=val_acc,
        best_epoch=best_epoch,
        best_val_loss=best_val_loss,
        best_val_accuracy=best_val_acc,
    )
    
    save_registry(registry)
    print(f"[ok] id={args.arch} run_file={grad_path}")


def cmd_register(args):
    """Registra una description nueva (o devuelve el hash existente)."""
    description = description_from_cli(args)
    registry = load_registry()
    entry_id = find_or_create_id(registry, description)
    # Image
    svg_path = RESULTS_DIR / entry_id / "architecture.svg"
    generate_architecture_svg(description, entry_id, svg_path)
    registry[entry_id]["svg_file"] = str(svg_path.relative_to(RESULTS_DIR))
    # Metrics
    metrics = calculate_arch_metrics(registry[entry_id]["description"])
    registry[entry_id]["metrics"] = metrics
    registry[entry_id]["runs"] = registry[entry_id].get("runs", [])

    save_registry(registry)
    print(f"[ok] Arquitectura registrada con id={entry_id}")

def update_metrics(arch_id: str):
    registry = load_registry()
    
    # `--arch` es el hash (id) registrado
    if arch_id not in registry:
        raise SystemExit(
            f"[error] id '{arch_id}' no existe en registry.json. "
            f"Regístralo antes con --register."
            )
    
    metrics = calculate_arch_metrics(registry[arch_id]["description"])
    registry[arch_id]["metrics"] = metrics
    
    save_registry(registry)
    print(f"[ok] Métricas actualizadas para id={arch_id}: {metrics}")

def cmd_update_metrics(args):
    """Actualiza las métricas de un modelo registrado."""
    if args.arch == "all":
        registry = load_registry()
        for arch_id in registry.keys():
            update_metrics(arch_id)
        return
    for arch_id in [args.arch]:
        update_metrics(arch_id)



def update_svg(arch_id: str):
    registry = load_registry()

    if arch_id not in registry:
        raise SystemExit(
            f"[error] id '{args.arch}' no existe en registry.json. "
            f"Regístralo antes con --register."
        )
    description = registry[arch_id]["description"]
    svg_path = RESULTS_DIR / arch_id / "architecture.svg"
    generate_architecture_svg(description, arch_id, svg_path)
    registry[arch_id]["svg_file"] = str(svg_path.relative_to(RESULTS_DIR))
    save_registry(registry)
    print(f"[ok] Imagen SVG actualizada para id={arch_id}.")


def cmd_update_svg(args):
    if args.arch == "all":
        registry = load_registry()
        for arch_id in registry.keys():
            update_svg(arch_id)
        return
    for arch_id in [args.arch]:
        update_svg(arch_id)




def inspect_architecture(model, input_shape=(1, 1, 28, 28), optimizer_class_name=None, scheduler_class_name=None):
    print("=" * 75)
    print("ARQUITECTURA")
    print("=" * 75)

    print(model)

    print("\n" + "=" * 75)
    print("CONFIGURACIÓN")
    print("=" * 75)

    print(f"Optimizer:  {model.optimizer_name}")
    print(f"Scheduler:  {model.scheduler_name}")

    print("\n" + "=" * 75)
    print("DIMENSIONES POR BLOQUE")
    print("=" * 75)

    x = torch.randn(*input_shape)

    model.eval()

    with torch.no_grad():
        x = model.stem(x)
        print(f"Stem:  {tuple(x.shape)}")

        for i, block in enumerate(model.blocks):
            x = block(x)
            print(f"Block {i:02d}: {tuple(x.shape)}")

        x = model.pool(x)
        print(f"Pool:  {tuple(x.shape)}")

        x = model.flatten(x)
        print(f"Flat:  {tuple(x.shape)}")

        x = model.fc(x)
        print(f"FC:    {tuple(x.shape)}")

    print("\n" + "=" * 75)
    print("PARÁMETROS")
    print("=" * 75)

    total = sum(p.numel() for p in model.parameters())

    trainable = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print(f"Total:       {total:,}")
    print(f"Entrenables: {trainable:,}")

# ------------------------------------------------------------------
# CLI
# ------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(prog="train")
    sub = p.add_subparsers(dest="cmd", required=True)

    # --- register
    pr = sub.add_parser("register", help="Registrar una arquitectura")
    pr.add_argument("--blocks", nargs="+", required=True,
                    help='Códigos de bloque, p.ej. "2,T,R,N" "2,R,R,N"')
    pr.add_argument("--block_channels", type=int, default=32)
    pr.add_argument("--optimizer", default="Adam")
    pr.add_argument("--scheduler", default="none")

    # --- train
    pt = sub.add_parser("train", help="Entrenar una arquitectura ya registrada")
    pt.add_argument("--arch", required=True, help="Hash/id de la arquitectura")
    pt.add_argument("--inspect", action="store_true", help="Inspeccionar la arquitectura en consola")
    pt.add_argument("--seed", type=int, default=2026)
    pt.add_argument("--lr", type=float, default=1e-3)
    pt.add_argument("--epochs", type=int, default=1)
    pt.add_argument("--samples", type=int, default=5000)
    pt.add_argument("--batch_size", type=int, default=BATCH_SIZE_DEFAULT)
    pt.add_argument("--force", action="store_true")
    pt.add_argument("--dataset", choices=list(DATASETS), default="fashion")

    # --- update_metrics
    pu = sub.add_parser("update", help="Actualizar métricas de un modelo registrado")
    pu.add_argument("--arch", required=True, help="Hash/id de la arquitectura")
    pu.add_argument("--metrics", action="store_true", help="Actualizar métricas con todos los resultados de los runs registrados")
    pu.add_argument("--image", action="store_true", help="Actualizar la imagen SVG de la arquitectura")
    

    # --- list
    pl = sub.add_parser("list", help="Listar arquitecturas registradas")
    pl.add_argument("--known", action="store_true", help="Mostrar solo las arquitecturas conocidas")
    # optional display items key or name
    pl.add_argument("--display", nargs="+", help="Mostrar información de las arquitecturas: id, description, metrics, runs")
    pl.add_argument("--full", action="store_true", help="Mostrar información completa de cada arquitectura")

    return p.parse_args()



def print_list(args):
    is_known = args.known
    is_full = args.full
    if is_known:
        knowns = load_known_archs()["known_archs"]
        print(f"[info] Known architectures: {len(knowns)} ---->")
        for key, entry in knowns.items():
            arch_text = ""
            id = entry.get("id", "unknown")
            if args.display is None or "id" in args.display:
                arch_text += f"\t{id}\n"
            if args.display is None or "name" in args.display:
                arch_text = arch_text.rstrip("\n")
                arch_text += f"\t{key}"
            if args.display is None or "commands" in args.display:
                commands = entry.get("commands", [])
                for command, value in commands.items():
                    arch_text += f"\n\t\t{command}: {value}"
            print(arch_text)
                    

    elif is_full:
        registry = load_registry()
        print(f"[info] Total architectures: {len(registry)}")
        for key, entry in registry.items():
            print(f"[info] \t{key}\n\t\tdescription: {entry['description']}\n\t\tmetrics: {entry.get('metrics', {})}\n\t\truns: {len(entry.get('runs', []))}")
    else:
        print("[info] Use --known or --full to see details of architectures.")




    

if __name__ == "__main__":
    args = parse_args()
    if args.cmd == "register":
            cmd_register(args)
    if args.cmd == "update":
        if args.metrics:
            cmd_update_metrics(args)
        if args.image:
            cmd_update_svg(args)
    if args.cmd == "list":
        print_list(args)
    if args.cmd == "train":
        cmd_train(args)