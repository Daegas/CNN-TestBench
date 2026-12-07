# Architecture
# Bloque convolucional: Conv2D → ReLU → Conv2D → ReLU
# Dataset	Fashion-MNIST
# Canales	32
# Bloques	10
# Convoluciones por bloque	2
# Profundidad	20 convoluciones
# Kernel	3 × 3
# Stride	1
# Padding	1
# Activación	ReLU
# Resolución espacial	28 × 28
# Clasificador	Global Average Pooling + Linear
from pathlib import Path
import sys
#PROJECT_PATH = Path("/Users/daragama/Documents/ProyectosVarios/CNN-TestBench/")
PROJECT_PATH = Path(__file__).parent.parent.parent

print("PROJECT_PATH:", PROJECT_PATH)
DATA_PATH = PROJECT_PATH / "scripts" / "data"
sys.path.append(str(DATA_PATH))
print("DATA_PATH:", DATA_PATH)


import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms

from torch.utils.data import DataLoader, random_split

# Reproducibilidad
SEED = 2026
torch.manual_seed(SEED)

# Dispositivo de ejecución
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("PyTorch:", torch.__version__)
print("Torchvision:", torchvision.__version__)
print("Dispositivo:", device)


BATCH_SIZE = 64



################
# DATA LOADING #
################

transform = transforms.Compose([
    transforms.ToTensor(),
    # transforms.Normalize((0.2860,), (0.3530,))  # media/std FashionMNIST
])

train_full = torchvision.datasets.FashionMNIST(
    root=DATA_PATH,
    train=True,
    download=False,   
    transform=transform
)

test_dataset = torchvision.datasets.FashionMNIST(
    root=DATA_PATH,
    train=False,
    download=False,
    transform=transform
)

print(f"Conjunto de entrenaiento:{len(train_full)}, Conjunto de prueba: {len(test_dataset)}")
print(f"Image size {train_full[0][0].shape}")  # torch.Size([1, 28, 28])


# Separar
train_dataset, val_dataset = random_split(
    train_full,
    [55000, 5000],
    generator=torch.Generator().manual_seed(SEED)
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)



################
# Architecture #
################

class ConvBlock(nn.Module):

    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.conv1 = nn.Conv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=3,
            stride=1,
            padding=1
        )

        self.conv2 = nn.Conv2d(
            in_channels=out_channels,
            out_channels=out_channels,
            kernel_size=3,
            stride=1,
            padding=1
        )

        self.activation = nn.ReLU()

    def forward(self, x):

        x = self.conv1(x)
        x = self.activation(x)

        x = self.conv2(x)
        x = self.activation(x)

        return x

block = ConvBlock(1, 32)

x = torch.randn(64, 1, 28, 28)

output = block(x)

print(output.shape)

print("Parámetros:", sum(p.numel() for p in block.parameters()))


#######################
# Architecture + Skip #
#######################

class ResidualBlock(nn.Module):

    def __init__(self, channels):
        super().__init__()

        self.conv1 = nn.Conv2d(
            channels, channels,
            kernel_size=3, stride=1, padding=1
        )

        self.conv2 = nn.Conv2d(
            channels, channels,
            kernel_size=3, stride=1, padding=1
        )

        self.activation = nn.ReLU()

    def forward(self, x):

        identity = x

        out = self.conv1(x)
        out = self.activation(out)

        out = self.conv2(out)

        out = out + identity

        out = self.activation(out)

        return out

block = ResidualBlock(32)

x = torch.randn(64, 32, 28, 28)

output = block(x)

print(output.shape)

print("Parámetros:", sum(p.numel() for p in block.parameters()))


class Classifier(nn.Module):

    def __init__(self, in_channels, num_classes):
        super().__init__()

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(in_channels, num_classes)

    def forward(self, x):

        x = self.pool(x)
        x = self.flatten(x)
        x = self.fc(x)

        return x


classifier = Classifier(32, 10)

x = torch.randn(64, 32, 28, 28)

output = classifier(x)

print(output.shape)



class TraditionalCNN(nn.Module):

    def __init__(self, num_classes=10):
        super().__init__()

        self.stem = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU()
        )

        self.blocks = nn.Sequential(
            *[ConvBlock(32, 32) for _ in range(10)]
        )

        self.classifier = Classifier(32, num_classes)

    def forward(self, x):

        x = self.stem(x)
        x = self.blocks(x)
        x = self.classifier(x)

        return x


model = TraditionalCNN()


class ResidualCNN(nn.Module):

    def __init__(self, num_classes=10):
        super().__init__()

        self.stem = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU()
        )

        self.blocks = nn.Sequential(
            *[ResidualBlock(32) for _ in range(10)]
        )

        self.classifier = Classifier(32, num_classes)

    def forward(self, x):

        x = self.stem(x)
        x = self.blocks(x)
        x = self.classifier(x)

        return x



##### COMPARE

# Crear las dos arquitecturas
model_plain = TraditionalCNN()
model_res = ResidualCNN()

# Copiar exactamente los mismos pesos
model_res.load_state_dict(model_plain.state_dict())

# Crear un único batch compartido
torch.manual_seed(42)

x = torch.randn(64, 1, 28, 28)
y = torch.randint(0, 10, (64,))

criterion = nn.CrossEntropyLoss()


def get_gradients(model, x, y):

    model.zero_grad()

    output = model(x)
    loss = criterion(output, y)

    loss.backward()

    gradients = {}

    for name, module in model.named_modules():

        if isinstance(module, nn.Conv2d):
            gradients[name] = module.weight.grad.norm().item()

    return gradients


# Medir ambas arquitecturas
grad_plain = get_gradients(model_plain, x, y)
grad_res = get_gradients(model_res, x, y)


# Comparar
print(f"{'Capa':20s} {'Tradicional':>15s} {'Residual':>15s}")

for name in grad_plain:

    print(
        f"{name:20s} "
        f"{grad_plain[name]:15.6e} "
        f"{grad_res[name]:15.6e}"
    )

# PLOT - gradientes

import matplotlib.pyplot as plt
import numpy as np

layers = list(grad_plain.keys())

values_plain = [grad_plain[name] for name in layers]
values_res = [grad_res[name] for name in layers]

x = np.arange(len(layers))

plt.figure(figsize=(14, 6))

plt.plot(
    x, values_plain,
    marker="o",
    label="CNN tradicional"
)

plt.plot(
    x, values_res,
    marker="o",
    label="CNN residual"
)
plt.gca().invert_xaxis()

plt.yscale("log")

plt.xticks(x, layers, rotation=60, ha="right")

plt.xlabel("Capa convolucional (Siguiendo el orden de backward)")
plt.ylabel("Norma L2 del gradiente (escala logarítmica)")

plt.title("Comparación de gradientes por capa")

plt.legend()
plt.grid(True, which="both", alpha=0.3)

plt.tight_layout()
plt.show()

# Hardware check
import torch

print("PyTorch:", torch.__version__)
print("MPS disponible:", torch.backends.mps.is_available())
print("MPS integrado:", torch.backends.mps.is_built())

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

print("Dispositivo:", device)

# RUN in MPS
model_plain = TraditionalCNN().to(device)
model_res = ResidualCNN().to(device)

# Copiar exactamente los mismos pesos
model_res.load_state_dict(model_plain.state_dict())

print("CNN tradicional:", next(model_plain.parameters()).device)
print("CNN residual:", next(model_res.parameters()).device)

# One batch try on MPS
images, labels = next(iter(train_loader))

images = images.to(device)
labels = labels.to(device)

print("Imágenes:", images.device)
print("Etiquetas:", labels.device)
print("Forma de imágenes:", images.shape)
print("Forma de etiquetas:", labels.shape)


# CRITERION & OPTIMIZER
criterion = nn.CrossEntropyLoss()
optimizer_plain = torch.optim.Adam(
    model_plain.parameters(),
    lr=0.001
)

optimizer_res = torch.optim.Adam(
    model_res.parameters(),
    lr=0.001
)

# ONE EPOCH TRAINING FUNCTION
def train_one_epoch(model, loader, criterion, optimizer, device):

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    # Identificar las capas convolucionales
    conv_layers = {
        name: module
        for name, module in model.named_modules()
        if isinstance(module, nn.Conv2d)
    }

    # Guardar las normas por batch
    grad_history = {name: [] for name in conv_layers}

    for images, labels in loader:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()

        # Registrar gradientes de cada convolución
        for name, module in conv_layers.items():
            grad_norm = module.weight.grad.norm().item()
            grad_history[name].append(grad_norm)

        optimizer.step()

        running_loss += loss.item() * images.size(0)

        predictions = outputs.argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    epoch_loss = running_loss / total
    epoch_accuracy = correct / total

    # Calcular media y desviación estándar
    grad_stats = {}

    for name, values in grad_history.items():
        grad_stats[name] = {
            "mean": np.mean(values),
            "std": np.std(values)
        }

    return epoch_loss, epoch_accuracy, grad_stats


loss, accuracy, grad_stats = train_one_epoch(
    model_plain,
    train_loader,
    criterion,
    optimizer_plain,
    device
)
results_plain = {
    "loss": loss,
    "accuracy": accuracy,
    "grad_stats": grad_stats
}
print(f"Loss: {loss:.4f}")
print(f"Accuracy: {accuracy:.4f}")

for name, stats in grad_stats.items():
    print(
        f"{name:20s} "
        f"Mean: {stats['mean']:.6e} "
        f"Std: {stats['std']:.6e}"
    )


loss, accuracy, grad_stats = train_one_epoch(
    model_res,
    train_loader,
    criterion,
    optimizer_plain,
    device
)

results_res = {
    "loss": loss,
    "accuracy": accuracy,
    "grad_stats": grad_stats
}


print("\nCNN Residual")
print(f"Loss: {loss:.4f}")
print(f"Accuracy: {accuracy:.4f}")
for name, stats in grad_stats.items():
    print(
        f"{name:20s} "
        f"Mean: {stats['mean']:.6e} "
        f"Std: {stats['std']:.6e}"
    )



# PLOT GRADIENTS COMPARISON
stats_plain = results_plain["grad_stats"]
stats_res = results_res["grad_stats"]

import plotly.graph_objects as go
import numpy as np

layers = list(stats_plain.keys())

mean_plain = np.array([
    stats_plain[name]["mean"] for name in layers
])
std_plain = np.array([
    stats_plain[name]["std"] for name in layers
])

mean_res = np.array([
    stats_res[name]["mean"] for name in layers
])
std_res = np.array([
    stats_res[name]["std"] for name in layers
])


# grafica
fig = go.Figure()

# CNN tradicional: banda superior
fig.add_trace(go.Scatter(
    x=layers,
    y=mean_plain + std_plain,
    mode="lines",
    line=dict(width=0),
    showlegend=False,
    hoverinfo="skip"
))

# CNN tradicional: banda inferior
fig.add_trace(go.Scatter(
    x=layers,
    y=np.maximum(mean_plain - std_plain, 1e-16),
    mode="lines",
    line=dict(width=0),
    fill="tonexty",
    fillcolor="rgba(31, 119, 180, 0.15)",
    showlegend=False,
    hoverinfo="skip"
))

# Media tradicional
fig.add_trace(go.Scatter(
    x=layers,
    y=mean_plain,
    mode="lines+markers",
    name="CNN tradicional",
    line=dict(width=2),
    hovertemplate="%{x}<br>Media: %{y:.3e}<extra></extra>"
))

# CNN residual: banda superior
fig.add_trace(go.Scatter(
    x=layers,
    y=mean_res + std_res,
    mode="lines",
    line=dict(width=0),
    showlegend=False,
    hoverinfo="skip"
))

# CNN residual: banda inferior
fig.add_trace(go.Scatter(
    x=layers,
    y=np.maximum(mean_res - std_res, 1e-16),
    mode="lines",
    line=dict(width=0),
    fill="tonexty",
    fillcolor="rgba(255, 127, 14, 0.15)",
    showlegend=False,
    hoverinfo="skip"
))

# Media residual
fig.add_trace(go.Scatter(
    x=layers,
    y=mean_res,
    mode="lines+markers",
    name="CNN residual",
    line=dict(width=2),
    hovertemplate="%{x}<br>Media: %{y:.3e}<extra></extra>"
))

fig.update_layout(
    title="Gradientes por capa: CNN tradicional vs residual",
    xaxis_title="Capas convolucionales",
    yaxis_title="Norma L2 del gradiente",
    template="plotly_white",
    hovermode="x unified",
    width=1100,
    height=650
)

fig.update_yaxes(type="log")
fig.update_xaxes(autorange="reversed")

fig.show()