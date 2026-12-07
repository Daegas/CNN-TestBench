
import torch
import torchvision
import torchvision.transforms as transforms

from torch.utils.data import DataLoader, random_split

# Reproducibilidad
SEED = 2026
torch.manual_seed(SEED)
BATCH_SIZE = 64


# Dispositivo de ejecución
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("PyTorch:", torch.__version__)
print("Torchvision:", torchvision.__version__)
print("Dispositivo:", device)


# Transformación de imágenes x_tesnor = x_original/255
transform = transforms.ToTensor()

# Dataset de entrenamiento original
train_full = torchvision.datasets.FashionMNIST(
    root="./data",
    train=True,
    download=True,
    transform=transform
)

# Dataset de prueba
test_dataset = torchvision.datasets.FashionMNIST(
    root="./data",
    train=False,
    download=True,
    transform=transform
)

print("Entrenamiento:", len(train_full))
print("Prueba:", len(test_dataset))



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
