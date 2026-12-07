import torch.nn as nn
from code.backyard.models.blocks.two_layer import ConvBlock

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

