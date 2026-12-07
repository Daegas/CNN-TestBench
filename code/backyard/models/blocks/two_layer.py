import torch.nn as nn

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


