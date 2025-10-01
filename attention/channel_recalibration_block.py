import torch
import torch.nn as nn

class CRB(nn.Module):
    """
    Channel Recalibration Block (CRB) recalibrates feature channels to emphasize the most informative ones
    based on global pooling and point-wise convolutions.
    """
    def __init__(self, in_channels, reduction_ratio=16):
        super(CRB, self).__init__()
        self.fc1 = nn.Linear(in_channels, in_channels // reduction_ratio)
        self.fc2 = nn.Linear(in_channels // reduction_ratio, in_channels)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        b, c, h, w = x.size()
        x = x.view(b, c, -1)
        x = torch.mean(x, dim=2)  # Global Average Pooling
        x = self.fc1(x)
        x = self.fc2(x)
        x = x.view(b, c, 1, 1)
        x = self.sigmoid(x)
        return x * x

# Example usage
input_tensor = torch.randn(1, 64, 224, 224)  # Example input tensor
crb = CRB(64)
output = crb(input_tensor)

