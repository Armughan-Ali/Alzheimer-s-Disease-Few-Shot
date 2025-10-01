import torch
import torch.nn as nn

class RSAB(nn.Module):
    """
    Region-Specific Attention Block (RSAB) emphasizes important spatial regions of the brain 
    by generating a location-specific attention map using convolutions.
    """
    def __init__(self, in_channels, out_channels):
        super(RSAB, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        self.conv2 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(in_channels, out_channels, kernel_size=5, padding=2)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x1 = self.conv1(x)
        x2 = self.conv2(x)
        x3 = self.conv3(x)
        x = x1 + x2 + x3
        attention_map = self.sigmoid(x)
        return x * attention_map

# Example usage
input_tensor = torch.randn(1, 64, 224, 224)  # Example input tensor (batch_size x channels x height x width)
rsab = RSAB(64, 128)  # Example RSAB with 64 input channels and 128 output channels
output = rsab(input_tensor)

