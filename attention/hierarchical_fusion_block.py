import torch
import torch.nn as nn

class HFB(nn.Module):
    """
    Hierarchical Fusion Block (HFB) combines features from Region-Specific Attention Block (RSAB)
    and Channel Recalibration Block (CRB) to create a comprehensive representation of brain features.
    The fusion is performed at different levels to maintain spatial and channel-wise context.
    """
    def __init__(self, in_channels, out_channels):
        super(HFB, self).__init__()
        self.rsab = RSAB(in_channels, out_channels)  # Region-Specific Attention Block
        self.crb = CRB(in_channels, reduction_ratio=16)  # Channel Recalibration Block
        self.fusion_conv = nn.Conv2d(out_channels * 2, out_channels, kernel_size=1)

    def forward(self, x):
        # Generate the features from RSAB and CRB
        rsab_output = self.rsab(x)
        crb_output = self.crb(x)
        
        # Concatenate the outputs from both attention blocks
        fused_output = torch.cat((rsab_output, crb_output), dim=1)
        
        # Apply a convolutional layer to fuse the features at a deeper level
        fused_output = self.fusion_conv(fused_output)
        
        return fused_output

# Example usage
input_tensor = torch.randn(1, 64, 224, 224)  # Example input tensor (batch_size x channels x height x width)
hfb = HFB(64, 128)  # Create an instance of the HFB
output = hfb(input_tensor)  # Apply the HFB

