
import torch
import torch.nn.functional as F
import numpy as np
import cv2

def generate_grad_cam_plus(model, input_image, target_layer):
    model.eval()
    input_image.requires_grad_()

    # Forward pass
    output = model(input_image)
    pred_class = output.argmax(dim=1)

    # Backward pass
    model.zero_grad()
    output[0, pred_class].backward(retain_graph=True)

    # Get gradients and activations
    gradients = input_image.grad.data
    activations = target_layer.output.data

    # Grad-CAM++ calculations
    alpha = torch.mean(gradients, dim=[0, 2, 3])
    alpha = alpha.view(1, -1)
    weighted_gradients = gradients * alpha.unsqueeze(2).unsqueeze(3)

    # Compute final heatmap
    heatmap = torch.sum(weighted_gradients, dim=1).squeeze()
    heatmap = np.maximum(heatmap.cpu(), 0)
    heatmap /= torch.max(heatmap)

    return heatmap

def apply_grad_cam_plus(model, input_image, target_layer):
    # Generate Grad-CAM++ heatmap
    heatmap = generate_grad_cam_plus(model, input_image, target_layer)

    # Convert the heatmap to a 3-channel image for visualization
    heatmap_resized = cv2.resize(heatmap.numpy(), (input_image.shape[3], input_image.shape[2]))
    heatmap_resized = np.uint8(255 * heatmap_resized)
    heatmap_resized = cv2.applyColorMap(heatmap_resized, cv2.COLORMAP_JET)

    # Combine the heatmap with the original image
    original_image = input_image.squeeze().cpu().numpy().transpose(1, 2, 0)
    superimposed_image = cv2.addWeighted(original_image, 0.6, heatmap_resized, 0.4, 0)

    return superimposed_image
