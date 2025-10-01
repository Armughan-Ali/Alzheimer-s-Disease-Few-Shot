
import torch
import numpy as np
import cv2

def generate_grad_cam(model, input_image, target_layer):
    model.eval()
    input_image.requires_grad_()

    output = model(input_image)
    pred_class = output.argmax(dim=1)

    model.zero_grad()
    output[0, pred_class].backward(retain_graph=True)

    gradients = input_image.grad.data
    activations = target_layer.output.data

    pooled_gradients = torch.mean(gradients, dim=[0, 2, 3])
    for i in range(activations.size(1)):
        activations[:, i, :, :] *= pooled_gradients[i]

    heatmap = torch.mean(activations, dim=1).squeeze()
    heatmap = np.maximum(heatmap.cpu(), 0)
    heatmap /= torch.max(heatmap)

    heatmap_resized = cv2.resize(heatmap.numpy(), (input_image.shape[3], input_image.shape[2]))
    heatmap_resized = np.uint8(255 * heatmap_resized)
    heatmap_resized = cv2.applyColorMap(heatmap_resized, cv2.COLORMAP_JET)

    original_image = input_image.squeeze().cpu().numpy().transpose(1, 2, 0)
    superimposed_image = cv2.addWeighted(original_image, 0.6, heatmap_resized, 0.4, 0)

    return superimposed_image
