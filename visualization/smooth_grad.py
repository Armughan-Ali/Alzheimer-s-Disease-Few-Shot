
import torch
import numpy as np
import matplotlib.pyplot as plt

def generate_smooth_grad(model, input_image, target_layer, n_samples=50, noise_level=0.1):
    model.eval()
    input_image.requires_grad_()

    # Forward pass
    output = model(input_image)
    pred_class = output.argmax(dim=1)

    # Add noise and compute gradients
    gradients = torch.zeros_like(input_image)
    for i in range(n_samples):
        noise = noise_level * torch.randn_like(input_image)
        noisy_image = input_image + noise
        noisy_image.requires_grad_()

        model.zero_grad()
        output = model(noisy_image)
        output[0, pred_class].backward(retain_graph=True)

        gradients += noisy_image.grad.data

    # Compute final smoothed gradients
    smoothed_gradients = gradients / n_samples
    smoothed_gradients = smoothed_gradients.squeeze().cpu().numpy()

    return smoothed_gradients

def plot_smooth_grad(smoothed_gradients):
    # Plot the smoothed gradients
    plt.imshow(smoothed_gradients, cmap='jet')
    plt.colorbar()
    plt.title('SmoothGrad Visualization')
    plt.show()
