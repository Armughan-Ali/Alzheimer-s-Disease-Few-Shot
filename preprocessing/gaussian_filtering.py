import cv2
import numpy as np

def gaussian_filter(image, sigma=1):
    """
    Applies Gaussian filtering to reduce noise in MRI images.

    Parameters:
    image (ndarray): Input MRI image.
    sigma (float): Standard deviation for the Gaussian kernel.

    Returns:
    ndarray: Filtered image with reduced noise.
    """
    filtered_image = cv2.GaussianBlur(image, (5, 5), sigma)
    return filtered_image

# Example usage
image = cv2.imread('skull_stripped_image.jpg', 0)  # Load image
filtered_image = gaussian_filter(image, sigma=1)
cv2.imwrite('filtered_image.jpg', filtered_image)
