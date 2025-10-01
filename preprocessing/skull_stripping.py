
import numpy as np
import cv2
from skimage import filters

def skull_stripping(mri_image):
    """
    Performs skull stripping on MRI images using Otsu's method with median-based correction.
    This step removes the skull and non-brain regions to retain only the relevant brain tissue.

    Parameters:
    mri_image (ndarray): Grayscale MRI image.

    Returns:
    ndarray: Skull-stripped image with only brain regions.
    """
    if len(mri_image.shape) == 3:
        mri_image = cv2.cvtColor(mri_image, cv2.COLOR_BGR2GRAY)  # Convert to grayscale if it's colored

    # Apply Otsu's thresholding to segment brain region
    _, thresholded = cv2.threshold(mri_image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # Perform morphological operations to refine the skull stripping mask
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(thresholded, cv2.MORPH_CLOSE, kernel)

    # Mask the original image, removing skull and non-brain regions
    skull_free_image = cv2.bitwise_and(mri_image, mri_image, mask=mask)
    return skull_free_image

# Example usage
image = cv2.imread('brain_mri.jpg', 0)  # Load MRI image as grayscale
skull_free_image = skull_stripping(image)
cv2.imwrite('skull_stripped_image.jpg', skull_free_image)
