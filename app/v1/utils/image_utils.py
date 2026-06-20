import os
from torchvision import transforms
from io import BytesIO
from PIL import Image, ImageOps
from scipy.ndimage import binary_fill_holes
import numpy as np


data_transforms = transforms.Compose([
        
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

dino_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

data_transforms_yolo = transforms.Compose([
        transforms.Resize((224,224)),
        # transforms.CenterCrop(224),
        transforms.ToTensor()        
    ])


def pad_to_square(image, fill=(0, 0, 0)):
    """Pad an image to make it square without stretching."""
    w, h = image.size
    max_side = max(w, h)

    padding = (
        (max_side - w) // 2,        # left
        (max_side - h) // 2,        # top
        max_side - w - (max_side - w) // 2,  # right
        max_side - h - (max_side - h) // 2   # bottom
    )

    return ImageOps.expand(image, padding, fill=fill)


async def read_image_from_file(file, filename, cache=False) -> Image.Image:
    image = Image.open(BytesIO(file)).convert("RGB")
    
    if cache:
        image_cache_path = os.path.join("cache", filename)
        image.save(image_cache_path)
    
    return image


def extract_and_crop_region_using_mask(img: Image.Image, mask):
    """
    Extracts the region defined by a mask from the image, creates a new image with a white background,
    and crops it to the bounding box of the mask.
    
    Args:
        image_path (str): Path to the original image.
        mask (numpy.ndarray): A NumPy array of 0.0 and 1.0 values representing the mask.
    
    Returns:
        Numpy array: Cropped image with the masked region on a white background.
    """

    # Load the original image
    image = img.convert("RGB")

    # Ensure the mask is a binary mask with 0 and 1 values
    mask = (mask > 0).astype(np.uint8)

    # Fill small holes using morphological closing
    filled_mask = np.zeros_like(mask, dtype=bool)
    filled_mask[0] = binary_fill_holes(mask[0]).astype(bool)
    filled_mask = filled_mask.astype(mask.dtype)
    if filled_mask.ndim == 3 and filled_mask.shape[0] == 1:
        filled_mask = filled_mask.squeeze(0)

    # Get the bounding box of the masked region
    coords = np.argwhere(filled_mask)
    y_min, x_min = coords.min(axis=0)
    y_max, x_max = coords.max(axis=0)

    # Crop the original image and the mask to the bounding box
    cropped_image = image.crop((x_min, y_min, x_max, y_max))
    cropped_mask = filled_mask[y_min:y_max, x_min:x_max]

    # Create a white background image with the size of the cropped region
    white_background = Image.new("RGB", cropped_image.size, (255, 255, 255))

    # Apply the mask to the cropped image
    cropped_image_array = np.array(cropped_image)
    result_image_array = np.where(cropped_mask[..., None] == 1, cropped_image_array, np.array(white_background))

    if result_image_array is not None and result_image_array.size > 0 and np.any(result_image_array):
       return result_image_array
    else:
       return None
