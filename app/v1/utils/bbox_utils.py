from PIL import Image
import cv2
import numpy as np
from typing import Tuple


def convert_bbox_to_relative(box, image):
  """ converts bounding box pixel coordinates to relative coordinates in the
  range 0-999 """
  return [
      (box[0]/image.width)*999,
      (box[1]/image.height)*999,
      (box[2]/image.width)*999,
      (box[3]/image.height)*999,
    ]


def convert_relative_to_bbox(relative, image):
  """ converts list of relative coordinates to pixel coordinates """
  return [
      (relative[0]/999)*image.width,
      (relative[1]/999)*image.height,
      (relative[2]/999)*image.width,
      (relative[3]/999)*image.height,
    ]


def convert_relative_to_loc(relative_coordinates):
  """ converts a list of relative coordinate positions x1, y1, x2, y2 to a 
  string of position tokens """
  return ''.join([f'<loc_{i}>' for i in relative_coordinates])


def convert_bbox_to_loc(box, image):
  """ convert bounding box pixel coordinates to position tokens """
  relative_coordinates = convert_bbox_to_relative(box, image)
  return convert_relative_to_loc(relative_coordinates)


def polygon_to_mask(polygon: np.ndarray, resolution_wh: Tuple[int, int]) -> np.ndarray:
    width, height = resolution_wh
    mask = np.zeros((height, width))

    cv2.fillPoly(mask, [polygon], color=1)
    return mask.astype(bool)