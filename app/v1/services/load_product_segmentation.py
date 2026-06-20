import torch
from segmentation_models_pytorch import Unet
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2
import numpy as np


def get_transforms(training=True, image_size=(512, 512)):
    if training:
        return A.Compose([
            A.Resize(*image_size),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.2),
            A.RandomRotate90(p=0.5),
            A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.1, rotate_limit=15, p=0.5),
            A.RandomBrightnessContrast(p=0.3),
            A.GaussNoise(p=0.2),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ])
    else:
        return A.Compose([
            A.Resize(*image_size),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ])


class ProductSegmentationUNet():

    def __init__(self, path_ckp: str):
        self.ckp = torch.load(path_ckp, map_location='cpu')
        self.config = self.ckp['config']
        self.img_size = self.config['image_size']
        self.transforms = get_transforms(training=False, image_size=self.img_size)
        self.model = self._build_model()
    
    def _build_model(self):
        model = Unet(
            encoder_name=self.config['encoder'],
            encoder_weights=self.config['encoder_weights'],
            in_channels=self.config['in_channels'],
            classes=self.config['classes'],
        )
        model.load_state_dict(self.ckp['model_state_dict'])
        model.eval()
        return model
    
    def _sum_product_pixels(self, image: Image.Image):
        segmentation_mask = self.predict_from_image(image)
        mask_np = np.array(segmentation_mask)
        return np.sum(mask_np > 0)
    
    def _sum_product_pixels_from_output(self, segmentation_mask):
        mask_np = np.array(segmentation_mask)
        return np.sum(mask_np > 0)
    
    def predict_from_image(self, image: Image.Image): 
        transformed = self.transforms(image=np.array(image))
        input_tensor = transformed['image'].unsqueeze(0)

        with torch.no_grad():
            output = self.model(input_tensor)

        # Binary segmentation mask with same size as input image
        output = torch.sigmoid(output)
        output = (output > 0.5).float()
        output = output.squeeze().cpu().numpy()
        output = (output * 255).astype(np.uint8)
        output = Image.fromarray(output)
        output = output.resize(image.size)

        return output
    
    def filter_bboxes_from_mask(self, mask: Image.Image, bboxes: list):
        mask_np = np.array(mask)
        filtered_bboxes = []
        th = 0.3
        for bbox in bboxes:
            x_min, y_min, x_max, y_max = map(int, bbox)
            bbox_mask = mask_np[y_min:y_max, x_min:x_max]
            bbox_area = (x_max - x_min) * (y_max - y_min)
            area_inside_mask = np.sum(bbox_mask > 0)
            if area_inside_mask / bbox_area >= th:
                filtered_bboxes.append(bbox)

        return filtered_bboxes