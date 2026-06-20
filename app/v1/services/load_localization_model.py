import os
import mlflow
import glob
import torch
from dotenv import load_dotenv 
from ultralytics import YOLO
from v1.services import yolov8_utils as yv8u
from PIL import Image

load_dotenv()
     
os.environ['KMP_DUPLICATE_LIB_OK']='True'

class Yolov8DefectDetection:
    

    def __init__(self, path2artifact, conf_threshold = 0.25):
        self.path2artifact = path2artifact
        self.conf_threshold = conf_threshold
        
        if not os.path.exists(self.path2artifact):
            raise FileNotFoundError(f"Path {self.path2artifact} does not exist.")
        
        self.model = YOLO(self.path2artifact)
        self.model.eval()

    def localize_tile(self, sub_img: Image.Image):
        result = self.model.predict(
            sub_img, conf=self.conf_threshold, verbose=False
            )  # Adjust confidence threshold as needed
        coords = result[0].boxes.xyxy.cpu().numpy().tolist()
        scores = result[0].boxes.conf.cpu()

        detections = []
        # class_id, x_c_norm, y_c_norm, w_norm, h_norm, confidence
        for idx, coord in enumerate(coords):
            x1, y1, x2, y2 = coord
            w = x2 - x1
            h = y2 - y1
            x_c = x1 + w / 2
            y_c = y1 + h / 2
            x_c_norm = x_c / 640
            y_c_norm = y_c / 640
            w_norm = w / 640
            h_norm = h / 640
            confidence = scores[idx].item()
            class_id = 0  # Assuming single class for simplicity; modify as needed
            detections.append([class_id, x_c_norm, y_c_norm, w_norm, h_norm, confidence])

        return detections
    
    def predict_defect_in_tiles(self, tiled_imgs):
        tiled_detections = []
        for tiled_img in tiled_imgs:
            tiled_pos = tiled_img[1]
            sub_img = tiled_img[0]
            detections = self.localize_tile(sub_img)
            tiled_detections.append((tiled_pos[0], tiled_pos[1], detections))
        return tiled_detections
    
    def localize(self, img: Image.Image):
        SLICE_SIZE = 640

        print('1 - Tiling the image into smaller slices')
        tiled_imgs, grid = yv8u.tile_image(
            img, slice_size=SLICE_SIZE, overlap_ratio=0.2, return_grid=True
            )
        
        print('2 - Predicting defects in tiles')
        tiled_detections = self.predict_defect_in_tiles(tiled_imgs)

        print('3 - Reconstructing original detections from tiles')
        original_detections = yv8u.reconstruct_bboxes_from_tiles(
            tiled_detections, img.size[0], img.size[1], 
            slice_size=SLICE_SIZE, overlap_ratio=0.2
            )

        print('4 - Filtering detections by confidence threshold:', self.conf_threshold)
        filtered_detections = yv8u.filter_bbox_predictions(
            original_detections, conf_th=self.conf_threshold
            )
        
        if len(filtered_detections) == 0:
            return []
        
        print('5 - Joining overlapping boxes using Clustering (DBSCAN)')
        joined_boxes = yv8u.get_joined_bboxes_dbscan(filtered_detections, epsilon=0.01)
        
        return joined_boxes

if __name__ == "__main__":
    m = Yolov8DefectDetection(path2artifact="best.pt")
    
    


