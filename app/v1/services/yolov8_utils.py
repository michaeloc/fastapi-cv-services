import pandas as pd 
import os 
from PIL import Image, ImageDraw
import numpy as np
import numpy as np
from sklearn.cluster import DBSCAN


def calculate_bbox_distance(bbox_a, bbox_b):
    # Unpack coordinates
    c_ida, xa_min, ya_min, xa_max, ya_max = bbox_a
    c_idb, xb_min, yb_min, xb_max, yb_max = bbox_b

    # 1. Check for overlap
    # Calculate intersection coordinates
    inter_xmin = max(xa_min, xb_min)
    inter_ymin = max(ya_min, yb_min)
    inter_xmax = min(xa_max, xb_max)
    inter_ymax = min(ya_max, yb_max)

    # Check if there is actual overlap
    if inter_xmax > inter_xmin and inter_ymax > inter_ymin:
        return 0.0 # Boxes overlap, distance is 0

    # 2. Calculate separation (minimum distance)
    
    # Distance in X direction (0 if overlapping in X)
    dx = max(0, xa_min - xb_max, xb_min - xa_max)
    
    # Distance in Y direction (0 if overlapping in Y)
    dy = max(0, ya_min - yb_max, yb_min - ya_max)
    
    # Euclidean distance
    distance = np.sqrt(dx**2 + dy**2)
    return distance


def draw_bboxes_from_detections(img, detections, color='red'):
    # this function should use PIL to draw rectangles on the image
    draw = ImageDraw.Draw(img)
    W, H = img.size
    for class_id, x1, y1, x2, y2 in detections:
        draw.rectangle([x1, y1, x2, y2], outline=color, width=5)
    return img


def predict_defect_in_tiles(tiled_imgs, yolo_model):
    tiled_detections = []
    for tiled_img in tiled_imgs:
        tiled_pos = tiled_img[1]
        sub_img = tiled_img[0]
        result = yolo_model.predict(sub_img, conf=0.1, verbose=False)  # Adjust confidence threshold as needed
        coords = result[0].boxes.xyxy.cpu().numpy().tolist()
        scores = result[0].boxes.conf.cpu()
        #print(coords)
        #print(scores)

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
            #print([class_id, x_c_norm, y_c_norm, w_norm, h_norm, confidence])
        tiled_detections.append((tiled_pos[0], tiled_pos[1], detections))
    return tiled_detections


def tile_image(img, slice_size: int = 640, overlap_ratio: float = 0.2, return_grid: bool = False):
    """
    Slices an image into smaller, overlapping tiles and transforms YOLO bounding boxes.

    Args:
        image_path (str): Path to the input image.
        slice_size (int): The width and height of the square tiles (e.g., 640).
        overlap_ratio (float): The ratio of overlap between adjacent tiles (e.g., 0.2 for 20% overlap).

    Returns:
        list: A list of tuples, where each tuple contains (tile_image, tile_bboxes).
    """
    #img = Image.open(image_path)
    W, H = img.size
    
    # Calculate step size based on overlap
    step = int(slice_size * (1 - overlap_ratio))
        
    tiled_results = []
    cont_x = 0
    grid = []
    for i in range(0, H, step):
        cont_y = 0
        for j in range(0, W, step):
            # Define tile boundaries
            x_min = j
            y_min = i
            
            # Ensure the tile doesn't go outside the image boundary
            x_max = min(j + slice_size, W)
            y_max = min(i + slice_size, H)
            
            # Adjust start coordinates if we hit the edge and the slice size is larger
            if x_max - x_min < slice_size:
                x_min = W - slice_size
            if y_max - y_min < slice_size:
                y_min = H - slice_size
                
            # Skip if slice size is still not correct (e.g., image is too small)
            if x_min < 0 or y_min < 0:
                continue

            # Crop the tile
            tile_image = img.crop((x_min, y_min, x_max, y_max))

            # Add the tile and its annotations to the results
            tiled_results.append((tile_image, (cont_x, cont_y)))
            cont_y += 1
            grid.append((cont_x, cont_y))
        cont_x += 1
            
    if return_grid:
        return tiled_results, grid
    else:
        return tiled_results

def reconstruct_bboxes_from_tiles(tiled_detections: list, original_W: int, original_H: int, slice_size: int, overlap_ratio: float):
    """
    Reconstructs the bounding boxes for the original image from tiled detections 
    without applying Non-Maximum Suppression (NMS).

    Args:
        tiled_detections (list): List of detections from each tile, where each element is:
                                 [tile_index_i, tile_index_j, 
                                  [[class_id, x_c_norm, y_c_norm, w_norm, h_norm, confidence], ...]]
                                 
                                 *NOTE: tile_index_i and tile_index_j are the row/column indices
                                  used to calculate the tile's top-left offset.*
                                  
        original_W (int): Width of the original image.
        original_H (int): Height of the original image.
        slice_size (int): The size of the square tiles (e.g., 640).
        overlap_ratio (float): The ratio of overlap between adjacent tiles (e.g., 0.2 for 20% overlap).

    Returns:
        list: A list of all transformed detections for the original image 
              [[class_id, x1_orig, y1_orig, x2_orig, y2_orig, confidence], ...]
    """
    all_original_detections = []
    
    # 1. Calculate the step size using the overlap_ratio
    step = int(slice_size * (1 - overlap_ratio))
    W_tile, H_tile = slice_size, slice_size

    # 2. Iterate through all tiled detections
    for tile_index_i, tile_index_j, detections in tiled_detections:
        
        # Recalculate the top-left offset (x_min, y_min) for the tile
        # This mirrors the logic used in the tiling function
        
        # Calculate initial offset
        x_min_initial = tile_index_j * step
        y_min_initial = tile_index_i * step
        
        # Adjust for boundary tiles (if the tiling function used boundary adjustments)
        x_min = x_min_initial
        y_min = y_min_initial
        
        # Recalculate adjustment logic from the tiling function to find the exact x_min, y_min
        # The tiling function uses 'min(j + slice_size, W)' and then adjusts backwards if the slice is smaller.
        # Here we rely on the row/column indices to represent the initial step position.
        
        # Final boundary adjustment check for tiles that hit the edge
        x_max_check = x_min_initial + slice_size
        if x_max_check > original_W:
            x_min = original_W - slice_size
        
        y_max_check = y_min_initial + slice_size
        if y_max_check > original_H:
            y_min = original_H - slice_size
        
        # If the original image was smaller than the slice_size, this logic might need adjustment,
        # but for typical tiling, this correctly finds the top-left corner.
        x_min = max(0, x_min)
        y_min = max(0, y_min)
        
        # 3. Transform each bounding box in the tile
        for detection in detections:
            # Assuming detection format: [class_id, x_c_norm, y_c_norm, w_norm, h_norm, confidence]
            class_id, x_c_norm, y_c_norm, w_norm, h_norm, confidence = detection
            
            # Inverse Transformation: Normalized Tile Coords -> Original Image Pixel Coords
            
            # Step 1: Un-Normalize to tile pixel coordinates
            x1_tile = (x_c_norm - w_norm / 2) * W_tile
            y1_tile = (y_c_norm - h_norm / 2) * H_tile
            x2_tile = (x_c_norm + w_norm / 2) * W_tile
            y2_tile = (y_c_norm + h_norm / 2) * H_tile
            
            # Step 2: Translate to original image coordinates
            x1_orig = x_min + x1_tile
            y1_orig = y_min + y1_tile
            x2_orig = x_min + x2_tile
            y2_orig = y_min + y2_tile
            
            # Optional: Clip coordinates to ensure they don't exceed the original image boundaries
            x1_orig = int(max(0, x1_orig))
            y1_orig = int(max(0, y1_orig))
            x2_orig = int(min(original_W, x2_orig))
            y2_orig = int(min(original_H, y2_orig))
            
            # Store the final result
            all_original_detections.append([int(class_id), x1_orig, y1_orig, x2_orig, y2_orig, confidence])

    return all_original_detections


def filter_bbox_predictions(detections, conf_th=0.25):
    filtered_bboxes = []
    for det in detections:
        class_id = int(det[0])
        x1 = float(det[1])
        y1 = float(det[2])
        x2 = float(det[3])
        y2 = float(det[4])
        confidence = float(det[5])
        if confidence >= conf_th:
            filtered_bboxes.append([class_id, x1, y1, x2, y2])
    return filtered_bboxes


def get_joined_bboxes_dbscan(bboxes, epsilon=10.0, min_samples=1):
    """
    Docstring for get_joined_bboxes_dbscan
    
    :param bboxes: List of bboxes in [class_id, x_min, y_min, x_max, y_max] format
    :param epsilon: bboxes must be within epsilon pixels of each other to merge
    :param min_samples: Minimum number of bboxes to form a cluster
    """

    # Precompute the distance matrix
    N = len(bboxes)
    distance_matrix = np.zeros((N, N))

    for i in range(N):
        for j in range(i + 1, N):
            dist = calculate_bbox_distance(bboxes[i], bboxes[j])
            distance_matrix[i, j] = dist
            distance_matrix[j, i] = dist # Matrix is symmetric
            #print('Distance between box', i, 'and box', j, ':', dist)

    # Set your parameters
    EPSILON = epsilon
    MIN_SAMPLES = min_samples

    # Apply DBSCAN
    db = DBSCAN(eps=EPSILON, min_samples=MIN_SAMPLES, metric='precomputed')
    # We fit on a dummy range, as the distance matrix already contains all info
    db.fit(distance_matrix) 

    labels = db.labels_ # Cluster labels for each bbox
    unique_labels = set(labels)
    merged_bboxes = []
    #print('size of bboxes:', len(bboxes))
    #print('labels:', labels)
    # Iterate through clusters and merge the bboxes
    for k in unique_labels:
        class_member_mask = []
        bbox2merge = []
        for pos in range(len(labels)):
            if labels[pos] == k:
                class_member_mask.append(bboxes[pos])
    
        #print('class_member_mask:', class_member_mask)
        cluster_bboxes = np.array(class_member_mask)
        
        if len(cluster_bboxes) > 0:
            # Find the union of all bboxes in the cluster
            c_id = cluster_bboxes[0, 0]
            x_min = np.min(cluster_bboxes[:, 1])
            y_min = np.min(cluster_bboxes[:, 2])
            x_max = np.max(cluster_bboxes[:, 3])
            y_max = np.max(cluster_bboxes[:, 4])
            
            merged_bboxes.append([c_id, x_min, y_min, x_max, y_max])

    #print("--- Original BBoxes ---")
    #print(bboxes)
    #print("\n--- DBSCAN Labels ---")
    #print(labels)
    #print("\n--- Merged BBoxes ---")
    #print(merged_bboxes)

    return merged_bboxes

def get_labels_path(path):
    labels_path = path.replace('/images/', '/labels/')
    labels_path = labels_path.replace('.jpg', '.txt')
    return labels_path

def get_labels(path_img):
    labels_path = get_labels_path(path_img)
    bboxes = []
    with open(labels_path, 'r') as arq:
        for line in arq.readlines():
            tokens = line.strip().replace('\n', '').split()
            tokens = [float(x) for x in tokens]
            bboxes.append(tokens)
    return bboxes

def ajust_labels(bboxes, min_w, min_h):
    ajusted_bboxes = []
    for bbox in bboxes:
        class_id, x_c, y_c, w_n, h_n = bbox
        w_n = max(min_w, w_n)
        h_n = max(min_h, h_n)
        ajusted_bboxes.append([class_id, x_c, y_c, w_n, h_n])
    return ajusted_bboxes

def convert_xyxy_to_xywh(bboxes):
    converted_bboxes = []
    for bbox in bboxes:
        c_id, x_min, y_min, x_max, y_max = bbox
        x_c = (x_min + x_max) / 2
        y_c = (y_min + y_max) / 2
        w = x_max - x_min
        h = y_max - y_min
        converted_bboxes.append([c_id, x_c, y_c, w, h])
    return converted_bboxes


def convert_xywh_to_xyxy(bboxes, w2, h2):
    print('W and H:', w2, h2)
    converted_bboxes = []
    for bbox in bboxes:
        c_id, x_c, y_c, w, h = bbox
        x_min = x_c - w / 2
        y_min = y_c - h / 2
        x_max = x_c + w / 2
        y_max = y_c + h / 2
        print(x_min, y_min, x_max, y_max)
        #print(int(x_min*w), int(y_min*h), int(x_max*w), int(y_max*h))
        print(x_min * w2, y_min * h2, x_max * w2, y_max * h2)
        print()
        converted_bboxes.append([c_id, int(x_min*w2), int(y_min*h2), int(x_max*w2), int(y_max*h2)])
    return converted_bboxes

def prediction_analysis(bbox_targets, bbox_preds, iou_threshold=0.5):
    """
    Analyzes predictions against targets to compute true positives, false positives, and false negatives.

    Args:
        bbox_targets (list): List of ground truth bounding boxes in [class_id, x_min, y_min, x_max, y_max] format.
        bbox_preds (list): List of predicted bounding boxes in [class_id, x_min, y_min, x_max, y_max] format.
        iou_threshold (float): IoU threshold to consider a prediction as true positive.
    """
    num_corrects = 0
    num_misses = 0
    for bbox_t in bbox_targets:
        c_id_t, x1_t, y1_t, x2_t, y2_t = bbox_t
        matched = False
        for bbox_p in bbox_preds:
            c_id_p, x1_p, y1_p, x2_p, y2_p = bbox_p
            if c_id_t != c_id_p:
                continue
            
            # Calculate IoU
            inter_xmin = max(x1_t, x1_p)
            inter_ymin = max(y1_t, y1_p)
            inter_xmax = min(x2_t, x2_p)
            inter_ymax = min(y2_t, y2_p)

            if inter_xmax > inter_xmin and inter_ymax > inter_ymin:
                inter_area = (inter_xmax - inter_xmin) * (inter_ymax - inter_ymin)
                area_t = (x2_t - x1_t) * (y2_t - y1_t)
                area_p = (x2_p - x1_p) * (y2_p - y1_p)
                union_area = area_t + area_p - inter_area
                iou = inter_area / union_area
                if iou >= iou_threshold:
                    num_corrects += 1
                    matched = True
                    break
        if not matched:
            num_misses += 1
    
    num_false_positives = len(bbox_preds) - num_corrects
    
    output = {
        'num_corrects': num_corrects,
        'num_false_positives': num_false_positives,
        'num_misses': num_misses
    }

    return output

def compute_bbox_inside_segmentation(bboxes, segmentation_mask, th=0.40):
    assert len(segmentation_mask.shape) == 2
    ans = []
    """
    Computes how much bbox is inside the segmentation mask using Intersection over Union (IoU).

    Args:
        bboxes (list): Bounding box in [class_id, x_min, y_min, x_max, y_max]
        segmentation_mask (numpy array): Binary mask of the segmentation (same size as the image).
    """
    for bbox in bboxes:
        c_id, x_min, y_min, x_max, y_max = bbox
        # Create a binary mask for the bounding box
        bbox_mask = np.zeros_like(segmentation_mask, dtype=bool)
        bbox_mask[int(y_min):int(y_max), int(x_min):int(x_max)] = True

        # Calculate intersection and union
        intersection = np.logical_and(bbox_mask, segmentation_mask)

        # Compute IoU
        iou = np.sum(intersection) / np.sum(bbox_mask) if np.sum(bbox_mask) > 0 else 0.0
        print(f'Bbox inside segmentation: {iou}')
        if iou > th:
            ans.append(bbox)
    return ans