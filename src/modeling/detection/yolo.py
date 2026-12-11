# src/modeling/detection/yolo.py
import os
import cv2
import numpy as np
from ultralytics import YOLO

class TumorDetectorYOLO:
    def __init__(self, model_path='yolov8n.pt'):
        """
        Initializes the YOLO model for brain tumor detection.
        Defaults to the nano version ('yolov8n.pt') for optimal performance
        and fast inference, though this can be updated to a custom 'best.pt'
        after training.
        """
        self.model = YOLO(model_path)

    def train_model(self, data_yaml_path, epochs=50):
        """
        Trains the YOLO model on the annotated MRI dataset.
        Optimized for an RTX 2050 (4GB VRAM) by keeping the batch size
        at 8 and image size at 640 to prevent Out-Of-Memory (OOM) errors.
        """
        print(f"Starting training pipeline using data configuration: {data_yaml_path}")
        results = self.model.train(
            data=data_yaml_path,
            epochs=epochs,
            imgsz=640,
            batch=8,
            device=0,
            project='runs/tumor_detection',
            name='yolov8_brain_tumor'
        )
        return results

    def detect(self, image_path, conf_threshold=0.5):
        """
        Runs inference on an MRI scan and returns bounding box coordinates,
        confidence scores, and class predictions.
        """
        results = self.model.predict(
            source=image_path,
            conf=conf_threshold,
            save=False
        )

        detections = []
        for r in results:
            for box in r.boxes:
                # Extract coordinates, confidence, and class
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                cls = int(box.cls[0])

                detections.append({
                    "box": [x1, y1, x2, y2],
                    "confidence": conf,
                    "class": cls
                })

        return detections

    def extract_tumor_roi(self, image_path, detections):
        """
        Crops the detected tumor region based on bounding box coordinates.
        This cropped ROI can then be seamlessly passed into hybrid CNN,
        K-Means, or KNN architectures for deeper texture analysis.
        """
        image = cv2.imread(image_path)
        if image is None:
            raise FileNotFoundError(f"Image not found at path: {image_path}")

        rois = []
        for det in detections:
            x1, y1, x2, y2 = det["box"]
            # Crop the image array using numpy slicing
            roi = image[y1:y2, x1:x2]
            rois.append(roi)

        return rois

if __name__ == "__main__":
    # Example usage for testing the module independently
    detector = TumorDetectorYOLO()
    print("YOLOv8 module initialized successfully.")
    # detector.train_model("path/to/dataset.yaml")
