"""
Utility functions for face detection, preprocessing, and prediction smoothing
"""

import cv2
import numpy as np
from collections import deque


class FaceDetector:
    """Face detection using OpenCV Haar Cascade"""
    def __init__(self):
        """Initialize face detector with Haar Cascade"""
        # Load pre-trained Haar Cascade for face detection
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        
    def detect_faces(self, image, scale_factor=1.1, min_neighbors=5, min_size=(30, 30)):
        """
        Detect faces in an image
        Args:
            image: Input image (BGR or grayscale)
            scale_factor: Parameter specifying how much the image size is reduced
            min_neighbors: Parameter specifying how many neighbors each candidate rectangle should have
            min_size: Minimum possible object size
        Returns:List of face bounding boxes [(x, y, w, h), ...]
        """
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
            
        # Detect faces
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=scale_factor,
            minNeighbors=min_neighbors,
            minSize=min_size,
            flags=cv2.CASCADE_SCALE_IMAGE
        )
        
        return faces


class ImagePreprocessor:
    """Image preprocessing for model input"""
    
    def __init__(self, target_size=(128, 128)):
        """
        Initialize preprocessor
        Args: target_size: Target image size (width, height)
        """
        self.target_size = target_size
        
    def preprocess_face(self, face_image):
        """
        Preprocess face image for model input
        Args: face_image: Face image (BGR format)
        Returns: Preprocessed image ready for model
        """
        # Resize to target size
        resized = cv2.resize(face_image, self.target_size, interpolation=cv2.INTER_AREA)
        
        # Convert BGR to RGB (model expects RGB)
        rgb_image = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        
        # Normalize to [0, 1] range
        normalized = rgb_image.astype(np.float32) / 255.0
        
        # Add batch dimension
        batch_image = np.expand_dims(normalized, axis=0)
        
        return batch_image
    
    def extract_face_roi(self, image, bbox, padding=0.2):
        """
        Extract face region of interest with padding
        Args:
            image: Full image
            bbox: Face bounding box (x, y, w, h)
            padding: Padding ratio around face  
        Returns:
            Extracted face image
        """
        x, y, w, h = bbox
        
        # Add padding
        pad_w = int(w * padding)
        pad_h = int(h * padding)
        
        # Calculate padded coordinates
        x1 = max(0, x - pad_w)
        y1 = max(0, y - pad_h)
        x2 = min(image.shape[1], x + w + pad_w)
        y2 = min(image.shape[0], y + h + pad_h)
        
        # Extract face ROI
        face_roi = image[y1:y2, x1:x2]
        
        return face_roi


class PredictionSmoother:
    """Smooth predictions over time for stable results"""
    
    def __init__(self, window_size=5):
        """
        Initialize prediction smoother
        Args:
            window_size: Number of recent predictions to average
        """
        self.window_size = window_size
        self.age_buffer = deque(maxlen=window_size)
        self.gender_buffer = deque(maxlen=window_size)
        
    def add_prediction(self, age, gender_prob):
        """
        Add new prediction to buffer
        Args:
            age: Predicted age
            gender_prob: Gender probability (0-1)
        """
        self.age_buffer.append(age)
        self.gender_buffer.append(gender_prob)
        
    def get_smoothed_prediction(self):
        """
        Get smoothed prediction from buffer
        Returns: Tuple of (smoothed_age, smoothed_gender_prob)
        """
        if len(self.age_buffer) == 0:
            return None, None
            
        # Average predictions
        smoothed_age = np.mean(self.age_buffer)
        smoothed_gender_prob = np.mean(self.gender_buffer)
        
        return smoothed_age, smoothed_gender_prob
    
    def reset(self):
        """Clear prediction buffers"""
        self.age_buffer.clear()
        self.gender_buffer.clear()


def draw_predictions(image, bbox, age, gender, gender_confidence):
    """
    Draw bounding box and predictions on image
    Args:
        image: Input image
        bbox: Face bounding box (x, y, w, h)
        age: Predicted age
        gender: Gender label ('Male' or 'Female')
        gender_confidence: Gender confidence percentage
        
    Returns: Image with annotations
    """
    x, y, w, h = bbox
    
    # Draw bounding box
    cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 2)
    
    # Prepare text
    age_text = f"Age: {int(age)}"
    gender_text = f"{gender} ({gender_confidence:.1f}%)"
    
    # Draw background rectangles for text
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.6
    thickness = 2
    
    # Age text
    (text_width, text_height), _ = cv2.getTextSize(age_text, font, font_scale, thickness)
    cv2.rectangle(image, (x, y - 40), (x + text_width + 10, y - 40 + text_height + 10), (0, 255, 0), -1)
    cv2.putText(image, age_text, (x + 5, y - 25), font, font_scale, (0, 0, 0), thickness)
    
    # Gender text
    (text_width, text_height), _ = cv2.getTextSize(gender_text, font, font_scale, thickness)
    cv2.rectangle(image, (x, y - 70), (x + text_width + 10, y - 70 + text_height + 10), (0, 255, 0), -1)
    cv2.putText(image, gender_text, (x + 5, y - 55), font, font_scale, (0, 0, 0), thickness)
    
    return image


def calculate_fps(start_time, frame_count):
    """
    Calculate frames per second
    Args:
        start_time: Start time in seconds
        frame_count: Number of frames processed
    Returns:FPS value
    """
    import time
    elapsed_time = time.time() - start_time
    if elapsed_time > 0:
        fps = frame_count / elapsed_time
    else:
        fps = 0
    return fps


def parse_utkface_filename(filename):
    """
    Parse UTKFace dataset filename to extract age and gender
    Filename format: [age]_[gender]_[race]_[date&time].jpg
    Gender: 0 = Male, 1 = Female
    Args: filename: UTKFace image filename
    Returns: Tuple of (age, gender) or (None, None) if parsing fails
    """
    try:
        parts = filename.split('_')
        age = int(parts[0])
        gender = int(parts[1])
        
        # Validate ranges
        if age < 0 or age > 116:  # UTKFace age range
            return None, None
        if gender not in [0, 1]:
            return None, None
            
        return age, gender
    except (ValueError, IndexError):
        return None, None


def get_gender_label(gender_value):
    """
    Convert gender value to label
    Args:gender_value: 0 or 1
    Returns: 'Male' or 'Female'
    """
    return 'Female' if gender_value == 1 else 'Male'


if __name__ == "__main__":
    # Test utilities
    print("Testing utility functions...")
    
    # Test face detector
    detector = FaceDetector()
    print(" Face detector initialized")
    
    # Test preprocessor
    preprocessor = ImagePreprocessor()
    print("Image preprocessor initialized")
    
    # Test smoother
    smoother = PredictionSmoother(window_size=5)
    smoother.add_prediction(25, 0.8)
    smoother.add_prediction(26, 0.85)
    age, gender = smoother.get_smoothed_prediction()
    print(f"Prediction smoother working: Age={age:.1f}, Gender={gender:.2f}")
    
    # Test filename parsing
    age, gender = parse_utkface_filename("25_1_0_20170116174525125.jpg")
    print(f"Filename parsing: Age={age}, Gender={get_gender_label(gender)}")
    
    print("\nAll utility functions working correctly!")

