"""
Streamlit Web Application for Real-Time Age and Gender Detection
Supports image upload and live webcam detection
"""

import streamlit as st
import cv2
import numpy as np
import time
from PIL import Image
import tensorflow as tf
from tensorflow import keras

from utils import (
    FaceDetector, ImagePreprocessor, PredictionSmoother,
    draw_predictions, get_gender_label
)


# Page configuration
st.set_page_config(
    page_title="Age & Gender Detection",
    page_icon="👤",
    layout="wide",
    initial_sidebar_state="expanded"
)


# Custom CSS for modern UI
st.markdown("""
    <style>
    .main {
        background-color: #f5f7fa;
    }
    .stButton>button {
        width: 100%;
        background-color: #4CAF50;
        color: white;
        font-weight: bold;
        border-radius: 10px;
        padding: 10px;
        border: none;
        transition: 0.3s;
    }
    .stButton>button:hover {
        background-color: #45a049;
        transform: scale(1.02);
    }
    .prediction-box {
        background-color: white;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        margin: 10px 0;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 20px;
        border-radius: 10px;
        text-align: center;
        margin: 10px 0;
    }
    </style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model(model_path='saved_model/best_model.h5'):
    """Load trained model (cached)"""
    try:
        model = keras.models.load_model(model_path)
        return model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        st.info("Please train the model first using train.py")
        return None


@st.cache_resource
def initialize_detectors():
    """Initialize face detector and preprocessor (cached)"""
    face_detector = FaceDetector()
    preprocessor = ImagePreprocessor(target_size=(128, 128))
    return face_detector, preprocessor


def predict_age_gender(model, face_image, preprocessor):
    """
    Predict age and gender for a face image
    
    Args:
        model: Trained model
        face_image: Face image (BGR)
        preprocessor: Image preprocessor
        
    Returns:
        Tuple of (age, gender_label, gender_confidence)
    """
    # Preprocess image
    processed_image = preprocessor.preprocess_face(face_image)
    
    # Predict
    gender_pred, age_pred = model.predict(processed_image, verbose=0)
    
    # Extract values
    gender_prob = float(gender_pred[0][0])
    age = float(age_pred[0][0])
    
    # Clip age to reasonable range
    age = max(0, min(116, age))
    
    # Determine gender
    gender_value = 1 if gender_prob > 0.5 else 0
    gender_label = get_gender_label(gender_value)
    gender_confidence = gender_prob * 100 if gender_value == 1 else (1 - gender_prob) * 100
    
    return age, gender_label, gender_confidence


def process_image(image, model, face_detector, preprocessor):
    """
    Process single image and detect faces
    
    Args:
        image: Input image (BGR)
        model: Trained model
        face_detector: Face detector
        preprocessor: Image preprocessor
        
    Returns:
        Processed image with annotations and predictions list
    """
    # Detect faces
    faces = face_detector.detect_faces(image)
    
    predictions = []
    
    # Process each face
    for (x, y, w, h) in faces:
        # Extract face ROI
        face_roi = preprocessor.extract_face_roi(image, (x, y, w, h), padding=0.2)
        
        # Predict age and gender
        age, gender, confidence = predict_age_gender(model, face_roi, preprocessor)
        
        # Draw predictions
        image = draw_predictions(image, (x, y, w, h), age, gender, confidence)
        
        predictions.append({
            'age': int(age),
            'gender': gender,
            'confidence': confidence
        })
    
    return image, predictions


def main():
    """Main application"""
    
    st.title("Real-Time Age & Gender Detection")
    st.markdown("---")
    
    # Sidebar
    with st.sidebar:
        st.header("Settings")
        
        mode = st.radio(
            "Select Mode:",
            ["Upload Image", "Live Webcam"],
            index=0
        )
        
        st.markdown("---")
        
        st.markdown("### Model Info")
        st.info("""
        **Architecture:** MobileNetV2 Transfer Learning
        
        **Outputs:**
        - Gender Classification
        - Age Regression
        
        **Dataset:** UTKFace
        """)
        
        st.markdown("---")
        
    
    # Load model and detectors
    with st.spinner("Loading model..."):
        model = load_model()
        
    if model is None:
        st.error("Model not found! Please train the model first.")
        st.code("python train.py --dataset path/to/UTKFace", language="bash")
        return
    
    face_detector, preprocessor = initialize_detectors()
    st.success("Model loaded successfully!")
    
    # Mode selection
    if mode == "Upload Image":
        image_upload_mode(model, face_detector, preprocessor)
    else:
        webcam_mode(model, face_detector, preprocessor)


def image_upload_mode(model, face_detector, preprocessor):
    """Image upload mode"""
    
    st.header("Upload Image for Detection")
    
    uploaded_file = st.file_uploader(
        "Choose an image...",
        type=['jpg', 'jpeg', 'png'],
        help="Upload an image containing faces"
    )
    
    if uploaded_file is not None:
        # Read image
        image = Image.open(uploaded_file)
        image_np = np.array(image)
        
        # Convert RGB to BGR for OpenCV
        if len(image_np.shape) == 3 and image_np.shape[2] == 3:
            image_bgr = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
        else:
            image_bgr = image_np
        
        # Create columns
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Original Image")
            st.image(image, use_column_width=True)
        
        # Process image
        with st.spinner("Detecting faces and predicting..."):
            processed_image, predictions = process_image(
                image_bgr.copy(), model, face_detector, preprocessor
            )
        
        # Convert back to RGB for display
        processed_image_rgb = cv2.cvtColor(processed_image, cv2.COLOR_BGR2RGB)
        
        with col2:
            st.subheader("Detection Results")
            st.image(processed_image_rgb, use_column_width=True)
        
        # Display predictions
        if predictions:
            st.success(f"Detected {len(predictions)} face(s)")
            
            # Display each prediction
            cols = st.columns(min(len(predictions), 3))
            for idx, pred in enumerate(predictions):
                with cols[idx % 3]:
                    st.markdown(f"""
                    <div class="metric-card">
                        <h3>Face {idx + 1}</h3>
                        <h2>{pred['gender']}</h2>
                        <p>Confidence: {pred['confidence']:.1f}%</p>
                        <h2>{pred['age']} years</h2>
                    </div>
                    """, unsafe_allow_html=True)
        else:
            st.warning("No faces detected in the image")


def webcam_mode(model, face_detector, preprocessor):
    """Live webcam mode"""
    
    st.header("Live Webcam Detection")
    
    # Control buttons
    col1, col2, col3 = st.columns([1, 1, 2])
    
    with col1:
        start_button = st.button("Start Webcam", key="start")
    
    with col2:
        stop_button = st.button("Stop Webcam", key="stop")
    
    # Initialize session state
    if 'webcam_running' not in st.session_state:
        st.session_state.webcam_running = False
    
    if start_button:
        st.session_state.webcam_running = True
    
    if stop_button:
        st.session_state.webcam_running = False
    
    # Webcam feed
    if st.session_state.webcam_running:
        st.info("Webcam is active. Press 'Stop Webcam' to end.")
        
        # Placeholders
        frame_placeholder = st.empty()
        metrics_placeholder = st.empty()
        
        # Open webcam
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            st.error("Cannot access webcam. Please check your camera.")
            st.session_state.webcam_running = False
            return
        
        # Prediction smoother
        smoother = PredictionSmoother(window_size=5)
        
        frame_count = 0
        start_time = time.time()
        
        try:
            while st.session_state.webcam_running:
                ret, frame = cap.read()
                
                if not ret:
                    st.error("Failed to read from webcam")
                    break
                
                frame_count += 1
                
                # Detect faces
                faces = face_detector.detect_faces(frame)
                
                if len(faces) > 0:
                    # Process first face only for real-time performance
                    x, y, w, h = faces[0]
                    
                    # Extract face ROI
                    face_roi = preprocessor.extract_face_roi(frame, (x, y, w, h), padding=0.2)
                    
                    # Predict
                    age, gender, confidence = predict_age_gender(model, face_roi, preprocessor)
                    
                    # Add to smoother
                    gender_prob = confidence / 100 if gender == "Female" else 1 - (confidence / 100)
                    smoother.add_prediction(age, gender_prob)
                    
                    # Get smoothed prediction
                    smooth_age, smooth_gender_prob = smoother.get_smoothed_prediction()
                    
                    if smooth_age is not None:
                        smooth_gender_value = 1 if smooth_gender_prob > 0.5 else 0
                        smooth_gender = get_gender_label(smooth_gender_value)
                        smooth_confidence = smooth_gender_prob * 100 if smooth_gender_value == 1 else (1 - smooth_gender_prob) * 100
                        
                        # Draw predictions
                        frame = draw_predictions(frame, (x, y, w, h), smooth_age, smooth_gender, smooth_confidence)
                        
                        # Display metrics
                        fps = frame_count / (time.time() - start_time)
                        
                        with metrics_placeholder.container():
                            col1, col2, col3, col4 = st.columns(4)
                            col1.metric("Gender", smooth_gender)
                            col2.metric("Confidence", f"{smooth_confidence:.1f}%")
                            col3.metric("Age", f"{int(smooth_age)} years")
                            col4.metric("FPS", f"{fps:.1f}")
                
                # Display frame
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame_placeholder.image(frame_rgb, channels="RGB", use_column_width=True)
                
                # Small delay for UI responsiveness
                time.sleep(0.03)
                
        finally:
            cap.release()
            st.session_state.webcam_running = False
    
    else:
        st.info("Click 'Start Webcam' to begin live detection")
        
        # Show sample instructions
        st.markdown("""
        ### Instructions:
        1. Click **Start Webcam** to activate your camera
        2. Position your face in front of the camera
        3. The system will detect your face and predict age & gender
        4. Click **Stop Webcam** when done
        
        ### Tips:
        - Ensure good lighting for better accuracy
        - Face the camera directly
        - Stay within frame for continuous detection
        """)


if __name__ == "__main__":
    main()

