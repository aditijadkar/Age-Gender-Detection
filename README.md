# 👤 Real-Time Age and Gender Detection

A deep learning-based web application for **real-time age and gender prediction** from facial images and webcam streams using **TensorFlow, MobileNetV2, OpenCV, and Streamlit**.

<p align="center">
  <img src="architecture.png" width="750">
</p>

---

## 📌 Overview

This project uses **Transfer Learning** with **MobileNetV2** to simultaneously predict:

- 👨 Gender Classification
- 🎂 Age Regression

The application provides an intuitive **Streamlit interface** where users can:

- Upload an image
- Detect multiple faces
- Predict age and gender
- Perform real-time webcam detection

The model is trained using the **UTKFace dataset**, containing over **23,000 facial images** with age and gender labels.

---

## ✨ Features

- Transfer Learning using MobileNetV2
- Multi-output Deep Learning Model
- Image Upload Prediction
- Live Webcam Prediction
- Multiple Face Detection
- Real-Time Inference
- Prediction Smoothing for Stable Webcam Output
- Interactive Streamlit Interface

---

## 🏗 Model Architecture

<p align="center">
  <img src="architecture.png" width="800">
</p>

### Network

```
Input Image (128×128×3)
        │
        ▼
MobileNetV2 (ImageNet)
        │
Global Average Pooling
        │
Dense(256)
Batch Normalization
Dropout
        │
Dense(128)
Batch Normalization
Dropout
        │
 ┌───────────────┬───────────────┐
 ▼                               ▼
Gender Head                 Age Head
Binary Classification       Regression
Sigmoid                     Linear
```

---

## 📂 Project Structure

```
project/
│
├── app.py
├── train.py
├── model.py
├── utils.py
├── requirements.txt
├── architecture.png
├── training_history.png
│
├── saved_model/
│      └── best_model.h5
│
├── .streamlit/
│
└── UTKFace/
```

---

## 🧠 Technologies Used

- Python
- TensorFlow / Keras
- MobileNetV2
- OpenCV
- Streamlit
- NumPy
- Pillow
- Matplotlib
- Scikit-learn

---

# 📊 Dataset

Dataset used:

**UTKFace Dataset**

- 23,708 images
- Age labels
- Gender labels
- Multiple ethnicities

Filename format

```
age_gender_race_date.jpg
```

Example

```
25_1_0_20170116174525125.jpg
```

Download:

https://susanqq.github.io/UTKFace/

Place the extracted dataset inside

```
UTKFace/
```

---

# ⚙ Installation

Clone the repository

```bash
git clone https://github.com/<YOUR_USERNAME>/<REPOSITORY_NAME>.git

cd <REPOSITORY_NAME>
```

Create virtual environment

```bash
python -m venv dl_env
```

Activate virtual environment

### Windows

```bash
dl_env\Scripts\activate
```

Upgrade pip

```bash
pip install --upgrade pip
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

# 🚀 Training the Model

If the model has **not been trained**, run

```bash
python train.py --dataset UTKFace --epochs 100
```

The trained model will be saved as

```
saved_model/
    best_model.h5
```

---

# ▶ Running the Application

After training

```bash
streamlit run app.py
```

The application will open at

```
http://localhost:8501
```

---

# 💻 Execution Steps

## First Time Setup

```bash
cd C:\Users\jadka\Downloads\dlproj1\proj

python -m venv dl_env

dl_env\Scripts\activate

pip install --upgrade pip

pip install -r requirements.txt

python train.py --dataset UTKFace --epochs 100

streamlit run app.py
```

---

## When Model is Already Trained

```bash
cd C:\Users\jadka\Downloads\dlproj1\proj

dl_env\Scripts\activate

streamlit run app.py
```

---

# 📈 Training Performance

<p align="center">
  <img src="training_history.png" width="850">
</p>

The training history shows

- Training Loss
- Validation Loss
- Gender Accuracy
- Age Mean Absolute Error

---

# 📊 Expected Performance

| Metric | Value |
|---------|-------|
| Gender Accuracy | 85–92% |
| Age MAE | 5–8 Years |
| Model Size | ~15 MB |
| Webcam FPS | 10–15 FPS |

---

# 🔄 Workflow

```
UTKFace Dataset
        │
        ▼
Data Preprocessing
        │
        ▼
Data Augmentation
        │
        ▼
MobileNetV2
        │
        ▼
Training
        │
        ▼
Save Best Model
        │
        ▼
Streamlit Application
        │
        ▼
Image Upload / Webcam
        │
        ▼
Age & Gender Prediction
```

---

# 📌 Future Improvements

- EfficientNet Backbone
- Vision Transformer
- Emotion Detection
- Video Upload Support
- Batch Image Prediction
- ONNX Export
- TensorRT Optimization

---

# 📚 References

- MobileNetV2 Paper
  https://arxiv.org/abs/1801.04381

- UTKFace Dataset
  https://susanqq.github.io/UTKFace/

- TensorFlow
  https://www.tensorflow.org/

- Streamlit
  https://streamlit.io/

- OpenCV
  https://opencv.org/

---

# 📄 License

This project is developed for educational and research purposes.

---

## 👩‍💻 Author
**Aditi Jadkar**
International Institute of Information Technology (I²IT), Pune
