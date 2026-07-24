"""
Model Architecture for Age and Gender Detection
Uses MobileNetV2 transfer learning with multi-output heads
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import MobileNetV2


def build_age_gender_model(input_shape=(128, 128, 3), trainable_backbone=False):
    """
    Build multi-output model for age and gender prediction
    
    Args:
        input_shape: Input image shape (height, width, channels)
        trainable_backbone: Whether to fine-tune the backbone
        
    Returns:
        Compiled Keras model with two outputs (gender, age)
    """
    
    # Input layer
    inputs = layers.Input(shape=input_shape, name='input_image')
    
    # Preprocessing for MobileNetV2
    x = layers.Rescaling(1./127.5, offset=-1)(inputs)
    
    # Load pre-trained MobileNetV2 as backbone (without top classification layer)
    backbone = MobileNetV2(
        include_top=False,
        weights='imagenet',
        input_shape=input_shape,
        pooling='avg'  # Global average pooling
    )
    
    # Freeze backbone initially for stable training
    backbone.trainable = trainable_backbone
    
    # Extract features from backbone
    features = backbone(x, training=False)
    
    # Shared dense layers
    x = layers.Dense(256, activation='relu', name='shared_dense_1')(features)
    x = layers.BatchNormalization(name='shared_bn_1')(x)
    x = layers.Dropout(0.5, name='shared_dropout_1')(x)
    
    x = layers.Dense(128, activation='relu', name='shared_dense_2')(x)
    x = layers.BatchNormalization(name='shared_bn_2')(x)
    x = layers.Dropout(0.4, name='shared_dropout_2')(x)
    
    # Gender classification head (binary: 0=Male, 1=Female)
    gender_branch = layers.Dense(64, activation='relu', name='gender_dense')(x)
    gender_branch = layers.Dropout(0.3, name='gender_dropout')(gender_branch)
    gender_output = layers.Dense(1, activation='sigmoid', name='gender_output')(gender_branch)
    
    # Age regression head (continuous value)
    age_branch = layers.Dense(64, activation='relu', name='age_dense')(x)
    age_branch = layers.Dropout(0.3, name='age_dropout')(age_branch)
    age_output = layers.Dense(1, activation='linear', name='age_output')(age_branch)
    
    # Create model
    model = Model(
        inputs=inputs,
        outputs=[gender_output, age_output],
        name='age_gender_detector'
    )
    
    return model


def compile_model(model, learning_rate=0.001):
    """
    Compile the model with appropriate losses and metrics
    
    Args:
        model: Keras model to compile
        learning_rate: Initial learning rate
        
    Returns:
        Compiled model
    """
    
    # Define optimizer
    optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
    
    # Define losses for each output
    losses = {
        'gender_output': 'binary_crossentropy',  # Binary classification
        'age_output': 'mae'  # Mean Absolute Error for regression
    }
    
    # Define loss weights (can be adjusted based on importance)
    loss_weights = {
        'gender_output': 1.0,
        'age_output': 0.1  # Lower weight to balance with gender loss scale
    }
    
    # Define metrics for each output
    metrics = {
        'gender_output': ['accuracy', keras.metrics.Precision(), keras.metrics.Recall()],
        'age_output': ['mae', 'mse']
    }
    
    # Compile model
    model.compile(
        optimizer=optimizer,
        loss=losses,
        loss_weights=loss_weights,
        metrics=metrics
    )
    
    return model


def get_callbacks(model_save_path='saved_model/best_model.h5'):
    """
    Get training callbacks for model optimization
    
    Args:
        model_save_path: Path to save best model
        
    Returns:
        List of callbacks
    """
    
    callbacks = [
        # Save best model based on validation loss
        keras.callbacks.ModelCheckpoint(
            filepath=model_save_path,
            monitor='val_loss',
            save_best_only=True,
            save_weights_only=False,
            mode='min',
            verbose=1
        ),
        
        # Early stopping to prevent overfitting
        keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=15,
            restore_best_weights=True,
            verbose=1
        ),
        
        # Reduce learning rate when validation loss plateaus
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=1
        ),
        
        # TensorBoard logging (optional)
        keras.callbacks.TensorBoard(
            log_dir='logs',
            histogram_freq=0,
            write_graph=False
        )
    ]
    
    return callbacks


def print_model_summary(model):
    """Print model architecture summary"""
    print("\n" + "="*70)
    print("MODEL ARCHITECTURE SUMMARY")
    print("="*70)
    model.summary()
    print("="*70 + "\n")
    
    # Count trainable parameters
    trainable_params = sum([tf.size(w).numpy() for w in model.trainable_weights])
    non_trainable_params = sum([tf.size(w).numpy() for w in model.non_trainable_weights])
    
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Non-trainable parameters: {non_trainable_params:,}")
    print(f"Total parameters: {trainable_params + non_trainable_params:,}\n")


if __name__ == "__main__":
    # Test model creation
    print("Building Age and Gender Detection Model...")
    model = build_age_gender_model(input_shape=(128, 128, 3))
    model = compile_model(model)
    print_model_summary(model)
    print("✓ Model built successfully!")
