"""
Training script for Age and Gender Detection Model
Loads UTKFace dataset, trains model with proper validation
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow import keras
import cv2
from pathlib import Path

from model import build_age_gender_model, compile_model, get_callbacks, print_model_summary
from utils import parse_utkface_filename


class UTKFaceDataLoader:
    """Load and preprocess UTKFace dataset"""
    
    def __init__(self, dataset_path, img_size=(128, 128)):
        """
        Initialize data loader
        Args:
            dataset_path: Path to UTKFace dataset folder
            img_size: Target image size
        """
        self.dataset_path = dataset_path
        self.img_size = img_size
        self.images = []
        self.ages = []
        self.genders = []
        
    def load_dataset(self, max_samples=None):
        """
        Load dataset from folder
        Args:
            max_samples: Maximum number of samples to load (None for all)
        Returns:
            Tuple of (images, ages, genders)
        """
        print(f"\nLoading UTKFace dataset from: {self.dataset_path}")
        print("="*70)
        
        if not os.path.exists(self.dataset_path):
            raise FileNotFoundError(f"Dataset path not found: {self.dataset_path}")
        
        # Get all image files
        image_files = [f for f in os.listdir(self.dataset_path) 
                      if f.endswith(('.jpg', '.jpeg', '.png'))]
        
        if max_samples:
            image_files = image_files[:max_samples]
        
        print(f"Found {len(image_files)} images")
        
        loaded_count = 0
        skipped_count = 0
        
        for idx, filename in enumerate(image_files):
            # Parse age and gender from filename
            age, gender = parse_utkface_filename(filename)
            
            if age is None or gender is None:
                skipped_count += 1
                continue
            
            # Load and preprocess image
            img_path = os.path.join(self.dataset_path, filename)
            try:
                img = cv2.imread(img_path)
                if img is None:
                    skipped_count += 1
                    continue
                
                # Resize image
                img = cv2.resize(img, self.img_size)
                
                # Convert BGR to RGB
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                
                # Normalize to [0, 1]
                img = img.astype(np.float32) / 255.0
                
                self.images.append(img)
                self.ages.append(age)
                self.genders.append(gender)
                loaded_count += 1
                
                # Progress indicator
                if (idx + 1) % 1000 == 0:
                    print(f"Processed {idx + 1}/{len(image_files)} images...")
                    
            except Exception as e:
                print(f"Error loading {filename}: {e}")
                skipped_count += 1
                continue
        
        print(f"\n✓ Successfully loaded {loaded_count} images")
        print(f"✗ Skipped {skipped_count} images")
        print("="*70)
        
        # Convert to numpy arrays
        self.images = np.array(self.images)
        self.ages = np.array(self.ages, dtype=np.float32)
        self.genders = np.array(self.genders, dtype=np.float32)
        
        return self.images, self.ages, self.genders
    
    def get_dataset_statistics(self):
        """Print dataset statistics"""
        print("\nDATASET STATISTICS")
        print("="*70)
        print(f"Total samples: {len(self.images)}")
        print(f"Image shape: {self.images[0].shape}")
        print(f"\nAge statistics:")
        print(f"  Min age: {self.ages.min():.0f}")
        print(f"  Max age: {self.ages.max():.0f}")
        print(f"  Mean age: {self.ages.mean():.1f}")
        print(f"  Std age: {self.ages.std():.1f}")
        print(f"\nGender distribution:")
        male_count = np.sum(self.genders == 0)
        female_count = np.sum(self.genders == 1)
        print(f"  Male (0): {male_count} ({male_count/len(self.genders)*100:.1f}%)")
        print(f"  Female (1): {female_count} ({female_count/len(self.genders)*100:.1f}%)")
        print("="*70 + "\n")


def create_data_augmentation():
    """Create data augmentation pipeline"""
    return keras.Sequential([
        keras.layers.RandomFlip("horizontal"),
        keras.layers.RandomRotation(0.1),
        keras.layers.RandomZoom(0.1),
        keras.layers.RandomContrast(0.1),
    ], name='data_augmentation')


def create_tf_dataset(images, ages, genders, batch_size=32, augment=False):
    """
    Create TensorFlow dataset with proper batching
    
    Args:
        images: Image array
        ages: Age labels
        genders: Gender labels
        batch_size: Batch size
        augment: Whether to apply data augmentation
        
    Returns:
        TensorFlow dataset
    """
    # Create dataset
    dataset = tf.data.Dataset.from_tensor_slices((
        images,
        {'gender_output': genders, 'age_output': ages}
    ))
    
    # Shuffle if augmenting (training set)
    if augment:
        dataset = dataset.shuffle(buffer_size=1000)
        
        # Apply augmentation
        augmentation = create_data_augmentation()
        dataset = dataset.map(
            lambda x, y: (augmentation(x, training=True), y),
            num_parallel_calls=tf.data.AUTOTUNE
        )
    
    # Batch and prefetch
    dataset = dataset.batch(batch_size)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)
    
    return dataset


def plot_training_history(history, save_path='training_history.png'):
    """
    Plot training history
    
    Args:
        history: Training history object
        save_path: Path to save plot
    """
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle('Training History', fontsize=16, fontweight='bold')
    
    # Total loss
    axes[0, 0].plot(history.history['loss'], label='Train Loss', linewidth=2)
    axes[0, 0].plot(history.history['val_loss'], label='Val Loss', linewidth=2)
    axes[0, 0].set_title('Total Loss')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Gender accuracy
    axes[0, 1].plot(history.history['gender_output_accuracy'], label='Train Accuracy', linewidth=2)
    axes[0, 1].plot(history.history['val_gender_output_accuracy'], label='Val Accuracy', linewidth=2)
    axes[0, 1].set_title('Gender Classification Accuracy')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Accuracy')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Age MAE
    axes[0, 2].plot(history.history['age_output_mae'], label='Train MAE', linewidth=2)
    axes[0, 2].plot(history.history['val_age_output_mae'], label='Val MAE', linewidth=2)
    axes[0, 2].set_title('Age Prediction MAE')
    axes[0, 2].set_xlabel('Epoch')
    axes[0, 2].set_ylabel('MAE (years)')
    axes[0, 2].legend()
    axes[0, 2].grid(True, alpha=0.3)
    
    # Gender loss
    axes[1, 0].plot(history.history['gender_output_loss'], label='Train Loss', linewidth=2)
    axes[1, 0].plot(history.history['val_gender_output_loss'], label='Val Loss', linewidth=2)
    axes[1, 0].set_title('Gender Loss')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Loss')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # Age loss
    axes[1, 1].plot(history.history['age_output_loss'], label='Train Loss', linewidth=2)
    axes[1, 1].plot(history.history['val_age_output_loss'], label='Val Loss', linewidth=2)
    axes[1, 1].set_title('Age Loss')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Loss')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    # Learning rate
    if 'lr' in history.history:
        axes[1, 2].plot(history.history['lr'], linewidth=2, color='red')
        axes[1, 2].set_title('Learning Rate')
        axes[1, 2].set_xlabel('Epoch')
        axes[1, 2].set_ylabel('Learning Rate')
        axes[1, 2].set_yscale('log')
        axes[1, 2].grid(True, alpha=0.3)
    else:
        axes[1, 2].text(0.5, 0.5, 'Learning Rate\nNot Logged', 
                       ha='center', va='center', fontsize=12)
        axes[1, 2].axis('off')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\n✓ Training history plot saved to: {save_path}")
    plt.close()


def train_model(dataset_path, epochs=50, batch_size=32, learning_rate=0.001):
    """
    Main training function
    
    Args:
        dataset_path: Path to UTKFace dataset
        epochs: Number of training epochs
        batch_size: Batch size
        learning_rate: Initial learning rate
    """
    print("\n" + "="*70)
    print("AGE AND GENDER DETECTION - MODEL TRAINING")
    print("="*70)
    
    # Load dataset
    loader = UTKFaceDataLoader(dataset_path, img_size=(128, 128))
    images, ages, genders = loader.load_dataset()
    loader.get_dataset_statistics()
    
    # Split dataset: 70% train, 15% validation, 15% test
    X_train, X_temp, y_age_train, y_age_temp, y_gender_train, y_gender_temp = train_test_split(
        images, ages, genders, test_size=0.3, random_state=42, stratify=genders
    )
    
    X_val, X_test, y_age_val, y_age_test, y_gender_val, y_gender_test = train_test_split(
        X_temp, y_age_temp, y_gender_temp, test_size=0.5, random_state=42, stratify=y_gender_temp
    )
    
    print(f"Training samples: {len(X_train)}")
    print(f"Validation samples: {len(X_val)}")
    print(f"Test samples: {len(X_test)}\n")
    
    # Create TensorFlow datasets
    train_dataset = create_tf_dataset(X_train, y_age_train, y_gender_train, 
                                     batch_size=batch_size, augment=True)
    val_dataset = create_tf_dataset(X_val, y_age_val, y_gender_val, 
                                   batch_size=batch_size, augment=False)
    test_dataset = create_tf_dataset(X_test, y_age_test, y_gender_test, 
                                    batch_size=batch_size, augment=False)
    
    # Build and compile model
    print("Building model...")
    model = build_age_gender_model(input_shape=(128, 128, 3))
    model = compile_model(model, learning_rate=learning_rate)
    print_model_summary(model)
    
    # Get callbacks
    callbacks = get_callbacks(model_save_path='saved_model/best_model.h5')
    
    # Train model
    print("\nStarting training...")
    print("="*70)
    history = model.fit(
        train_dataset,
        validation_data=val_dataset,
        epochs=epochs,
        callbacks=callbacks,
        verbose=1
    )
    
    print("\n" + "="*70)
    print("Training completed!")
    print("="*70)
    
    # Evaluate on test set
    print("\nEvaluating on test set...")
    test_results = model.evaluate(test_dataset, verbose=1)
    
    print("\n" + "="*70)
    print("TEST SET RESULTS")
    print("="*70)
    for name, value in zip(model.metrics_names, test_results):
        print(f"{name}: {value:.4f}")
    print("="*70)
    
    # Plot training history
    plot_training_history(history)
    
    print("\n✓ Model saved to: saved_model/best_model.h5")
    print("✓ Training complete!")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Train Age and Gender Detection Model')
    parser.add_argument('--dataset', type=str, required=True,
                       help='Path to UTKFace dataset folder')
    parser.add_argument('--epochs', type=int, default=50,
                       help='Number of training epochs (default: 50)')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size (default: 32)')
    parser.add_argument('--lr', type=float, default=0.001,
                       help='Learning rate (default: 0.001)')
    
    args = parser.parse_args()
    
    # Train model
    train_model(
        dataset_path=args.dataset,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr
    )
