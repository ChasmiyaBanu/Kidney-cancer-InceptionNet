import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, f1_score
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
import time
import json

# Set random seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)

class InceptionClassifier(nn.Module):
    def __init__(self, num_classes=2):
        super(InceptionClassifier, self).__init__()
        # Load pre-trained Inception v3 model
        self.inception = models.inception_v3(pretrained=True, aux_logits=True)

        # Freeze the base model layers
        for param in self.inception.parameters():
            param.requires_grad = False

        # Replace the final fully connected layer
        self.inception.fc = nn.Sequential(
            nn.Linear(2048, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes)
        )

        # Also handle aux_logits if they exist
        if hasattr(self.inception, 'AuxLogits'):
            self.inception.AuxLogits.fc = nn.Sequential(
                nn.Linear(768, 256),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(256, num_classes)
            )

    def forward(self, x):
        return self.inception(x)

def get_data_loaders(data_dir, batch_size=32, validation_split=0.2):
    """
    Create data loaders for training and validation
    """
    # Data transformations
    train_transforms = transforms.Compose([
        transforms.Resize((299, 299)),  # Inception v3 expects 299x299
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    val_transforms = transforms.Compose([
        transforms.Resize((299, 299)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # Load datasets
    full_dataset = datasets.ImageFolder(data_dir)

    # Split dataset
    dataset_size = len(full_dataset)
    val_size = int(validation_split * dataset_size)
    train_size = dataset_size - val_size

    train_dataset, val_dataset = torch.utils.data.random_split(
        full_dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )

    # Apply transforms
    train_dataset.dataset.transform = train_transforms
    val_dataset.dataset.transform = val_transforms

    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    return train_loader, val_loader, full_dataset.classes

def train_epoch(model, train_loader, criterion, optimizer, device):
    """
    Train for one epoch
    """
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad()

        # Forward pass
        outputs = model(inputs)

        # Handle Inception v3's aux_logits
        if isinstance(outputs, tuple):
            outputs, aux_outputs = outputs
            loss1 = criterion(outputs, labels)
            loss2 = criterion(aux_outputs, labels)
            loss = loss1 + 0.4 * loss2  # Weight aux loss
        else:
            loss = criterion(outputs, labels)

        # Backward pass
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

        # Calculate accuracy
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    epoch_loss = running_loss / len(train_loader)
    epoch_acc = correct / total

    return epoch_loss, epoch_acc

def validate_epoch(model, val_loader, criterion, device):
    """
    Validate for one epoch
    """
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs, labels = inputs.to(device), labels.to(device)

            outputs = model(inputs)

            # Handle Inception v3's aux_logits (only use main output for validation)
            if isinstance(outputs, tuple):
                outputs, _ = outputs

            loss = criterion(outputs, labels)
            running_loss += loss.item()

            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    epoch_loss = running_loss / len(val_loader)
    epoch_acc = correct / total

    return epoch_loss, epoch_acc, all_preds, all_labels

def plot_training_history(train_losses, val_losses, train_accs, val_accs, save_path='training_plots.png'):
    """
    Plot training history
    """
    epochs = range(1, len(train_accs) + 1)

    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))

    # Accuracy
    ax1.plot(epochs, train_accs, label='Training Accuracy')
    ax1.plot(epochs, val_accs, label='Validation Accuracy')
    ax1.set_title('Model Accuracy')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy')
    ax1.legend()
    ax1.grid(True)

    # Loss
    ax2.plot(epochs, train_losses, label='Training Loss')
    ax2.plot(epochs, val_losses, label='Validation Loss')
    ax2.set_title('Model Loss')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.legend()
    ax2.grid(True)

    # Placeholder for additional metrics
    ax3.axis('off')
    ax4.axis('off')

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()

def plot_confusion_matrix(y_true, y_pred, class_names, save_path='confusion_matrix.png'):
    """
    Plot confusion matrix
    """
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()

def main():
    # Configuration
    DATA_DIR = '.'
    BATCH_SIZE = 16  # Smaller batch size for memory constraints
    EPOCHS = 5  # Reduced epochs for faster training
    LEARNING_RATE = 0.001
    VALIDATION_SPLIT = 0.2

    print("Starting Simplified InceptionNet Training for Kidney Tumor Detection")
    print("=" * 70)

    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Record start time
    start_time = time.time()

    try:
        # Create data loaders
        print("Creating data loaders...")
        train_loader, val_loader, class_names = get_data_loaders(
            DATA_DIR, BATCH_SIZE, VALIDATION_SPLIT
        )

        print(f"Classes: {class_names}")
        print(f"Training samples: {len(train_loader.dataset)}")
        print(f"Validation samples: {len(val_loader.dataset)}")

        # Build model
        print("Building InceptionV3 model...")
        model = InceptionClassifier(num_classes=len(class_names))
        model = model.to(device)

        # Loss function and optimizer
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

        # Training history
        train_losses = []
        val_losses = []
        train_accs = []
        val_accs = []

        best_val_acc = 0.0

        # Training loop
        print("Starting training...")
        for epoch in range(EPOCHS):
            print(f"\nEpoch {epoch+1}/{EPOCHS}")

            # Train
            train_loss, train_acc = train_epoch(
                model, train_loader, criterion, optimizer, device
            )

            # Validate
            val_loss, val_acc, _, _ = validate_epoch(
                model, val_loader, criterion, device
            )

            # Save history
            train_losses.append(train_loss)
            train_accs.append(train_acc)
            val_losses.append(val_loss)
            val_accs.append(val_acc)

            print(".4f")
            print(".4f")

            # Save best model
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save(model.state_dict(), 'best_inception_model.pth')
                print(f"New best model saved with validation accuracy: {val_acc:.4f}")

        # Record training time
        training_time = time.time() - start_time

        # Final evaluation
        print("Performing final evaluation...")
        final_val_loss, final_val_acc, y_pred, y_true = validate_epoch(
            model, val_loader, criterion, device
        )

        # Calculate F1 score
        f1 = f1_score(y_true, y_pred, average='macro')

        # Plot training history
        print("Generating training plots...")
        plot_training_history(train_losses, val_losses, train_accs, val_accs)

        # Plot confusion matrix
        plot_confusion_matrix(y_true, y_pred, class_names)

        # Generate classification report
        report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True)

        # Create comprehensive summary
        summary = {
            'model_info': {
                'model_type': 'InceptionV3',
                'framework': 'PyTorch',
                'input_shape': '(3, 299, 299)',
                'num_classes': len(class_names),
                'classes': class_names
            },
            'dataset_info': {
                'total_images': len(train_loader.dataset) + len(val_loader.dataset),
                'training_images': len(train_loader.dataset),
                'validation_images': len(val_loader.dataset),
                'batch_size': BATCH_SIZE,
                'validation_split': VALIDATION_SPLIT
            },
            'training_config': {
                'epochs': EPOCHS,
                'learning_rate': LEARNING_RATE,
                'optimizer': 'Adam',
                'loss_function': 'CrossEntropyLoss',
                'device': str(device)
            },
            'training_metrics': {
                'final_training_accuracy': float(train_accs[-1]),
                'final_training_loss': float(train_losses[-1]),
                'final_validation_accuracy': float(val_accs[-1]),
                'final_validation_loss': float(val_losses[-1]),
                'best_validation_accuracy': float(max(val_accs))
            },
            'evaluation_metrics': {
                'validation_accuracy': float(final_val_acc),
                'validation_f1_score': float(f1)
            },
            'performance': {
                'total_training_time_seconds': float(training_time),
                'total_training_time_minutes': float(training_time / 60),
                'average_time_per_epoch': float(training_time / EPOCHS)
            },
            'classification_report': report
        }

        # Save summary to JSON file
        with open('training_summary.json', 'w') as f:
            json.dump(summary, f, indent=4)

        # Create human-readable summary text
        summary_text = f"""
# Kidney Tumor Detection - InceptionNet Training Summary (PyTorch)

## Model Information
- **Model Type**: InceptionV3 (Transfer Learning)
- **Framework**: PyTorch
- **Input Shape**: 3x299x299
- **Classes**: {', '.join(class_names)}
- **Task**: Binary Classification

## Dataset Information
- **Total Images**: {summary['dataset_info']['total_images']}
- **Training Images**: {summary['dataset_info']['training_images']}
- **Validation Images**: {summary['dataset_info']['validation_images']}
- **Batch Size**: {BATCH_SIZE}
- **Validation Split**: {VALIDATION_SPLIT}

## Training Configuration
- **Epochs Trained**: {summary['training_config']['epochs']}
- **Learning Rate**: {LEARNING_RATE}
- **Optimizer**: Adam
- **Loss Function**: CrossEntropyLoss
- **Device**: {device}

## Training Metrics
- **Final Training Accuracy**: {summary['training_metrics']['final_training_accuracy']:.4f}
- **Final Training Loss**: {summary['training_metrics']['final_training_loss']:.4f}
- **Final Validation Accuracy**: {summary['training_metrics']['final_validation_accuracy']:.4f}
- **Final Validation Loss**: {summary['training_metrics']['final_validation_loss']:.4f}
- **Best Validation Accuracy**: {summary['training_metrics']['best_validation_accuracy']:.4f}

## Evaluation Metrics
- **Validation Accuracy**: {summary['evaluation_metrics']['validation_accuracy']:.4f}
- **Validation F1 Score**: {summary['evaluation_metrics']['validation_f1_score']:.4f}

## Performance
- **Total Training Time**: {summary['performance']['total_training_time_minutes']:.2f} minutes
- **Average Time per Epoch**: {summary['performance']['average_time_per_epoch']:.2f} seconds

## Classification Report
### Normal Class
- **Precision**: {report['kidney_normal']['precision']:.4f}
- **Recall**: {report['kidney_normal']['recall']:.4f}
- **F1-Score**: {report['kidney_normal']['f1-score']:.4f}
- **Support**: {report['kidney_normal']['support']}

### Tumor Class
- **Precision**: {report['kidney_tumor']['precision']:.4f}
- **Recall**: {report['kidney_tumor']['recall']:.4f}
- **F1-Score**: {report['kidney_tumor']['f1-score']:.4f}
- **Support**: {report['kidney_tumor']['support']}

### Overall
- **Accuracy**: {report['accuracy']:.4f}
- **Macro Avg F1**: {report['macro avg']['f1-score']:.4f}
- **Weighted Avg F1**: {report['weighted avg']['f1-score']:.4f}

## Files Generated
- `best_inception_model.pth`: Best model weights (PyTorch)
- `training_plots.png`: Training history plots
- `confusion_matrix.png`: Confusion matrix visualization
- `training_summary.json`: Detailed metrics in JSON format
"""

        # Save summary text
        with open('training_summary.txt', 'w') as f:
            f.write(summary_text)

        print("\n" + "="*70)
        print("TRAINING COMPLETED SUCCESSFULLY!")
        print("="*70)
        print(f"Total training time: {training_time/60:.2f} minutes")
        print(f"Best validation accuracy: {max(val_accs):.4f}")
        print(f"F1 Score: {f1:.4f}")
        print("\nGenerated files:")
        print("- training_summary.txt (human-readable summary)")
        print("- training_summary.json (detailed metrics)")
        print("- training_plots.png (accuracy/loss graphs)")
        print("- confusion_matrix.png (confusion matrix)")
        print("- best_inception_model.pth (trained model)")

    except Exception as e:
        print(f"Error during training: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()