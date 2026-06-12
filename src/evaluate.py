import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader
from torchvision import models
from pathlib import Path
from tqdm import tqdm
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
import wandb

from dataset import SerengetiDataset, get_transforms
from config import config

def load_model(checkpoint_path, num_classes):
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)

    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'])
    classes = checkpoint['classes']

    print(f"Loaded model from {checkpoint_path} with classes: {classes}")
    print(f"Checkpoint val_acc: {checkpoint['val_acc']:.2f}")

    return model, classes

def evaluate(model, loader, device):
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in tqdm(loader, desc="Evaluating"):
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            _, predicted = outputs.max(1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    return np.array(all_preds), np.array(all_labels)

def plot_confusion_matrix(preds, labels, classes, save_path):
    cm = confusion_matrix(labels, preds)
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

    plt.figure(figsize=(12, 10))
    sns.heatmap(
        cm_normalized,
        annot=True,
        fmt='.2f',
        xticklabels=classes,
        yticklabels=classes,
        cmap='Blues'
    )
    plt.title('Confusion Matrix (normalized)')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"Confusion matrix saved to {save_path}")

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    wandb.init(
        project=config['wandb_project'],
        name='resnet18-evaluation',
        config=config
    )

    # Load model
    model, classes = load_model('checkpoints/best_model.pth', config['num_classes'])
    model = model.to(device)

    # Test dataloader
    test_dataset = SerengetiDataset(
        manifest_csv=config['test_manifest'],
        transform=get_transforms('val')  # no augmentation for evaluation
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=config['batch_size'],
        shuffle=False,
        num_workers=config['num_workers'],
        pin_memory=True
    )

    print(f"Test samples: {len(test_dataset)}")

    # Evaluate
    preds, labels = evaluate(model, test_loader, device)

    # Overall accuracy
    test_acc = 100. * (preds == labels).sum() / len(labels)
    print(f"\nTest Accuracy: {test_acc:.2f}%")

    # Per class report
    print("\nPer-class metrics:")
    print(classification_report(labels, preds, target_names=classes))

    # Confusion matrix
    plot_confusion_matrix(preds, labels, classes, 'checkpoints/confusion_matrix.png')

    wandb.log({
        'test_acc': test_acc,
        'confusion_matrix': wandb.Image('checkpoints/confusion_matrix.png')
    })

    wandb.finish()

if __name__ == '__main__':
    main()
