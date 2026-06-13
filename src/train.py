import torch
import torch.nn as nn
import wandb
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader
from torchvision import models
from pathlib import Path
from tqdm import tqdm

from dataset import SerengetiDataset, get_transforms

def setup_model(num_classes, model_name='resnet18', freeze_backbone=False):
    if model_name == 'resnet18':
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    elif model_name == 'resnet50':
        model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)

    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False

    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model

def setup_dataloaders(config):
    train_dataset = SerengetiDataset(
        manifest_csv=config['train_manifest'],
        transform=get_transforms('train')
    )
    val_dataset = SerengetiDataset(
        manifest_csv=config['val_manifest'],
        transform=get_transforms('val')
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config['batch_size'],
        shuffle=True,
        num_workers=config['num_workers'],
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config['batch_size'],
        shuffle=False,
        num_workers=config['num_workers'],
        pin_memory=True
    )

    return train_loader, val_loader, train_dataset.classes

def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct =0 
    total = 0

    for images, labels in tqdm(loader, desc="Training"):
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

    epoch_loss = running_loss / len(loader)
    epoch_acc = 100. * correct / total

    return epoch_loss, epoch_acc

def val_epoch(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct =0 
    total = 0

    with torch.no_grad():
        for images, labels in tqdm(loader, desc="Validation"):
            images= images.to(device)
            labels= labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

    epoch_loss = running_loss / len(loader)
    epoch_acc = 100. * correct / total
    return epoch_loss, epoch_acc
    
def main(cfg=None):
    if cfg is None:
        from config import config as cfg

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    wandb.init(
        project = cfg['wandb_project'],
        name = cfg['wandb_run_name'],
        config = cfg
    )

    train_loader, val_loader, classes = setup_dataloaders(cfg)
    print(f"Classes: {classes}")
    print(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")

    model = setup_model(
        cfg['num_classes'],
        cfg.get('model_name', 'resnet18'),
        cfg.get('freeze_backbone', False)
    )
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg['learning_rate'], weight_decay=cfg['weight_decay'])

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=cfg['scheduler_patience'], factor=cfg['scheduler_factor'])

    checkpoint_dir = Path(cfg['checkpoint_dir'])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_val_acc =0.0

    for epoch in range(cfg['epochs']):
        print(f"\nEpoch {epoch+1}/{cfg['epochs']}")

        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = val_epoch(model, val_loader, criterion, device)

        scheduler.step(val_loss)

        wandb.log({
            'epoch': epoch + 1,
            'train_loss': train_loss,
            'train_acc': train_acc,
            'val_loss': val_loss,
            'val_acc': val_acc,
            'lr': optimizer.param_groups[0]['lr']
        })

        print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.2f}%")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'classes': classes
            }, checkpoint_dir/'best_model.pth')

            print(f"Saved best model with val_acc: {val_acc:.2f}%")

    wandb.finish()
    print(f"\nTraining complete. Best val acc: {best_val_acc:.2f}%")


if __name__ == '__main__':
    main()