import cv2
import torch
import numpy as np
import pandas as pd
from pathlib import Path
from torch.utils.data import Dataset
from torchvision import transforms

class SerengetiDataset(Dataset):

    def __init__(self, manifest_csv, transform=None):
        self.manifest = pd.read_csv(manifest_csv)
        self.transform = transform

        self.classes = sorted(self.manifest['question__species'].unique())
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}

    def __len__(self):
        return len(self.manifest)
    
    def __getitem__(self, idx):
        row = self.manifest.iloc[idx]

        img = cv2.imread(str(row['image_path_clean']))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        label = self.class_to_idx[row['question__species']]

        if self.transform:
            img = self.transform(img)

        return img, label
    
def get_transforms(split):
    imagenet_mean = [0.485, 0.456, 0.406]
    imagenet_std = [0.229, 0.224, 0.225]

    if split == 'train':
        return transforms.Compose([
            transforms.ToPILImage(),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.3, contrast=0.3),
            transforms.RandomRotation(degrees=15),
            transforms.ToTensor(),
            transforms.Normalize(mean=imagenet_mean, std=imagenet_std)
        ])
    else:
        return transforms.Compose([
            transforms.ToPILImage(),
            transforms.ToTensor(),
            transforms.Normalize(mean=imagenet_mean, std=imagenet_std)
        ])