import os
import requests
import pandas as pd
from pathlib import Path

manifest = pd.read_csv("data/dataset_manifest.csv")

BASE_URL = "https://storage.googleapis.com/public-datasets-lila/snapshotserengeti-unzipped/"
SAVE_DIR = Path("data/sample_images")
SAVE_DIR.mkdir(parents=True, exist_ok=True)

# Sample 10 images per class = 110 images total
sample = manifest.groupby('question__species').sample(n=10, random_state=42)

print(f"Downloading {len(sample)} images...")

for _, row in sample.iterrows():
    url = BASE_URL + row['image_path_rel']
    # Flatten the path - save as species_captureID.jpg
    filename = f"{row['question__species']}_{row['capture_id'].replace('#', '_')}.JPG"
    save_path = SAVE_DIR / filename
    
    if save_path.exists():
        continue
        
    response = requests.get(url, timeout=10)
    if response.status_code == 200:
        with open(save_path, 'wb') as f:
            f.write(response.content)
        print(f"✓ {filename}")
    else:
        print(f"✗ Failed: {url}")

print("Done.")