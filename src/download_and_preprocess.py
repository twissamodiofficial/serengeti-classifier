import cv2
import argparse
import numpy as np
import pandas as pd
import requests
from pathlib import Path
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed

BASE_URL = "https://storage.googleapis.com/public-datasets-lila/snapshotserengeti-unzipped/"

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', type=str, required=True)
    parser.add_argument('--out_dir', type=str, required=True)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--blur_threshold', type=float, default=100.0)
    return parser.parse_args()

def is_blurry(img, threshold):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    score = cv2.Laplacian(gray, cv2.CV_64F).var()
    return score < threshold, score

def crop_timestamp(img, crop_ratio=0.9):
    h = img.shape[0]
    return img[:int(h * crop_ratio), :, :]

def apply_clahe(img, is_night, clip_limit=2.0, tile_grid=(8, 8)):
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l_enhanced = clahe.apply(l)
    if is_night:
        a = np.full_like(a, 128)
        b = np.full_like(b, 128)
    enhanced = cv2.merge([l_enhanced, a, b])
    return cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)

def process_row(row, out_dir, blur_threshold):
    url = BASE_URL + row['image_path_rel']

    out_filename = row['capture_id'].replace('#', '_') + '.jpg'
    out_path = Path(out_dir) / row['question__species'] / out_filename

    if out_path.exists():
        return 'skipped', None

    try:
        response = requests.get(url, timeout=30)
        if response.status_code != 200:
            return 'failed', url

        # Decode bytes directly — never touch disk for raw image
        img_array = np.frombuffer(response.content, np.uint8)
        img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)

        if img is None:
            return 'failed', url

        # Blur check
        blurry, blur_score = is_blurry(img, blur_threshold)
        if blurry:
            return 'dropped', None

        # Preprocess
        img = crop_timestamp(img)
        img = apply_clahe(img, is_night=row['is_night'])

        # Resize to 224x224 for ResNet
        img = cv2.resize(img, (224, 224), interpolation=cv2.INTER_LINEAR)

        # Save
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), img,
                    [cv2.IMWRITE_JPEG_QUALITY, 95])

        return 'success', {
            'capture_id': row['capture_id'],
            'question__species': row['question__species'],
            'image_path_clean': str(out_path),
            'blur_score': blur_score,
            'is_night': row['is_night']
        }

    except Exception as e:
        return 'error', str(e)

def main():
    args = parse_args()

    manifest = pd.read_csv(args.manifest)

    # Add is_night column
    manifest['hour'] = pd.to_datetime(
        manifest['capture_time_local'],
        format='%H:%M:%S'
    ).dt.hour
    manifest['is_night'] = (manifest['hour'] < 6) | (manifest['hour'] >= 19)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = [row for _, row in manifest.iterrows()]
    results = []
    success, failed, dropped, skipped = 0, 0, 0, 0

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(process_row, row, out_dir, args.blur_threshold): row
                   for row in rows}

        for future in tqdm(as_completed(futures), total=len(futures)):
            status, data = future.result()
            if status == 'success':
                success += 1
                results.append(data)
            elif status == 'skipped':
                skipped += 1
            elif status == 'dropped':
                dropped += 1
            else:
                failed += 1

    # Save clean manifest
    clean_manifest = pd.DataFrame(results)
    clean_manifest.to_csv(Path(args.out_dir) / 'dataset_manifest_clean.csv', index=False)

    print(f"\nDone.")
    print(f"Success : {success}")
    print(f"Skipped : {skipped}")
    print(f"Dropped : {dropped}")
    print(f"Failed  : {failed}")

if __name__ == '__main__':
    main()