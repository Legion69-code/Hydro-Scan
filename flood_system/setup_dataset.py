import shutil
import os
from pathlib import Path

# CHANGE THIS to your actual extracted folder path
extract_folder = r'C:\Users\Shreyan\Downloads\archive'

img_dir  = Path('data/processed/sentinel1/tiles')
mask_dir = Path('data/masks')
img_dir.mkdir(parents=True, exist_ok=True)
mask_dir.mkdir(parents=True, exist_ok=True)

count = 0
for root, dirs, files in os.walk(extract_folder):
    for f in files:
        if f.endswith('.tif'):
            full_path = Path(root) / f

            # Labels/masks go to mask folder, images go to tiles folder
            if 'Label' in f or 'label' in f or 'mask' in f or 'QC' in f:
                new_name = f.replace('LabelHand', 'S1Hand').replace('Label', '')
                dest = mask_dir / new_name
                shutil.copy(full_path, dest)
            else:
                shutil.copy(full_path, img_dir / f)

            count += 1
            print(f'Copied {count}: {f}', end='\r')

print(f'\nDone! Copied {count} files.')
print(f'Images: {len(list(img_dir.glob("*.tif")))}')
print(f'Masks:  {len(list(mask_dir.glob("*.tif")))}')
