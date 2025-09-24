import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import pandas as pd
import os
from glob import glob
import pandas as pd
# ... other imports

class ImageCaptionDataset(Dataset):
    def __init__(self, root_dir, captions_file, tokenizer, image_transform):
        self.root_dir = root_dir
        self.tokenizer = tokenizer
        self.image_transform = image_transform
        
        # Load the CSV file
        self.captions_df = pd.read_csv(captions_file)
        
        # We don't need to search for files with glob anymore,
        # as all the file paths are now in the CSV.
        
    def __len__(self):
        return len(self.captions_df)

    def __getitem__(self, idx):
        # --- 1. Get the relative path and caption from the dataframe ---
        # CHANGED: Use the correct column names 'image_file' and 'prompt'
        relative_img_path = self.captions_df.iloc[idx]['image_file']
        caption = self.captions_df.iloc[idx]['prompt']
        
        # --- 2. Create the full, absolute path to the image ---
        # We join the root directory with the relative path from the CSV
        full_img_path = os.path.join(self.root_dir, relative_img_path)
        
        # --- 3. Load Image and Apply Transformations ---
        try:
            image = Image.open(full_img_path).convert("RGB")
            image_tensor = self.image_transform(image)
        except Exception as e:
            print(f"Error loading image {full_img_path}: {e}")
            # Handle cases where an image might be missing or corrupt
            return None # We can filter these out in the dataloader

        # --- 4. Tokenize the Caption ---
        tokenized_caption = self.tokenizer(
            caption,
            padding="max_length",
            max_length=self.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt"
        ).input_ids.squeeze(0)

        return image_tensor, tokenized_caption