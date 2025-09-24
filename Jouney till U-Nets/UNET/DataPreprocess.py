import os
import numpy as np
from PIL import Image
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
import torch


class CityscapeDataset(Dataset):
    def __init__(self, img_root, mask_root, transform_size=(256, 512)):
        self.img_paths = []
        self.mask_paths = []
        self.transform_size = transform_size

        # Only valid labels are 0–18; others mapped to 255 (ignore index)
        self.valid_labels = set(range(34))

        for city in os.listdir(img_root):
            img_dir = os.path.join(img_root, city)
            mask_dir = os.path.join(mask_root, city)

            for filename in os.listdir(img_dir):
                if filename.endswith('_leftImg8bit.png'):
                    img_path = os.path.join(img_dir, filename)
                    mask_name = filename.replace('_leftImg8bit.png', '_gtFine_labelIds.png')
                    mask_path = os.path.join(mask_dir, mask_name)

                    if os.path.exists(mask_path):
                        self.img_paths.append(img_path)
                        self.mask_paths.append(mask_path)

        self.img_transform = T.Compose([
            T.Resize(self.transform_size),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225])  # ImageNet stats
        ])

        self.mask_transform = T.Resize(self.transform_size, interpolation=Image.NEAREST)

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        img = Image.open(self.img_paths[idx]).convert("RGB")
        mask = Image.open(self.mask_paths[idx])

        img = self.img_transform(img)
        mask = self.mask_transform(mask)

        mask_np = np.array(mask, dtype=np.uint8)  # Direct load, no remapping

        mask_tensor = torch.from_numpy(mask_np).long()
        return img, mask_tensor



# 🧪 Test block
if __name__ == "__main__":
    print("--PROCESS STARTED--")
    img_root = "./data/images/leftImg8bit/train/"
    mask_root = "./data/gtFine_trainvaltest/gtFine/train/"

    dataset = CityscapeDataset(img_root, mask_root)
    dataloader = DataLoader(dataset, batch_size=2, shuffle=True)

    print("📦 Total samples in dataset:", len(dataset))

    all_labels = set()
    for _, mask in dataset:
        all_labels.update(torch.unique(mask).tolist())

    print("🔍 All unique labels found:", sorted(all_labels))

    # Check 1 batch
    for img, mask in dataloader:
        print("✅ Batch shapes -> Images:", img.shape, "Masks:", mask.shape)
        print("✅ Labels in this batch:", torch.unique(mask))
        break

    print("--PROCESS ENDED--")
