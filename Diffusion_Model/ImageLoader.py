import os
import cv2
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

class FlowerDataset(Dataset):
    def __init__(self, root_dir, img_size=64, transform=None):
        self.root_dir = root_dir
        self.img_size = img_size
        self.transform = transform

        # collect all image paths
        self.samples = []
        folders = sorted(os.listdir(root_dir))
        for folder in folders:
            folder_path = os.path.join(root_dir, folder)
            for img_name in os.listdir(folder_path):
                img_path = os.path.join(folder_path, img_name)
                self.samples.append(img_path)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path = self.samples[idx]

        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (self.img_size, self.img_size))

        if self.transform:
            img = self.transform(img)
        else:
            img = torch.tensor(img, dtype=torch.float32).permute(2, 0, 1) / 255.0

        return img

if __name__ == "__main__":
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),  # (C,H,W), normalized [0,1]
    ])

    dataset = FlowerDataset(root_dir="./flower_data/train", img_size=64, transform=transform)
    dataloader = DataLoader(dataset, batch_size=32, shuffle=True)

    images = next(iter(dataloader))
    print(f"Batch shape: {images.shape}")  # should be (32, 3, 64, 64)
