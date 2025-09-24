
import torch
from torch.utils.data import Dataset, DataLoader
import cv2
import glob

class ShoeDataset(Dataset):
  def __init__(self,label_dict, img_size=(130,100),transform=None):
    self.samples = []
    self.labels = []
    self.img_size = img_size
    self.transform = transform
    
    for class_name, label in label_dict.items():
      files = glob.glob(f'./Shoe vs Sandal vs Boot Dataset/{class_name}/*.jpg')
      for file in files:
        self.samples.append(file)
        self.labels.append(label)

  def __len__(self):
    return len(self.samples)
  
  def __getitem__(self, index):
    img_path = self.samples[index]
    label = self.labels[index]
    
    img = cv2.imread(img_path)
    img = cv2.resize(img, self.img_size)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # Convert BGR to RGB
    img = img.astype('float32') / 255.0  # normalize to 0–1


    if self.transform:
      img = self.transform(img)

    img = torch.tensor(img).permute(2, 0, 1)  # Convert to CxHxW format
    return img, label
  

def generate_latent_vector(latent_dim, n_samples, n_classes=3, device='cpu'):
    z = torch.randn(n_samples, latent_dim, device=device)  # Gaussian noise
    labels = torch.randint(0, n_classes, (n_samples,), device=device)  # Random classes
    return z, labels

def generate_fake_samples(generator, latent_dim, n_samples, n_classes=3, device='cpu'):
    z_input, labels_input = generate_latent_vector(latent_dim, n_samples, n_classes, device)
    images = generator(z_input, labels_input)  # Forward pass
    y = torch.zeros((n_samples, 1), device=device)  # GAN label: 0 = fake
    return (images, labels_input), y

def generate_real_samples(dataset, n_samples):

    ix = torch.randint(0, len(dataset), (n_samples,))
    
    images = []
    class_labels = []
    for i in ix:
        img, cls = dataset[i]
        images.append(img)
        class_labels.append(torch.tensor(cls, dtype=torch.long))
    
    images = torch.stack(images)  # (n_samples, C, H, W)
    class_labels = torch.stack(class_labels)
    gan_labels = torch.ones((n_samples, 1), dtype=torch.float32)
    
    return (images, class_labels), gan_labels

label_dict = {"shoe": 0, "sandal": 1, "boot": 2}

