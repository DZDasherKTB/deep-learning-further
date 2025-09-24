#VIBE CODING
import torch
import torch.nn as nn
from torchviz import make_dot


def double_convolution(in_channels,out_channels):
  conv_output = nn.Sequential(
    nn.Conv2d(in_channels, out_channels, kernel_size=3, padding= 1),
    nn.ReLU(inplace = True),
    nn.Conv2d(out_channels,out_channels,kernel_size=3, padding= 1),
    nn.ReLU(inplace=True)
  )
  return conv_output
  


class UNetArchitecture(nn.Module):
  def __init__(self,num_classes):
    super(UNetArchitecture, self).__init__()

    self.max_pool2d = nn.MaxPool2d(kernel_size=2, stride=2)

    self.down_conv1 = double_convolution(3,64)
    self.down_conv2 = double_convolution(64,128)
    self.down_conv3 = double_convolution(128,256)
    self.down_conv4 = double_convolution(256,512)
    self.down_conv5 = double_convolution(512,1024)
    
  

    self.up_transpose1 = nn.ConvTranspose2d(in_channels=1024,out_channels=512,kernel_size=2,stride=2)
    self.up_conv1 = double_convolution(1024,512)
    self.up_transpose2 = nn.ConvTranspose2d(in_channels=512,out_channels=256,kernel_size=2,stride=2)
    self.up_conv2 = double_convolution(512,256)
    self.up_transpose3 = nn.ConvTranspose2d(in_channels=256,out_channels=128,kernel_size=2,stride=2)
    self.up_conv3 = double_convolution(256,128)    
    self.up_transpose4 = nn.ConvTranspose2d(in_channels=128,out_channels=64,kernel_size=2,stride=2)
    self.up_conv4 = double_convolution(128,64)
    
    self.out = nn.Conv2d(in_channels=64, out_channels=num_classes,kernel_size=1)
    
  def forward(self,x):
    down_1 = self.down_conv1(x)
    down_2 = self.max_pool2d(down_1)
    down_3 = self.down_conv2(down_2)
    down_4 = self.max_pool2d(down_3)
    down_5 = self.down_conv3(down_4)
    down_6 = self.max_pool2d(down_5)
    down_7 = self.down_conv4(down_6)
    down_8 = self.max_pool2d(down_7)
    down_9 = self.down_conv5(down_8)
    
    up_1 = self.up_transpose1(down_9)
    x = self.up_conv1(torch.cat((down_7,up_1),1))
    up_2 = self.up_transpose2(x)
    x = self.up_conv2(torch.cat((down_5,up_2),1))
    up_3 = self.up_transpose3(x)
    x = self.up_conv3(torch.cat((down_3,up_3),1))
    up_4 = self.up_transpose4(x)
    x = self.up_conv4(torch.cat((down_1,up_4),1))
    
    out = self.out(x)
    return out
    
if __name__ == "__main__":
    print("Running python file")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UNetArchitecture(num_classes=1).to(device)  # Binary segmentation

    dummy_input = torch.randn(1, 3, 256, 256).to(device)

    output = model(dummy_input)

    print(f"Input shape: {dummy_input.shape}")
    print(f"Output shape: {output.shape}")

    dot = make_dot(output, params=dict(list(model.named_parameters())))
    dot.format = "png"
    dot.directory = "unet_graph"
    dot.view("UNet")
    
    print("File Run Complete")