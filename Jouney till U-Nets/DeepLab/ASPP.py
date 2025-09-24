import torch
import torch.nn as nn
import torch.nn.functional as F

class ASPPCell(nn.Module):
  def __init__(self, in_channels, out_channels):
    super(ASPPCell, self).__init__()
    self.conv_r1 = nn.Sequential(nn.Conv2d(in_channels,out_channels,1,bias=False),nn.BatchNorm2d(out_channels),nn.ReLU())
    self.conv_r3 = nn.Sequential(nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=3, dilation=3,bias=False),nn.BatchNorm2d(out_channels),nn.ReLU())
    self.conv_r6 = nn.Sequential(nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=6, dilation=6,bias=False),nn.BatchNorm2d(out_channels),nn.ReLU())
    self.conv_r9 = nn.Sequential(nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=9, dilation=9,bias=False),nn.BatchNorm2d(out_channels),nn.ReLU())
    self.average_pool = nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Conv2d(in_channels,out_channels, kernel_size=1, bias=False),nn.BatchNorm2d(out_channels),nn.ReLU())
    self.output_conv = nn.Sequential(nn.Conv2d(out_channels * 5, out_channels, kernel_size=1, bias=False),nn.BatchNorm2d(out_channels),nn.ReLU())

  def forward(self,x):
    p1 = self.conv_r1(x)
    p2 = self.conv_r3(x)
    p3 = self.conv_r6(x)
    p4 = self.conv_r9(x)
    p5 = self.average_pool(x)
    p5 = F.interpolate(p5, size=(x.shape[2], x.shape[3]), mode='bilinear', align_corners=False)


    x = self.output_conv(torch.cat([p1, p2, p3, p4, p5], dim=1))

    return x

if __name__ == "__main__":
  from torchviz import make_dot

  model = ASPPCell(in_channels=2048, out_channels=256)
  x = torch.randn(1, 2048, 64, 64, requires_grad=True)
  y = model(x)

  print(f"Input shape: {x.shape}")
  print(f"Output shape: {y.shape}")

  # Create and render the computation graph
  dot = make_dot(y, params=dict(model.named_parameters()))
  dot.format = "png"  # or 'pdf', 'svg', etc.
  dot.directory = "graph_viz"  # optional, default is current dir
  dot.render("aspp_graph", cleanup=True)
  
  from torchsummary import summary
  summary(model, input_size=(2048, 64, 64))

