import torch
from UNet import UNetArchitecture

def sanity_check():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Using device: {device}")

    model = UNetArchitecture(num_classes=19).to(device)
    model.eval()

    dummy_input = torch.randn(4, 3, 256, 512).to(device)

    with torch.no_grad():
        output = model(dummy_input)

    print(f"Input shape: {dummy_input.shape}")
    print(f"Output shape: {output.shape}")

    assert output.shape == (4, 19, 256, 512), " Shape mismatch!"
    print(" Model supports batched inputs correctly!")

if __name__ == "__main__":
    sanity_check()
