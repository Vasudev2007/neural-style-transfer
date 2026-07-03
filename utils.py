import torch
from PIL import Image
import torchvision.transforms as transforms

IMAGE_SIZE = 400  # fixed square size for both content and style images
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

NORM_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1,3,1,1).to(DEVICE)
NORM_STD  = torch.tensor([0.229, 0.224, 0.225]).view(1,3,1,1).to(DEVICE)

def normalize_for_vgg(tensor: torch.Tensor) -> torch.Tensor:
    return (tensor - NORM_MEAN) / NORM_STD

def load_image(image: Image.Image) -> torch.Tensor:
    """Takes a PIL Image, returns a normalized tensor of shape (1, 3, IMAGE_SIZE, IMAGE_SIZE) on DEVICE."""
    transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
    ])
    tensor = transform(image.convert("RGB")).unsqueeze(0)
    return tensor.to(DEVICE)

def tensor_to_image(tensor: torch.Tensor) -> Image.Image:
    """Takes a (1, 3, H, W) tensor in [0,1], returns a PIL Image."""
    image = tensor.clone().detach().cpu().squeeze(0)
    image = image.clamp(0, 1)
    return transforms.ToPILImage()(image)

def save_image(tensor: torch.Tensor, path: str) -> None:
    """Saves a tensor as an image file at path."""
    tensor_to_image(tensor).save(path)
