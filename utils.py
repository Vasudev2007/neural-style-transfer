import torch
from PIL import Image
import torchvision.transforms as transforms

IMAGE_SIZE = 400  # fixed square size for both content and style images
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

NORM_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1,3,1,1).to(DEVICE)
NORM_STD  = torch.tensor([0.229, 0.224, 0.225]).view(1,3,1,1).to(DEVICE)

def normalize_for_vgg(tensor: torch.Tensor) -> torch.Tensor:
    """Normalizes an image tensor using ImageNet mean and standard deviation.
    
    Args:
        tensor (torch.Tensor): Input image tensor of shape (1, 3, H, W) with values in [0, 1].
        
    Returns:
        torch.Tensor: The normalized image tensor ready for VGG19.
    """
    return (tensor - NORM_MEAN) / NORM_STD

def load_image(image: Image.Image, max_dim: int = 400) -> torch.Tensor:
    """Resizes a PIL Image and converts it to a normalized PyTorch tensor.
    
    Maintains the aspect ratio of the image while ensuring its longest dimension 
    does not exceed `max_dim`.
    
    Args:
        image (PIL.Image.Image): The input image to be processed.
        max_dim (int, optional): The maximum length for the longest edge. Defaults to 400.
        
    Returns:
        torch.Tensor: Normalized image tensor of shape (1, 3, H, W) on the active device.
    """
    image.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
    transform = transforms.Compose([
        transforms.ToTensor(),
    ])
    tensor = transform(image.convert("RGB")).unsqueeze(0)
    return tensor.to(DEVICE)

def tensor_to_image(tensor: torch.Tensor) -> Image.Image:
    """Converts a PyTorch tensor back into a PIL Image.
    
    Ensures that the pixel values are strictly clipped to valid [0.0, 1.0] 
    bounds before applying the conversion to prevent visualization artifacts.
    
    Args:
        tensor (torch.Tensor): Output tensor of shape (1, 3, H, W).
        
    Returns:
        PIL.Image.Image: The corresponding PIL Image.
    """
    image = tensor.clone().detach().cpu().squeeze(0)
    # Enforce strict post-processing bounds before converting to image
    image = torch.clamp(image, min=0.0, max=1.0)
    return transforms.ToPILImage()(image)

def save_image(tensor: torch.Tensor, path: str) -> None:
    """Saves a PyTorch image tensor directly to a file on disk.
    
    Args:
        tensor (torch.Tensor): The image tensor to save.
        path (str): The destination file path.
    """
    tensor_to_image(tensor).save(path)
