import torch
import torch.nn as nn
from torchvision.models import vgg19, VGG19_Weights
import logging
from utils import normalize_for_vgg

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

class VGGFeatures(nn.Module):
    """Wrapper for the VGG19 model to extract features from specific layers.
    
    This class loads a pretrained VGG19 model, freezes its weights to prevent 
    training, and intercepts the forward pass to return activations from 
    the layers required for Neural Style Transfer.
    """
    def __init__(self):
        super(VGGFeatures, self).__init__()
        # Load pretrained VGG19 with explicitly specified weights
        vgg = vgg19(weights=VGG19_Weights.IMAGENET1K_V1).features
        # Freeze parameters
        for param in vgg.parameters():
            param.requires_grad = False
            
        self.model = vgg
        # 0: conv1_1, 5: conv2_1, 10: conv3_1, 19: conv4_1, 21: conv4_2, 28: conv5_1
        self.target_layers = [0, 5, 10, 19, 21, 28]

    def forward(self, x):
        activations = {}
        for name, layer in self.model._modules.items():
            x = layer(x)
            if int(name) in self.target_layers:
                activations[int(name)] = x
        return activations

def compute_content_cost(content_activations, generated_activations):
    """Computes the content cost between the original content image and generated image.
    
    Args:
        content_activations (dict): Activations from the content image.
        generated_activations (dict): Activations from the generated image.
        
    Returns:
        torch.Tensor: The scalar content cost.
    """
    a_C = content_activations[21]
    a_G = generated_activations[21]
    
    m, n_C, n_H, n_W = a_G.shape
    
    # normalized by 1 / (4 * n_H * n_W * n_C)
    # The prompt actually says MSE between the two, normalized by 1 / (4 * n_H * n_W * n_C)
    # Note: nn.MSELoss() computes mean over all elements, which is sum / (n_C * n_H * n_W)
    # If we use sum of squared errors, it would be torch.sum((a_C - a_G) ** 2)
    # The requirement is: "mean squared error ... normalized by 1 / (4 * n_H * n_W * n_C)"
    # Actually, the standard Andrew Ng formula is: sum( (a_C - a_G)**2 ) / (4 * n_H * n_W * n_C)
    # Let's compute it exactly as requested:
    cost = torch.sum((a_C - a_G) ** 2) / (4.0 * n_H * n_W * n_C)
    return cost

def gram_matrix(tensor):
    """Computes the Gram matrix of a given tensor.
    
    The Gram matrix represents the correlation between different filter responses, 
    which effectively captures the 'style' or texture of the image.
    
    Args:
        tensor (torch.Tensor): Input tensor of shape (1, C, H, W).
        
    Returns:
        torch.Tensor: Gram matrix of shape (C, C).
    """
    logger.info(f"Gram matrix tensor shape: {tensor.shape}")
    m, C, H, W = tensor.shape
    A = tensor.view(C, H * W)
    G = torch.mm(A, A.t())
    return G

def compute_style_cost(style_activations_dict, generated_activations_dict, layer_weights):
    """Computes the overall style cost across multiple specific layers.
    
    Args:
        style_activations_dict (dict): Target style activations per layer.
        generated_activations_dict (dict): Generated image activations per layer.
        layer_weights (dict): Weight of each layer's contribution to the total style cost.
        
    Returns:
        torch.Tensor: The scalar style cost.
    """
    style_cost = 0.0
    for layer, weight in layer_weights.items():
        a_S = style_activations_dict[layer]
        a_G = generated_activations_dict[layer]
        
        m, C, H, W = a_G.shape
        
        GS = gram_matrix(a_S)
        GG = gram_matrix(a_G)
        logger.info(f"GS mean abs: {GS.abs().mean().item()} GG mean abs: {GG.abs().mean().item()}")
        
        # normalize by 1 / (4 * (C*H*W)**2)
        layer_cost = torch.sum((GS - GG) ** 2) / (4.0 * (C * H * W) ** 2)
        style_cost += weight * layer_cost
        
    return style_cost

def total_variation_loss(generated):
    """Computes the Total Variation (TV) loss to act as a spatial smoother.
    
    Args:
        generated (torch.Tensor): The generated image tensor.
        
    Returns:
        torch.Tensor: The TV loss.
    """
    diff_h = torch.abs(generated[:, :, 1:, :] - generated[:, :, :-1, :]).sum()
    diff_w = torch.abs(generated[:, :, :, 1:] - generated[:, :, :, :-1]).sum()
    return diff_h + diff_w

def transfer_style(content_img, style_img, num_iterations=300, content_weight=1e4, style_weight=1e-2, tv_weight=1e-4, learning_rate=0.005, progress_callback=None):
    """Main optimization loop for Neural Style Transfer.
    
    Args:
        content_img (torch.Tensor): The base content image tensor.
        style_img (torch.Tensor): The target style image tensor.
        num_iterations (int): Number of optimization steps.
        content_weight (float): Alpha weight for content cost.
        style_weight (float): Beta weight for style cost.
        tv_weight (float): Gamma weight for total variation smoothing.
        learning_rate (float): Learning rate for the Adam optimizer.
        progress_callback (callable, optional): Callback for progress updates.
        
    Returns:
        torch.Tensor: The final stylized image tensor.
    """
    device = content_img.device
    vgg = VGGFeatures().to(device).eval()
    
    # Get content and style activations (normalized)
    with torch.no_grad():
        content_activations = vgg(normalize_for_vgg(content_img))
        style_activations = vgg(normalize_for_vgg(style_img))
        
    logger.info(f"VGG weights sum: {sum(p.abs().sum() for p in vgg.parameters()).item():.2f}")
        
    # Initialize generated with added random noise like the reference notebook does
    generated = content_img.clone() + torch.randn_like(content_img) * 0.05
    generated = generated.clamp(0, 1).requires_grad_(True)
    
    # Use equal weights 0.2 each as default for the 5 style layers (excluding 21 which is content)
    layer_weights = {0: 0.2, 5: 0.2, 10: 0.2, 19: 0.2, 28: 0.2}
    
    optimizer = torch.optim.Adam([generated], lr=learning_rate)
    
    for i in range(1, num_iterations + 1):
        optimizer.zero_grad()
        
        generated_activations = vgg(normalize_for_vgg(generated))
        
        J_content = compute_content_cost(content_activations, generated_activations)
        J_style = compute_style_cost(style_activations, generated_activations, layer_weights)
        J_tv = total_variation_loss(generated)
        
        alpha, beta, gamma = content_weight, style_weight, tv_weight
        J_total = alpha * J_content + beta * J_style + gamma * J_tv
        
        J_total.backward()
        optimizer.step()
        
        with torch.no_grad():
            generated.clamp_(0, 1)
            
        if i <= 20:
            logger.info(f"{i} | content={J_content.item():.4f} style={J_style.item():.4f} tv={J_tv.item():.4f}")
            
        if i % 20 == 0:
            logger.info(f"iter {i}: total={J_total.item():.2f} content={J_content.item():.2f} style={J_style.item():.2f}")
            if progress_callback is not None:
                progress_callback(i, num_iterations)
            
    logger.info(f"Final min: {generated.min().item():.4f}, max: {generated.max().item():.4f}")
    return generated
