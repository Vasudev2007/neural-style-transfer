import torch
from utils import load_image, normalize_for_vgg
from model import VGGFeatures, compute_content_cost, compute_style_cost
from PIL import Image
import logging

logging.basicConfig(level=logging.INFO)

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vgg = VGGFeatures().to(device).eval()

    content_img = load_image(Image.open("../images/louvre_small.jpg")).to(device)
    style_img = load_image(Image.open("../images/monet.jpg")).to(device)

    with torch.no_grad():
        content_activations = vgg(normalize_for_vgg(content_img))
        style_activations = vgg(normalize_for_vgg(style_img))
        
    generated = (content_img.clone() + torch.randn_like(content_img) * 0.05).clamp(0, 1)
    
    layer_weights = {0: 0.2, 5: 0.2, 10: 0.2, 19: 0.2, 28: 0.2}
    
    with torch.no_grad():
        generated_activations = vgg(normalize_for_vgg(generated))
        J_content = compute_content_cost(content_activations, generated_activations).item()
        J_style = compute_style_cost(style_activations, generated_activations, layer_weights).item()

    print("\n--- Iteration 1 Raw Costs ---")
    print(f"J_content (raw): {J_content:.4e}")
    print(f"J_style (raw):   {J_style:.4e}")
    print("-" * 30)

    print("\nCalculating recommended weights for app.py...")
    # Target: We want style_weight * J_style to be roughly 1 to 10 times content_weight * J_content
    # Let's fix content_weight = 10 (notebook convention)
    content_weight = 10.0
    target_style_contrib = content_weight * J_content * 5.0 # Let style dominate by 5x
    style_weight = target_style_contrib / J_style
    
    print(f"\nRecommended values for app.py (to achieve 5:1 style-to-content ratio):")
    print(f"content_weight (alpha) = {content_weight}")
    print(f"style_weight (beta)  = {style_weight:.2f} (or 10^something)")
    print(f"\nExpected Weighted Contributions at Iteration 1:")
    print(f"Content: {content_weight * J_content:.4f}")
    print(f"Style:   {style_weight * J_style:.4f}")
    
if __name__ == "__main__":
    main()
