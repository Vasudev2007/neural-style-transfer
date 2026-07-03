import os
import urllib.request
from PIL import Image
from utils import load_image, save_image
from model import transfer_style

def download_image(url, path):
    print(f"Downloading {url} to {path}...")
    headers = {
        'User-Agent': 'NeuralStyleTransferDemo/1.0 (https://github.com/Vasudev2007/neural-style-transfer) Python-urllib/3.13'
    }
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req) as response, open(path, 'wb') as out_file:
        out_file.write(response.read())

def main():
    os.makedirs("examples", exist_ok=True)
    
    # 3 Content Images
    content_urls = [
        "https://upload.wikimedia.org/wikipedia/commons/thumb/e/ea/Van_Gogh_-_Starry_Night_-_Google_Art_Project.jpg/400px-Van_Gogh_-_Starry_Night_-_Google_Art_Project.jpg", # We'll use starry night as style, let's get standard content
        "https://upload.wikimedia.org/wikipedia/commons/thumb/d/d7/Golden_Gate_bridge_pillar.jpg/400px-Golden_Gate_bridge_pillar.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/e/e6/Paris_Night.jpg/400px-Paris_Night.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/8/85/Tour_Eiffel_Wikimedia_Commons.jpg/400px-Tour_Eiffel_Wikimedia_Commons.jpg"
    ]
    
    # 3 Style Images
    style_urls = [
        "https://upload.wikimedia.org/wikipedia/commons/thumb/e/ea/Van_Gogh_-_Starry_Night_-_Google_Art_Project.jpg/400px-Van_Gogh_-_Starry_Night_-_Google_Art_Project.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/c/c5/Edvard_Munch%2C_1893%2C_The_Scream%2C_oil%2C_tempera_and_pastel_on_cardboard%2C_91_x_73_cm%2C_National_Gallery_of_Norway.jpg/400px-Edvard_Munch%2C_1893%2C_The_Scream%2C_oil%2C_tempera_and_pastel_on_cardboard%2C_91_x_73_cm%2C_National_Gallery_of_Norway.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/4/4f/The_Great_Wave_off_Kanagawa.jpg/400px-The_Great_Wave_off_Kanagawa.jpg"
    ]
    
    pairs = [
        (content_urls[1], style_urls[0], "examples/content_1.jpg", "examples/style_1.jpg", "examples/output_1.jpg"),
        (content_urls[2], style_urls[1], "examples/content_2.jpg", "examples/style_2.jpg", "examples/output_2.jpg"),
        (content_urls[3], style_urls[2], "examples/content_3.jpg", "examples/style_3.jpg", "examples/output_3.jpg"),
    ]
    
    for c_url, s_url, c_path, s_path, out_path in pairs:
        if not os.path.exists(c_path):
            download_image(c_url, c_path)
        if not os.path.exists(s_path):
            download_image(s_url, s_path)
            
        print(f"Loading {c_path} and {s_path}...")
        content = load_image(Image.open(c_path))
        style = load_image(Image.open(s_path))
        
        print(f"Generating style transfer for {out_path}... (this takes time)")
        result = transfer_style(content, style, num_iterations=100) # smaller iterations for quick generation
        
        print(f"Saving to {out_path}...")
        save_image(result, out_path)
        
    print("Done!")

if __name__ == "__main__":
    main()
