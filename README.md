# Neural Style Transfer
Apply the artistic style of one image to the content of another using Deep Learning.

## Demo
| Content | Style | Output |
|:---:|:---:|:---:|
| ![Content](examples/content_1.jpg) | ![Style](examples/style_1.jpg) | ![Output](examples/output_1.jpg) |

## How it works
This application uses a pretrained VGG19 network to perform feature extraction on images. 
The algorithm calculates the content loss at the `conv4_2` layer to ensure the output retains the original image's structure.
For style matching, it computes the style loss by comparing Gram matrices across 5 different layers (`conv1_1`, `conv2_1`, `conv3_1`, `conv4_1`, and `conv5_1`).
Rather than training model weights, the optimization is performed directly on the generated image tensor using the Adam optimizer to minimize the combined content and style loss.
This process iteratively modifies the image pixels to reduce the total loss until the desired number of iterations is reached.

## Tech stack
- PyTorch (Core deep learning logic)
- Torchvision (Pretrained models and image transformations)
- Streamlit (Web interface)
- Pillow & NumPy (Image processing)

## Setup & run instructions
```bash
git clone <repository_url>
cd neural-style-transfer
python -m venv venv
# Activate your venv here (e.g. source venv/bin/activate or venv\Scripts\activate)
pip install -r requirements.txt
streamlit run app.py
```

## What I built
A pretrained VGG19 model is used solely for feature extraction; the optimization loop, loss functions, and interactive web interface were built entirely independently from scratch.

## Limitations / future work
- Processes a single image at a time (no video support).
- Works with a fixed 400x400 resolution to manage memory and computation time.
- Optimization process takes time; a feed-forward model could provide real-time style transfer in the future.
