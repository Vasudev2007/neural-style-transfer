<div align="center">
  <h1>🎨 Neural Style Transfer App</h1>
  <p>Apply the artistic style of one image to the content of another using Deep Learning.</p>
  <p>
    <img src="https://img.shields.io/badge/python-3.10+-blue.svg" alt="Python 3.10+">
    <img src="https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?style=flat&logo=PyTorch&logoColor=white" alt="PyTorch">
    <img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=flat&logo=Streamlit&logoColor=white" alt="Streamlit">
    <img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License: MIT">
  </p>
</div>

---

## 🖼️ Demo

Here is an example of what the model can generate:

| Content Image | Style Image | Output Image |
|:---:|:---:|:---:|
| <img src="examples/content_1.jpg" width="250"/> | <img src="examples/style_1.jpg" width="250"/> | <img src="examples/output_1.jpg" width="250"/> |

## ⚙️ How it works
This application uses a pretrained **VGG19** network to perform feature extraction on images. 
The algorithm calculates the **content loss** at the `conv4_2` layer to ensure the output retains the original image's structural semantics.
For style matching, it computes the **style loss** by comparing Gram matrices across 5 different layers (`conv1_1`, `conv2_1`, `conv3_1`, `conv4_1`, and `conv5_1`).

Rather than training model weights, the optimization is performed directly on the generated image tensor using the **Adam optimizer** to minimize the combined content and style loss. This process iteratively modifies the image pixels to reduce the total loss until the desired number of iterations is reached.

## 🛠️ Tech Stack
- **PyTorch** (Core deep learning logic)
- **Torchvision** (Pretrained models and image transformations)
- **Streamlit** (Web interface)
- **Pillow & NumPy** (Image processing)

## 🚀 Setup & Run Instructions

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/neural-style-transfer.git
   cd neural-style-transfer
   ```

2. **Create a virtual environment & install dependencies**
   ```bash
   python -m venv venv
   # Windows
   venv\Scripts\activate
   # macOS/Linux
   source venv/bin/activate
   
   pip install -r requirements.txt
   ```

3. **Run the Streamlit App**
   ```bash
   streamlit run app.py
   ```

## 🏗️ What I Built
While a pretrained VGG19 model is used for feature extraction, the **optimization loop, custom loss functions, and interactive web interface** were built entirely from scratch to create an end-to-end usable application, moving beyond just a Jupyter notebook.

## 🔮 Limitations / Future Work
- Processes a single image at a time (no video support).
- Works with a fixed 400x400 resolution to manage memory and computation time.
- Optimization process takes time; implementing a feed-forward Fast Style Transfer model could provide real-time results in the future.
