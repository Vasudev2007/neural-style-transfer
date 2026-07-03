# 🎨 Neural Style Transfer

A web app that repaints any photo in the artistic style of a painting, using a
VGG19-based Neural Style Transfer pipeline (Gatys et al., 2015) with a
PyTorch backend and a Streamlit interface.

<!-- Badges: update the repo path if needed -->
![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 🖼️ Demo

<div style="display: flex; align-items: center; justify-content: center; gap: 15px; text-align: center;">
  
  <div style="flex: 2;">
    <strong>Content Image</strong><br><br>
    <img src="examples/content_2.jpg" alt="content" style="width: 100%; height: auto; border-radius: 4px;" />
  </div>
  
  <div style="flex: 1;">
    <strong>Style Image</strong><br><br>
    <img src="examples/style_2.jpg" alt="style" style="width: 100%; height: auto; border-radius: 4px;" />
  </div>
  
  <div style="flex: 2;">
    <strong>Result</strong><br><br>
    <img src="examples/output_2.jpg" alt="result" style="width: 100%; height: auto; border-radius: 4px;" />
  </div>

</div>


---

## 🙏 Origin & Attribution

The core algorithm — VGG19 feature extraction, content/style loss
formulation, and Gram-matrix-based style representation — is based on the
**"Art Generation with Neural Style Transfer"** assignment from
DeepLearning.AI's *Convolutional Neural Networks* course (Andrew Ng), part of
the [Deep Learning Specialization](https://www.coursera.org/specializations/deep-learning)
on Coursera. The underlying method itself comes from
[Gatys, Ecker & Bethge (2015), *A Neural Algorithm of Artistic Style*](https://arxiv.org/abs/1508.06576).

**What I built on top of that foundation:**
- Rewrote the entire pipeline from TensorFlow/Keras to **PyTorch**, including
  the VGG19 feature extractor, loss functions, and training loop
- Added a **Total Variation loss** term for smoother, less noisy outputs
- Diagnosed and fixed a **loss-weighting bug** where an imbalanced
  content/style weight ratio caused the optimizer to barely move the
  generated image away from the content image
- Built a full **Streamlit web application** around the algorithm —
  image upload, configurable loss weights, live progress tracking, and
  image download — none of which exists in the original notebook, which is a
  single linear run with hardcoded parameters

This is a learning project that demonstrates my understanding of the paper
and the ability to take research-style code and turn it into a working,
configurable application — not a claim of having invented the NST algorithm
or written the original assignment from scratch.

---

## ✨ Features

- Upload any content image and any style image directly in the browser
- Tune content weight (α), style weight (β), and TV weight (γ) live via sliders
- Adjustable iteration count to trade off speed vs. quality
- Real-time progress bar during optimization
- One-click download of the generated artwork
- Runs on CPU or GPU (auto-detected)

---

## 🧠 How It Works

1. A pretrained **VGG19** network (frozen, ImageNet weights) is used purely
   as a feature extractor — no training of VGG itself happens.
2. **Content loss** measures how different the generated image's high-level
   features are from the content image's, at a single deep layer.
3. **Style loss** measures how different the generated image's *texture
   statistics* (Gram matrices of feature maps) are from the style image's,
   averaged across multiple layers at different depths.
4. **Total variation loss** penalizes noisy, high-frequency pixel artifacts
   to keep the output visually smooth.
5. Starting from the content image (plus a small amount of noise), the
   pixels of the *generated image itself* — not any network weights — are
   updated via gradient descent (Adam) to jointly minimize all three losses.

```
Total Loss = α · Content Loss + β · Style Loss + γ · TV Loss
```

---

## 🛠️ Tech Stack

| Layer | Tool |
|---|---|
| Model | PyTorch, torchvision (VGG19, ImageNet weights) |
| Web App | Streamlit |
| Image I/O | Pillow, torchvision.transforms |

---

## 🚀 Setup

```bash
# Clone the repo
git clone https://github.com/Vasudev2007/neural-style-transfer.git
cd neural-style-transfer

# Install dependencies
pip install -r requirements.txt

# Run the app
streamlit run app.py
```

The app will open at `http://localhost:8501`. Upload a content image and a
style image, adjust the weights if you like, and click **Generate Art**.

---

## 📁 Project Structure

```
neural-style-transfer/
├── app.py                 # Streamlit UI
├── model.py                # VGG19 feature extractor, loss functions, training loop
├── utils.py                 # Image loading/preprocessing, tensor <-> PIL conversion
├── generate_examples.py     # Script to regenerate the demo images in examples/
├── examples/                 # Sample content/style/result images shown in this README
├── requirements.txt
└── README.md
```

---

## ⚠️ Known Limitations

- Runs slowly on CPU (a few minutes for 200+ iterations); a GPU is
  recommended for fast iteration.
- Very high style weights relative to content weight can produce results
  that look more like pure texture than a recognizable photo — the sliders
  let you explore that tradeoff yourself.
- Output resolution is capped for speed; very large images will be
  downscaled before processing.

---

## 📄 License

MIT — see [LICENSE](LICENSE) for details. Note that the underlying algorithm
and original assignment structure are Andrew Ng / DeepLearning.AI's
educational material (see Attribution above); this license covers my own
code in this repository.
