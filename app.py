import streamlit as st
from PIL import Image
import io
from utils import load_image, tensor_to_image
from model import transfer_style

st.set_page_config(page_title="Neural Style Transfer", layout="wide")
st.title("Neural Style Transfer")
st.caption("Apply the artistic style of one image to the content of another using Deep Learning.")

col1, col2 = st.columns(2)

with col1:
    content_file = st.file_uploader("Content Image", type=["jpg", "jpeg", "png"])
    if content_file is not None:
        content_img = Image.open(content_file)
        st.image(content_img, caption="Content Image", use_column_width=True)

with col2:
    style_file = st.file_uploader("Style Image", type=["jpg", "jpeg", "png"])
    if style_file is not None:
        style_img = Image.open(style_file)
        st.image(style_img, caption="Style Image", use_column_width=True)

style_weight = st.sidebar.slider("Style Strength", min_value=1e-3, max_value=1e-1, value=1e-2, format="%.3f")
num_iterations = st.sidebar.slider("Iterations", min_value=50, max_value=500, value=200, step=50)

if st.button("Generate"):
    if content_file is None or style_file is None:
        st.warning("Please upload both images.")
    else:
        progress_bar = st.progress(0)
        
        def progress_callback(current, total):
            progress_bar.progress(current / total)
            
        with st.spinner("Stylizing image..."):
            # Load images as tensors
            content_tensor = load_image(content_img)
            style_tensor = load_image(style_img)
            
            # Transfer style
            result_tensor = transfer_style(
                content_tensor, 
                style_tensor, 
                num_iterations=num_iterations, 
                style_weight=style_weight, 
                progress_callback=progress_callback
            )
            
            # Convert back to PIL Image
            result_image = tensor_to_image(result_tensor)
            
            # Display result
            st.image(result_image, caption="Generated Image", use_column_width=True)
            
            # Prepare image for download
            buf = io.BytesIO()
            result_image.save(buf, format="PNG")
            byte_im = buf.getvalue()
            
            st.download_button(
                label="Download Image",
                data=byte_im,
                file_name="stylized_output.png",
                mime="image/png"
            )
