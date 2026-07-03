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

# --- Sidebar Settings ---
st.sidebar.header("Configuration")
with st.sidebar.expander("Advanced Settings", expanded=True):
    st.markdown("Fine-tune the model parameters to get the best result.")
    num_iterations = st.slider("Iterations", min_value=50, max_value=500, value=200, step=50, help="More iterations produce a more refined image but take longer.")
    
    st.markdown("---")
    content_weight = st.number_input("Content Weight (Alpha)", value=10.0, format="%.1f", help="Higher value preserves more of the original content's structure.")
    style_weight = st.number_input("Style Weight (Beta)", value=50.0, format="%.1f", help="Higher value applies the style more aggressively.")
    tv_weight = st.number_input("TV Weight (Gamma)", value=1e-6, format="%.1e", help="Higher value smooths out noise but can make the image blurry.")

# --- Main Action ---
if st.button("Generate Art", type="primary", use_container_width=True):
    if content_file is None or style_file is None:
        st.warning("Please upload both a content image and a style image first.")
    else:
        progress_bar = st.progress(0, text="Starting Neural Style Transfer...")
        
        def progress_callback(current, total):
            progress_bar.progress(current / total, text=f"Stylizing image... Step {current}/{total}")
            
        try:
            with st.spinner("Processing... this may take a minute or two."):
                # Load images as tensors
                content_tensor = load_image(content_img)
                style_tensor = load_image(style_img)
                
                # Transfer style
                result_tensor = transfer_style(
                    content_img=content_tensor, 
                    style_img=style_tensor, 
                    num_iterations=num_iterations, 
                    content_weight=content_weight,
                    style_weight=style_weight,
                    tv_weight=tv_weight,
                    progress_callback=progress_callback
                )
                
                # Convert back to PIL Image
                result_image = tensor_to_image(result_tensor)
                progress_bar.progress(1.0, text="Complete!")
                
                # Display result
                st.success("Successfully generated artwork!")
                st.image(result_image, caption="Generated Image", use_column_width=True)
                
                # Prepare image for download
                buf = io.BytesIO()
                result_image.save(buf, format="PNG")
                byte_im = buf.getvalue()
                
                st.download_button(
                    label="Download Image",
                    data=byte_im,
                    file_name="stylized_output.png",
                    mime="image/png",
                    use_container_width=True
                )
        except Exception as e:
            st.error(f"An error occurred during processing: {str(e)}")
            st.info("If this is an Out of Memory error, try reducing the image resolution or closing other applications.")
