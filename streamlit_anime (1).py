import streamlit as st
import onnxruntime as ort
import cv2
import numpy as np
from PIL import Image, ImageEnhance
import os
import time
import io

# --- Configuration & Styling ---
st.set_page_config(page_title="Image-to-Anime | AnimeGANv2", layout="wide", initial_sidebar_state="collapsed")

def local_css():
    st.markdown("""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700;800&display=swap');
        
        html, body, [class*="css"] {
            font-family: 'Inter', sans-serif;
        }

        .main {
            background-color: #f8fafc;
        }

        /* Modern Button Styling */
        .stButton>button {
            width: 100%;
            border-radius: 12px;
            height: 3.5em;
            background: linear-gradient(135deg, #6366f1 0%, #a855f7 100%);
            color: white;
            font-weight: 700;
            font-size: 1.1rem;
            border: none;
            transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
            box-shadow: 0 4px 12px rgba(99, 102, 241, 0.3);
            margin-top: 1rem;
        }

        .stButton>button:hover {
            transform: translateY(-2px);
            box-shadow: 0 12px 20px rgba(99, 102, 241, 0.4);
            background: linear-gradient(135deg, #4f46e5 0%, #9333ea 100%);
        }

        h1 {
            color: #0f172a;
            font-weight: 800;
            text-align: center;
            margin-bottom: 0.2rem;
            letter-spacing: -0.025em;
        }

        .subtitle {
            color: #64748b;
            text-align: center;
            font-size: 1.1rem;
            margin-bottom: 2.5rem;
        }

        .image-container {
            border-radius: 20px;
            overflow: hidden;
            box-shadow: 0 25px 50px -12px rgba(0, 0, 0, 0.15);
            background: white;
            padding: 12px;
            border: 1px solid #e2e8f0;
            transition: 0.3s;
        }

        .image-container:hover {
            box-shadow: 0 30px 60px -12px rgba(0, 0, 0, 0.2);
        }

        /* Sidebar Styling */
        [data-testid="stSidebar"] {
            background-color: #ffffff;
            border-right: 1px solid #e2e8f0;
            padding-top: 2rem;
        }

        .sidebar-header {
            font-weight: 700;
            color: #1e293b;
            margin-bottom: 1rem;
            padding-bottom: 0.5rem;
            border-bottom: 2px solid #f1f5f9;
        }

        .footer {
            text-align: center;
            color: #94a3b8;
            margin-top: 5rem;
            padding-bottom: 2rem;
            font-size: 0.85rem;
        }
    </style>
    """, unsafe_allow_html=True)

local_css()

# --- AnimeGANv2 Logic ---

def process_image(img, target_size=1280):
    h, w = img.shape[:2]
    # Resize to allow higher quality processing
    if max(h, w) > target_size:
        scale = target_size / max(h, w)
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_LANCZOS4)
        h, w = img.shape[:2]

    # resize image to multiple of 32s
    def to_32s(x):
        return 256 if x < 256 else x - (x % 32)
    img = cv2.resize(img, (to_32s(w), to_32s(h)), interpolation=cv2.INTER_LANCZOS4)
    
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32)/ 127.5 - 1.0
    return img

def post_process(images, size):
    images = (np.squeeze(images) + 1.) / 2 * 255
    images = np.clip(images, 0, 255).astype(np.uint8)
    # High-quality resize back to original aspect/size
    images = cv2.resize(images, size, interpolation=cv2.INTER_CUBIC)
    return images

def adjust_image(pil_img, brightness, contrast, saturation, sharpness):
    # Apply color adjustments using PIL
    enhancer = ImageEnhance.Brightness(pil_img)
    pil_img = enhancer.enhance(brightness)
    
    enhancer = ImageEnhance.Contrast(pil_img)
    pil_img = enhancer.enhance(contrast)
    
    enhancer = ImageEnhance.Color(pil_img)
    pil_img = enhancer.enhance(saturation)
    
    enhancer = ImageEnhance.Sharpness(pil_img)
    pil_img = enhancer.enhance(sharpness)
    
    return pil_img

@st.cache_resource
def load_onnx_model():
    onnx_path = os.path.join(os.getcwd(), 'pb_and_onnx_model', 'Shinkai_53.onnx')
    if not os.path.exists(onnx_path):
        return None
    session = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
    return session

session = load_onnx_model()

# --- Sidebar Controls ---
with st.sidebar:
    st.markdown('<p class="sidebar-header">🎨 Master Controls</p>', unsafe_allow_html=True)
    st.write("Fine-tune the artistic output:")
    
    quality_lvl = st.select_slider("System Quality", options=["Lite", "Standard", "Ultra", "Masterpiece"], value="Masterpiece")
    t_size = {"Lite": 768, "Standard": 1280, "Ultra": 1920, "Masterpiece": 3840}[quality_lvl]
    
    st.markdown("---")
    st.write("Color Adjustment (Shinkai Look)")
    saturation = st.slider("Saturation", 0.0, 2.0, 1.4, 0.1) # Shinkai is vibrant
    contrast = st.slider("Contrast", 0.5, 2.0, 1.1, 0.1)
    brightness = st.slider("Brightness", 0.5, 2.0, 1.05, 0.05)
    sharpness = st.slider("Sharpness", 0.0, 3.0, 1.5, 0.1)
    
    st.markdown("---")
    st.info("💡 Tip: Shinkai style excels with 1.4+ Saturation and high Contrast for that 'movie glow'.")

# --- UI Components ---

st.markdown("<h1>Image-to-Anime 🌠</h1>", unsafe_allow_html=True)
st.markdown("<p class='subtitle'>Premium Neural Style Transfer | Makoto Shinkai Edition</p>", unsafe_allow_html=True)

if session is None:
    st.error("Error: ONNX model (Shinkai_53.onnx) not found. Please ensure it exists in 'pb_and_onnx_model/'.")
    st.stop()

col1, col2 = st.columns([1, 1], gap="large")

with col1:
    st.subheader("🖼️ Input Source")
    uploaded_file = st.file_uploader("Upload high-res photo...", type=["jpg", "jpeg", "png"])
    
    sample_dir = 'inputs'
    samples = [f for f in os.listdir(sample_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))] if os.path.exists(sample_dir) else []
    
    if samples:
        st.write("Select a professional sample:")
        selected_sample = st.selectbox("Sample Gallery", ["None"] + samples)
    else:
        selected_sample = "None"

    input_image = None
    if uploaded_file is not None:
        input_image = Image.open(uploaded_file).convert("RGB")
    elif selected_sample != "None":
        input_image = Image.open(os.path.join(sample_dir, selected_sample)).convert("RGB")

    if input_image:
        st.markdown('<div class="image-container">', unsafe_allow_html=True)
        st.image(input_image, caption="Base Photo", use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

with col2:
    st.subheader("🎨 Artistified Output")
    if input_image:
        if st.button("✨ GENERATE ANIME ART ✨"):
            with st.spinner(f"Rendering in {quality_lvl} Quality... Applying artistic flair..."):
                t_start = time.time()
                
                # Pre-process with increased resolution
                img_np = np.array(input_image)
                # Swap to BGR for cv2
                img_np = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
                original_shape = (input_image.size[0], input_image.size[1])
                processed_img = process_image(img_np, target_size=t_size)
                input_tensor = np.expand_dims(processed_img, axis=0)
                
                # Inference
                input_name = session.get_inputs()[0].name
                outputs = session.run(None, {input_name: input_tensor})
                
                # Post-process (returns RGB)
                final_np = post_process(outputs[0], original_shape)
                
                # Convert to PIL for adjustments
                final_pil = Image.fromarray(final_np)
                
                # Apply Color Enhancements
                final_pil = adjust_image(final_pil, brightness, contrast, saturation, sharpness)
                
                t_end = time.time()
                
                st.balloons()
                st.markdown('<div class="image-container">', unsafe_allow_html=True)
                st.image(final_pil, caption=f"Shinkai Edition ({quality_lvl}) - Rendered in {t_end - t_start:.2f}s", use_container_width=True)
                st.markdown('</div>', unsafe_allow_html=True)
                
                # Download button
                buf = io.BytesIO()
                final_pil.save(buf, format="PNG", quality=95)
                byte_im = buf.getvalue()
                st.download_button(label="🚀 DOWNLOAD 4K WALLPAPER", data=byte_im, file_name="shinkai_masterpiece.png", mime="image/png")
    else:
        st.info("Waiting for input image... Select a source to start the magic.")

st.markdown("<div class='footer'>Artistify.ai | Neural Style Transfer Suite | Shinkai V3 Engine</div>", unsafe_allow_html=True)
