import streamlit as st
from ultralytics import YOLO
from PIL import Image
import numpy as np
import cv2

# Set page config
st.set_page_config(page_title="Mengenal Objek", page_icon="🔍")

# Set page title
st.title("Mengenal Objek dengan YOLOv8")
st.write("Aplikasi ini menggunakan YOLOv8 untuk mengenali dan membedakan objek dalam gambar (seperti orang, anjing, kucing, dll).")

# Sidebar for settings
st.sidebar.header("Pengaturan")
confidence_threshold = st.sidebar.slider("Confidence Threshold", 0.0, 1.0, 0.25, 0.05)

model_type = st.sidebar.selectbox(
    "Pilih Model",
    ("yolov8n.pt", "yolov8s.pt", "yolov8m.pt", "yolov8l.pt", "yolov8x.pt"),
    index=0,
    help="Model yang lebih besar (m, l, x) lebih akurat tetapi lebih lambat."
)

# Load model
@st.cache_resource
def load_model(model_path):
    return YOLO(model_path)

try:
    model = load_model(model_type)
except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()

# File uploader
uploaded_file = st.file_uploader("Upload gambar (JPG, PNG, JPEG)...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Display uploaded image
    image = Image.open(uploaded_file).convert("RGB")
    
    # Create columns for side-by-side comparison
    col1, col2 = st.columns(2)
    
    with col1:
        st.image(image, caption='Gambar Asli', use_container_width=True)
    
    if st.button("Deteksi Objek"):
        with st.spinner("Sedang memproses..."):
            # Convert PIL image to numpy array (RGB)
            img_array = np.array(image)
            
            # Run inference
            results = model(img_array, conf=confidence_threshold)
            
            # Process results
            for r in results:
                # r.plot() returns a numpy array.
                # Since we passed an RGB image to the model, r.plot() returns an RGB image.
                # We don't need to convert it.
                im_rgb = r.plot()
                
                with col2:
                    st.image(im_rgb, caption='Hasil Deteksi', use_container_width=True)
                
                # Display detected objects statistics
                st.subheader("Objek yang Ditemukan:")
                
                boxes = r.boxes
                if len(boxes) > 0:
                    # Count objects by class
                    counts = {}
                    details = []
                    
                    for box in boxes:
                        cls = int(box.cls[0])
                        label = model.names[cls]
                        conf = float(box.conf[0])
                        
                        counts[label] = counts.get(label, 0) + 1
                        details.append((label, conf))
                    
                    # Display summary counts
                    st.write("Ringkasan:")
                    for label, count in counts.items():
                        st.write(f"- **{label}**: {count}")
                        
                    # Display detailed confidence scores in an expander
                    with st.expander("Lihat Detail Confidence Score"):
                        for label, conf in details:
                            st.write(f"- {label}: {conf:.2f}")
                else:
                    st.info(f"Tidak ada objek yang terdeteksi dengan confidence threshold {confidence_threshold}. Coba turunkan threshold atau gunakan model yang lebih besar.")
