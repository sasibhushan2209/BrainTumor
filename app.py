import streamlit as st
from ultralytics import YOLO
from PIL import Image
import os

# Page Configuration
st.set_page_config(
    page_title="Brain Tumor Detection",
    page_icon="🧠",
    layout="wide"
)

# Custom CSS Design
st.markdown("""
<style>

.main {
    background-color: #0E1117;
}

h1 {
    color: #00FFD1;
    text-align: center;
    font-size: 50px;
}

h3 {
    color: white;
    text-align: center;
}

.stButton>button {
    background-color: #00FFD1;
    color: black;
    border-radius: 10px;
    height: 3em;
    width: 100%;
    font-size: 18px;
    font-weight: bold;
}

.stFileUploader {
    border: 2px dashed #00FFD1;
    padding: 20px;
    border-radius: 15px;
    background-color: #161B22;
}

.result-box {
    padding: 20px;
    border-radius: 15px;
    background-color: #161B22;
    color: white;
    text-align: center;
    font-size: 20px;
    margin-top: 20px;
}

</style>
""", unsafe_allow_html=True)

# Title
st.markdown("<h1>🧠 Brain Tumor Detection System</h1>", unsafe_allow_html=True)

st.markdown(
    "<h3>AI-powered MRI Tumor Detection using YOLOv8</h3>",
    unsafe_allow_html=True
)

st.write("")

# Sidebar
st.sidebar.title("About Project")

st.sidebar.info(
    """
This AI system detects brain tumors from MRI images.

Detected Tumor Types:
- Glioma
- Healthy
- Meningioma
- Pituitary
"""
)

# Load Model
model = YOLO(r"runs/detect/train-2/weights/best.pt")

# Upload Section
uploaded_file = st.file_uploader(
    "📤 Upload MRI Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    col1, col2 = st.columns(2)

    # Open Image
    image = Image.open(uploaded_file)

    with col1:
        st.image(image, caption="Uploaded MRI Image", use_column_width=True)

    # Save temporary image
    temp_image_path = "temp.jpg"
    image.save(temp_image_path)

    # Predict
    results = model.predict(
        source=temp_image_path,
        conf=0.25
    )

    # Save output image
    for result in results:

        result.save(filename="output.jpg")

        boxes = result.boxes

        names = model.names

        with col2:

            output_image = Image.open("output.jpg")

            st.image(
                output_image,
                caption="Detection Output",
                use_column_width=True
            )

            if len(boxes) > 0:

                for box in boxes:

                    cls_id = int(box.cls[0])

                    confidence = float(box.conf[0])

                    tumor_name = names[cls_id]

                    st.markdown(
                        f'''
                        <div class="result-box">
                        ✅ Tumor Type: <b>{tumor_name}</b><br><br>
                        🎯 Confidence: <b>{confidence:.2f}</b>
                        </div>
                        ''',
                        unsafe_allow_html=True
                    )

            else:

                st.warning("No tumor detected.")

    # Remove temporary image
    os.remove(temp_image_path)

# Footer
st.write("")
st.markdown("---")
st.markdown(
    "<center>Developed using YOLOv8 + Streamlit</center>",
    unsafe_allow_html=True
)
