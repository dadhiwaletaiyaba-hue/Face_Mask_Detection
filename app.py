# import streamlit as st
# import numpy as np
# from PIL import Image
# import tensorflow as tf
# from tensorflow.keras.models import load_model
# from streamlit_cropper import st_cropper


# st.title("Face Mask Detection Project")
# model = load_model("face-mask-detector.keras")

# option = st.selectbox("Select", ["Image", "Capture"])
# if option == "Image":
#     camera_image = None
#     uploaded_file = st.file_uploader("Upload image", type = ["jpg", "jpeg", "png"])
# else:
#     camera_image = st.camera_input("Capture a photo")
#     uploaded_file = None

#     if camera_image:
#         image = Image.open(camera_image)
#         st.write("Crop the image")
#         cropped_img = st_cropper(
#             image,
#             realtime_update=True,
#             box_color='red',
#             aspect_ratio=(1, 1)    # Free selection
#         )
#         # Resize for CNN
#         cropped_img = cropped_img.resize((150, 150))
#         st.image(cropped_img, caption="Cropped Image")


# if st.button("Detect"):
#     image_to_detect = None
#     if uploaded_file is not None:
#         st.image(uploaded_file)
#         image_to_detect = Image.open(uploaded_file)        
#     elif camera_image is not None:
#         image_to_detect = cropped_img
#     else:
#         st.error("Please upload an image")

#     if image_to_detect is not None:     
#         image_to_detect = image_to_detect.convert("RGB") 
#         img = image_to_detect.resize((150, 150))
#         img_array = np.array(img, dtype=np.float32) / 255.0
#         img_array = np.expand_dims(img_array, axis=0)
#         result = model.predict(img_array)
#         if result[0,0] <= 0.5:
#             st.success("Person is with mask")
#         else:
#             st.error("Person is without mask")







import streamlit as st
import numpy as np
from PIL import Image
from tensorflow.keras.models import load_model
from streamlit_cropper import st_cropper

# ---------------------------------
# Page Configuration
# ---------------------------------
st.set_page_config(
    page_title="😷 Face Mask Detection",
    page_icon="😷",
    layout="centered"
)

# ---------------------------------
# Custom CSS
# ---------------------------------
st.markdown("""
<style>

.main{
    background-color:#F8F9FA;
}

h1{
    color:#0E76A8;
    text-align:center;
}

.stButton>button{
    background-color:#0E76A8;
    color:white;
    border-radius:10px;
    height:50px;
    width:100%;
    font-size:20px;
    font-weight:bold;
}

.stButton>button:hover{
    background-color:#005A87;
    color:white;
}

</style>
""", unsafe_allow_html=True)

# ---------------------------------
# Title
# ---------------------------------
st.markdown("<h1>😷 Face Mask Detection System 🤖</h1>", unsafe_allow_html=True)

st.markdown(
"""
<center>

### 🧠 AI Powered Face Mask Detector

📷 Upload an image or capture one using your camera.

</center>
""",
unsafe_allow_html=True)

st.divider()

# ---------------------------------
# Load Model
# ---------------------------------
model = load_model("face-mask-detector-new.keras")

# ---------------------------------
# Select Input
# ---------------------------------
option = st.selectbox(
    "📂 Select Image Source",
    ["🖼️ Upload Image", "📷 Camera"]
)

uploaded_file = None
camera_image = None

if option == "🖼️ Upload Image":

    uploaded_file = st.file_uploader(
        "📁 Upload Image",
        type=["jpg", "jpeg", "png"]
    )

else:

    camera_image = st.camera_input("📷 Capture Photo")

    if camera_image:

        image = Image.open(camera_image)

        st.info("✂️ Crop the face image")

        cropped_img = st_cropper(
            image,
            realtime_update=True,
            box_color="red",
            aspect_ratio=(1,1)
        )

        cropped_img = cropped_img.resize((150,150))

        st.image(
            cropped_img,
            caption="🖼️ Cropped Image",
            use_container_width=True
        )

st.divider()

# ---------------------------------
# Detect Button
# ---------------------------------
if st.button("🔍 Detect Face Mask"):

    image_to_detect = None

    if uploaded_file is not None:

        image_to_detect = Image.open(uploaded_file)

        st.image(
            image_to_detect,
            caption="📷 Uploaded Image",
            use_container_width=True
        )

    elif camera_image is not None:

        image_to_detect = cropped_img

    else:

        st.warning("⚠️ Please upload or capture an image.")

    if image_to_detect is not None:

        image_to_detect = image_to_detect.convert("RGB")

        img = image_to_detect.resize((150,150))

        img_array = np.array(img, dtype=np.float32)/255.0

        img_array = np.expand_dims(img_array, axis=0)

        result = model.predict(img_array)

        probability = float(result[0][0])

        confidence = max(probability, 1-probability)*100

        st.divider()

        st.subheader("📊 Prediction Result")

        if probability <= 0.5:

            st.markdown(
            f"""
            <div style="
            background-color:#D4EDDA;
            padding:20px;
            border-radius:15px;
            text-align:center;
            border:2px solid green;
            ">
            <h2 style="color:green;">✅ 😷 MASK DETECTED</h2>
            <h3>Confidence: {confidence:.2f}%</h3>
            </div>
            """,
            unsafe_allow_html=True
            )

            st.balloons()

        else:

            st.markdown(
            f"""
            <div style="
            background-color:#F8D7DA;
            padding:20px;
            border-radius:15px;
            text-align:center;
            border:2px solid red;
            ">
            <h2 style="color:red;">❌ 😷 NO MASK DETECTED</h2>
            <h3>Confidence: {confidence:.2f}%</h3>
            </div>
            """,
            unsafe_allow_html=True
            )

            st.snow()

st.divider()

st.markdown(
"""
<center>

Made with ❤️ using Streamlit & TensorFlow

🤖 AI | 😷 Face Mask Detection | 📷 Computer Vision

</center>
""",
unsafe_allow_html=True)
