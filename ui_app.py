import streamlit as st
from validator_module import validate_passport_photo, validate_passport_photo_mediapipe
from PIL import Image
import io
import tempfile

st.set_page_config(page_title="ICAO Passport Photo Validator", layout="centered")

st.title("🛂 ICAO Passport Photo Validator")
st.markdown("Upload a passport-style photo to validate against ICAO standards.")

uploaded = st.file_uploader("Upload Passport Photo", type=['jpg', 'jpeg', 'png', 'jp2', 'bmp'])

if uploaded:
    # Display uploaded image
    img = Image.open(uploaded).convert("RGB")
    st.image(img, caption="Uploaded Image", use_container_width=True)

    # Save to temporary file
    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
        img.save(tmp.name, format='JPEG')
        tmp_path = tmp.name

    # Use session state to store results
    if 'results_classic' not in st.session_state or st.session_state.get('last_file') != uploaded.name:
        st.session_state['results_classic'] = validate_passport_photo(tmp_path)
        #st.session_state['results_mediapipe'] = validate_passport_photo_mediapipe(tmp_path)
        st.session_state['last_file'] = uploaded.name

    st.markdown("### 🔍 Validation Results (Classic - Dlib/OpenCV)")
    for k, v in st.session_state['results_classic'].items():
        st.write(f"**{k}**: {v}")

    #st.markdown("### 🔎 Validation Results (MediaPipe-based)")
    #for k, v in st.session_state['results_mediapipe'].items():
    #    st.write(f"**{k}**: {v}")
