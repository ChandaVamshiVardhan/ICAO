import streamlit as st
from validator_m1 import validate_passport_photo
from validator_mtcnn import validate_passport_photo_mtcnn
from validator_mediapipe import validate_passport_photo_mediapipe
from PIL import Image
import io
import tempfile

st.set_page_config(page_title="ICAO Passport Photo Validator", layout="centered")

st.title("🛂 ICAO Passport Photo Validator")
st.markdown("Upload a passport-style photo to validate against ICAO standards.")

# Add method selection
method = st.selectbox("Choose validation method", ["dlib", "mtcnn", "mediapipe"], index=0)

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
    age = st.number_input("Age of person in photo (leave blank for adult)", min_value=0, max_value=120, value=18)
    cache_key = f"{uploaded.name}_{age}_{method}"
    if 'results' not in st.session_state or st.session_state.get('last_key') != cache_key:
        if method == "dlib":
            st.session_state['results'] = validate_passport_photo(tmp_path, age=age)
        elif method == "mtcnn":
            from validator_mtcnn import validate_passport_photo_mtcnn
            st.session_state['results'] = validate_passport_photo_mtcnn(tmp_path, age=age)
        elif method == "mediapipe":
            st.session_state['results'] = validate_passport_photo_mediapipe(tmp_path, age=age)
        st.session_state['last_key'] = cache_key

    st.markdown(f"### 🔍 Validation Results ({method.upper()})")
    icao_order = [
        # 1. Head Coverings / Uniform
        'Head Cover Check', 'Forehead Cover Ratio',
        # 2. Format
        'Face Detected', 'Face Count', 'Multiple Faces', 'Face Centered', 'Face Centering', 'Face Size', 'Face Height (mm, approx)', 'Child Face Size ICAO', 'Face Height (px)', 'Face Height (% of image)', 'Face Size Check',
        # 3. Focus and Contrast
        'Focus (Laplacian Var)', 'Focus', 'Face Contrast (STD)', 'Contrast', 'Focus Var',
        # 4. Lighting
        'Face Shadow', 'Face Shadow Ratio', 'Background Shadow', 'Background Shadow Ratio',
        'Bright Spots on Skin', 'No Flash Reflection', 'Red Eye Ratio', 'Red Eye Check',
        # 5. Background
        'Background Brightness', 'Background Mean', 'Background Pattern', 'Background Edge Density', 'Background Uniformity', 'Background Uniformity (STD)', 'BG Mean', 'BG Edges',
        # 6. Photo Quality
        'Resolution', 'Resolution Check', 'Skin Tone', 'Skin Pixel Ratio', 'Creases/Spots', 'Pixelation', 'High-pass STD', 'High-Freq Mean',
        # 7. Head Position and Facial Expression
        'Head Position', 'Roll Estimate', 'Yaw Estimate', 'Yaw Valid', 'Pitch Estimate', 'Pitch Valid', 'Roll', 'Yaw', 'Pitch',
        'Neutral Expression', 'Neutral Expression (Fallback)', 'Mouth Closed', 'Mouth Open Distance', 'Mouth Closed (blendshape)',
        'Smile Ratio', 'Expression Natural', 'Expression Classifier', 'Smile',
        # 8. Eyes and Line of Sight
        'Direct Gaze', 'Left Pupil Offset', 'Right Pupil Offset', 'Hair Over Eyes', 'Left Eye Hair Ratio', 'Right Eye Hair Ratio', 'Frame Over Eyes', 'Left Eye Frame Edge Density', 'Right Eye Frame Edge Density', 'Eyes Open',
        # 9. Glasses
        'Glasses Check',
        # 10. Children
        'Baby Relaxed Checks'
    ]

    shown_keys = set()
    for k in icao_order:
        if k in st.session_state['results']:
            st.write(f"**{k}**: {st.session_state['results'][k]}")
            shown_keys.add(k)

    # Show any other results under 'Other Checks'
    other_keys = [k for k in st.session_state['results'] if k not in shown_keys]
    if other_keys:
        st.markdown('### 📝 Other Checks')
        for k in other_keys:
            st.write(f"**{k}**: {st.session_state['results'][k]}")
