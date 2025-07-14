import cv2
import dlib
import numpy as np
import os
import mediapipe as mp


# Check if FER is available
try:
    from fer import FER
    FER_AVAILABLE = True
except ImportError:
    FER_AVAILABLE = False

# Load models
predictor_path = os.path.join(os.path.dirname(__file__), "shape_predictor_68_face_landmarks.dat")
face_detector = dlib.get_frontal_face_detector()
landmark_predictor = dlib.shape_predictor(predictor_path)

def validate_passport_photo(image_path, age=None):
    img = cv2.imread(image_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape

    results = {}
    score = 0
    score_breakdown = {}

    # Children/babies handling
    is_child = False
    if age is not None:
        if age <= 9:
            is_child = True
        if age <= 5:
            is_baby = True
        else:
            is_baby = False
    else:
        is_baby = False

    # Detect face
    faces = face_detector(gray)
    if len(faces) != 1:
        results['Face Count'] = f"❌ {len(faces)} faces detected (must be 1)"
        score_breakdown['Face Detection'] = 0
        results['Total Score'] = score
        results['Breakdown'] = score_breakdown
        return results

    face = faces[0]
    x, y, x1, y1 = face.left(), face.top(), face.right(), face.bottom()
    results['Face Detected'] = "✅ One face detected"
    score += 5
    score_breakdown['Face Detection'] = 5

    # Check for other faces (24)
    if len(faces) > 1:
        results['Multiple Faces'] = "❌ Other faces detected"
        score_breakdown['Other Faces'] = 0
    else:
        results['Multiple Faces'] = "✅ Only one face"
        score += 2
        score_breakdown['Other Faces'] = 2

    # Landmarks
    shape = landmark_predictor(gray, face)
    landmarks = np.array([(p.x, p.y) for p in shape.parts()])

    # 12 - Pose (roll/pitch/yaw approximation via eyes and nose symmetry)
    eye_delta_y = abs(landmarks[36][1] - landmarks[45][1])
    eye_delta_x = abs(landmarks[36][0] - landmarks[45][0])
    if eye_delta_x == 0:
        angle = 90
    else:
        angle = np.degrees(np.arctan2(eye_delta_y, eye_delta_x))
    results['Roll Estimate'] = f"{angle:.2f}°"
    if angle < 15:
        results['Pose Valid'] = "✅"
        score += 5
        score_breakdown['Pose'] = 5
    else:
        results['Pose Valid'] = "❌ Excessive roll"
        score_breakdown['Pose'] = 0

    # 11, 15, 16 - Background variation and shadows
    face_mask = np.zeros_like(gray)
    cv2.rectangle(face_mask, (x, y), (x1, y1), 255, -1)
    background = cv2.bitwise_and(gray, gray, mask=cv2.bitwise_not(face_mask))
    # bg_std = np.std(background[background > 0])
    # results['Background STD'] = f"{bg_std:.2f}"
    # if bg_std < 30:
    #     results['Background Uniform'] = "✅"
    #     score += 5
    #     score_breakdown['Background'] = 5
    # else:
    #     results['Background Uniform'] = "❌ Background too varied or shadowed"
    #     score_breakdown['Background'] = 0

    # 13 - Flash reflection on skin (check bright spots)
    bright_spots = np.sum(gray[y:y1, x:x1] > 240)
    results['Bright Spots on Skin'] = bright_spots
    if bright_spots < 50:
        results['No Flash Reflection'] = "✅"
        score += 3
        score_breakdown['Skin Flash'] = 3
    else:
        results['No Flash Reflection'] = "❌ Flash glare on skin"
        score_breakdown['Skin Flash'] = 0

    # 14 - Red eyes (check if pupils exist and are red)
    img_color = cv2.imread(image_path)
    red_eye_pixels = 0
    total_eye_pixels = 0
    hsv_img = cv2.cvtColor(img_color, cv2.COLOR_BGR2HSV)

    for (start, end) in [(36, 42), (42, 48)]:  # Left and right eye landmarks
        eye_pts = landmarks[start:end]
        x_eye, y_eye, w_eye, h_eye = cv2.boundingRect(np.array(eye_pts))
        eye_roi = hsv_img[y_eye:y_eye + h_eye, x_eye:x_eye + w_eye]
        mask1 = cv2.inRange(eye_roi, (0, 50, 50), (10, 255, 255))
        mask2 = cv2.inRange(eye_roi, (160, 50, 50), (180, 255, 255))
        red_mask = cv2.bitwise_or(mask1, mask2)
        red_eye_pixels += cv2.countNonZero(red_mask)
        total_eye_pixels += red_mask.size

    red_ratio = red_eye_pixels / total_eye_pixels if total_eye_pixels else 0
    results['Red Eye Ratio'] = f"{red_ratio:.4f}"
    if red_ratio < 0.01:
        results['Red Eye Check'] = "✅ No red eye detected"
        score += 2
        score_breakdown['Red Eye'] = 2
    
    else:
        results['Red Eye Check'] = "❌ Red eye detected"
        score_breakdown['Red Eye'] = 0

    # 17–20 - Basic glasses analysis using brightness in eye region
    glasses_issues = []
    for (start, end) in [(36, 42), (42, 48)]:
        eye_pts = landmarks[start:end]
        x_eye, y_eye, w_eye, h_eye = cv2.boundingRect(np.array(eye_pts))
        eye_patch = gray[y_eye:y_eye + h_eye, x_eye:x_eye + w_eye]
        glare_pixels = np.sum(eye_patch > 240)
        if glare_pixels > 0.1 * eye_patch.size:
            glasses_issues.append("Glare")
        mean_intensity = np.mean(eye_patch)
        if mean_intensity < 50:
            glasses_issues.append("Dark Tint")

    if not glasses_issues:
        results['Glasses Check'] = "✅ No glare or tint detected"
        score += 3
        score_breakdown['Glasses'] = 3
    else:
        results['Glasses Check'] = f"❌ Issues: {', '.join(glasses_issues)}"
        score_breakdown['Glasses'] = 0

    # 21–22 - Hat/cap/veil detection based on forehead occlusion
    forehead_y = min(landmarks[19][1], landmarks[24][1])
    forehead_strip = gray[forehead_y-20:forehead_y, x:x1] if forehead_y > 20 else gray[0:forehead_y, x:x1]
    dark_forehead_ratio = np.sum(forehead_strip < 60) / forehead_strip.size if forehead_strip.size else 1
    results['Forehead Cover Ratio'] = f"{dark_forehead_ratio:.4f}"
    if dark_forehead_ratio < 0.5:
        results['Head Cover Check'] = "✅ No hat/cap/veil detected"
        score += 2
        score_breakdown['Head Cover'] = 2
    else:
        results['Head Cover Check'] = "❌ Possible head cover or veil"
        score_breakdown['Head Cover'] = 0

    # 23 - Mouth open detection (distance between lips)
    mouth_open = landmarks[66][1] - landmarks[62][1]
    results['Mouth Open Distance'] = mouth_open
    if mouth_open < 6:
        results['Mouth Closed'] = "✅"
        score += 2
        score_breakdown['Mouth'] = 2
    else:
        results['Mouth Closed'] = "❌ Mouth possibly open"
        score_breakdown['Mouth'] = 0

    # 25 - Expression check (simple smile detection using mouth corners)
    mouth_width = np.linalg.norm(landmarks[48] - landmarks[54])
    mouth_height = np.linalg.norm(landmarks[62] - landmarks[66])
    smile_ratio = mouth_width / (mouth_height + 1e-6)
    results['Smile Ratio'] = f"{smile_ratio:.2f}"
    if smile_ratio < 5:
        results['Expression Natural'] = "✅"
        score += 2
        score_breakdown['Expression'] = 2
    else:
        results['Expression Natural'] = "❌ Possibly smiling"
        score_breakdown['Expression'] = 0

    # Expression classification using FER
    try:
        from fer import FER
        detector = FER(mtcnn=True)
        emotion = detector.top_emotion(img_color)
        if emotion and emotion[0] == 'neutral':
            results['Expression Classifier'] = "✅ Neutral"
            score += 1
            score_breakdown['Expression Classifier'] = 1
        else:
            results['Expression Classifier'] = f"❌ Detected: {emotion[0] if emotion else 'None'}"
            score_breakdown['Expression Classifier'] = 0
    except Exception as e:
        results['Expression Classifier'] = f"⏭️ FER model error: {e}"
        score_breakdown['Expression Classifier'] = 0
    else:
        results['Expression Natural'] = "❌ Possibly smiling"
        score_breakdown['Expression'] = 0
        
    # --- Additional Checks ---
    # Face Centering
    face_center_x = (x + x1) / 2
    face_center_y = (y + y1) / 2
    img_center_x = w / 2
    img_center_y = h / 2
    center_offset_x = abs(face_center_x - img_center_x) / w
    center_offset_y = abs(face_center_y - img_center_y) / h
    if center_offset_x < 0.1 and center_offset_y < 0.1:
        results['Face Centered'] = "✅ Face is centered"
        score += 2
        score_breakdown['Face Centering'] = 2
    else:
        results['Face Centered'] = f"❌ Face not centered (offset: {center_offset_x:.2f}, {center_offset_y:.2f})"
        score_breakdown['Face Centering'] = 0

    # Face Size (Height as % of Image)
    face_height = y1 - y
    face_height_ratio = face_height / h
    results['Face Height Ratio'] = f"{face_height_ratio:.2f}"
    if 0.7 <= face_height_ratio <= 0.8:
        results['Face Size'] = "✅ Face size within 70-80% of image height"
        score += 2
        score_breakdown['Face Size'] = 2
    elif 0.55 <= face_height_ratio < 0.7:
        results['Face Size'] = "⚠️ Face size slightly small (55-70%)"
        score += 1
        score_breakdown['Face Size'] = 1
    elif 0.8 < face_height_ratio <= 0.9:
        results['Face Size'] = "⚠️ Face size slightly large (80-90%)"
        score += 1
        score_breakdown['Face Size'] = 1
    else:
        results['Face Size'] = "❌ Face size out of range"
        score_breakdown['Face Size'] = 0

    # Focus (Sharpness)
    face_img = gray[y:y1, x:x1]
    laplacian_var = cv2.Laplacian(face_img, cv2.CV_64F).var()
    results['Focus (Laplacian Var)'] = f"{laplacian_var:.2f}"
    if laplacian_var > 100:
        results['Focus'] = "✅ Sharp image"
        score += 2
        score_breakdown['Focus'] = 2
    elif laplacian_var > 50:
        results['Focus'] = "⚠️ Slightly blurry"
        score += 1
        score_breakdown['Focus'] = 1
    else:
        results['Focus'] = "❌ Blurry image"
        score_breakdown['Focus'] = 0

    # Contrast
    face_contrast = np.std(face_img)
    results['Face Contrast (STD)'] = f"{face_contrast:.2f}"
    if face_contrast > 40:
        results['Contrast'] = "✅ Good contrast"
        score += 2
        score_breakdown['Contrast'] = 2
    elif face_contrast > 25:
        results['Contrast'] = "⚠️ Low contrast"
        score += 1
        score_breakdown['Contrast'] = 1
    else:
        results['Contrast'] = "❌ Very low contrast"
        score_breakdown['Contrast'] = 0

    # Resolution
    img_h, img_w = img.shape[:2]
    results['Resolution'] = f"{img_w}x{img_h}"
    # if img_w >= 600 and img_h >= 750:
    #     results['Resolution Check'] = "✅ Sufficient resolution"
    #     score += 1
    #     score_breakdown['Resolution'] = 1
    # else:
    #     results['Resolution Check'] = "❌ Low resolution"
    #     score_breakdown['Resolution'] = 0
    if img_w >= 826 and img_h >= 1063:
      results['Resolution Check'] = "✅ Sufficient resolution (meets 600dpi for 35x45mm)"
      score += 1
      score_breakdown['Resolution'] = 1
    else:
      results['Resolution Check'] = "❌ Low resolution (below 600dpi for 35x45mm)"
      score_breakdown['Resolution'] = 0

    # --- New Checks ---
    # 1. Shadow Detection (on Face and Background)
    # Face shadow: check for large dark regions on face
    face_img = gray[y:y1, x:x1]
    shadow_pixels = np.sum(face_img < 50)
    shadow_ratio = shadow_pixels / face_img.size
    results['Face Shadow Ratio'] = f"{shadow_ratio:.2f}"
    if shadow_ratio < 0.1:
        results['Face Shadow'] = "✅ No strong shadows on face"
        score += 1
        score_breakdown['Face Shadow'] = 1
    else:
        results['Face Shadow'] = "❌ Strong shadows on face"
        score_breakdown['Face Shadow'] = 0
    # Background shadow: check for dark regions in background
    bg_shadow_pixels = np.sum(background[background > 0] < 50)
    bg_shadow_ratio = bg_shadow_pixels / (background[background > 0].size + 1e-6)
    results['Background Shadow Ratio'] = f"{bg_shadow_ratio:.2f}"
    if bg_shadow_ratio < 0.1:
        results['Background Shadow'] = "✅ No strong shadows on background"
        score += 1
        score_breakdown['Background Shadow'] = 1
    else:
        results['Background Shadow'] = "❌ Strong shadows on background"
        score_breakdown['Background Shadow'] = 0

    # 2. Background Color and Pattern
    bg_pixels = background[background > 0]
    bg_mean = np.mean(bg_pixels) if bg_pixels.size else 0
    bg_std = np.std(bg_pixels) if bg_pixels.size else 0
    results['Background Mean'] = f"{bg_mean:.2f}"
    # Check for bright, neutral background
    if 180 < bg_mean < 255:
        results['Background Brightness'] = "✅ Bright background"
        score += 1
        score_breakdown['Background Brightness'] = 1
    else:
        results['Background Brightness'] = "❌ Background not bright enough"
        score_breakdown['Background Brightness'] = 0
    # Pattern: check for edges in background
    bg_edges = cv2.Canny(background, 50, 150)
    edge_density = np.sum(bg_edges > 0) / (bg_edges.size + 1e-6)
    results['Background Edge Density'] = f"{edge_density:.4f}"
    if edge_density < 0.01:
        results['Background Pattern'] = "✅ No pattern detected"
        score += 1
        score_breakdown['Background Pattern'] = 1
    else:
        results['Background Pattern'] = "❌ Patterned background"
        score_breakdown['Background Pattern'] = 0

    # 3. Color Balance / Skin Tone
    img_ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    face_ycrcb = img_ycrcb[y:y1, x:x1]
    cr = face_ycrcb[:, :, 1]
    cb = face_ycrcb[:, :, 2]
    skin_mask = cv2.inRange(face_ycrcb, (0, 133, 77), (255, 173, 127))
    skin_ratio = np.sum(skin_mask > 0) / (skin_mask.size + 1e-6)
    results['Skin Pixel Ratio'] = f"{skin_ratio:.2f}"
    if skin_ratio > 0.5:
        results['Skin Tone'] = "✅ Natural skin tone detected"
        score += 1
        score_breakdown['Skin Tone'] = 1
    else:
        results['Skin Tone'] = "❌ Unnatural skin tone"
        score_breakdown['Skin Tone'] = 0

    # 4. Head Pose (Yaw/Pitch)
    # Use landmarks: nose, eyes, chin
    left_eye = landmarks[36]
    right_eye = landmarks[45]
    nose = landmarks[30]
    chin = landmarks[8]
    # Yaw: horizontal offset of nose from midpoint between eyes
    eye_mid_x = (left_eye[0] + right_eye[0]) / 2
    yaw = (nose[0] - eye_mid_x) / (right_eye[0] - left_eye[0] + 1e-6)
    results['Yaw Estimate'] = f"{yaw:.2f}"
    if abs(yaw) < 0.2:
        results['Yaw Valid'] = "✅"
        score += 1
        score_breakdown['Yaw'] = 1
    else:
        results['Yaw Valid'] = "❌ Excessive yaw"
        score_breakdown['Yaw'] = 0
    # Pitch: vertical offset of nose from midpoint between eyes and chin
    eye_chin_mid_y = (eye_mid_x + chin[1]) / 2
    pitch = (nose[1] - eye_chin_mid_y) / (chin[1] - eye_mid_x + 1e-6)
    results['Pitch Estimate'] = f"{pitch:.2f}"
    if abs(pitch) < 0.2:
        results['Pitch Valid'] = "✅"
        score += 1
        score_breakdown['Pitch'] = 1
    else:
        results['Pitch Valid'] = "❌ Excessive pitch"
        score_breakdown['Pitch'] = 0

    # 5. Direct Gaze (Pupil Centering)
    # Use eye regions to estimate pupil position
    def get_pupil_offset(eye_pts):
        x_eye, y_eye, w_eye, h_eye = cv2.boundingRect(np.array(eye_pts))
        eye_roi = gray[y_eye:y_eye + h_eye, x_eye:x_eye + w_eye]
        min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(eye_roi)
        pupil_x = max_loc[0]
        center_x = w_eye // 2
        return abs(pupil_x - center_x) / (w_eye + 1e-6)
    left_pupil_offset = get_pupil_offset(landmarks[36:42])
    right_pupil_offset = get_pupil_offset(landmarks[42:48])
    results['Left Pupil Offset'] = f"{left_pupil_offset:.2f}"
    results['Right Pupil Offset'] = f"{right_pupil_offset:.2f}"
    if left_pupil_offset < 0.3 and right_pupil_offset < 0.3:
        results['Direct Gaze'] = "✅ Looking at camera"
        score += 1
        score_breakdown['Direct Gaze'] = 1
    else:
        results['Direct Gaze'] = "❌ Not looking directly at camera"
        score_breakdown['Direct Gaze'] = 0

    # 6. Hair Over Eyes
    # Check for non-skin pixels over eye region
    def hair_over_eye(eye_pts):
        x_eye, y_eye, w_eye, h_eye = cv2.boundingRect(np.array(eye_pts))
        eye_roi = img[y_eye:y_eye + h_eye, x_eye:x_eye + w_eye]
        hsv_eye = cv2.cvtColor(eye_roi, cv2.COLOR_BGR2HSV)
        # Hair is usually darker and less saturated than skin
        hair_mask = cv2.inRange(hsv_eye, (0, 0, 0), (180, 255, 60))
        hair_ratio = np.sum(hair_mask > 0) / (hair_mask.size + 1e-6)
        return hair_ratio
    left_hair = hair_over_eye(landmarks[36:42])
    right_hair = hair_over_eye(landmarks[42:48])
    results['Left Eye Hair Ratio'] = f"{left_hair:.2f}"
    results['Right Eye Hair Ratio'] = f"{right_hair:.2f}"
    if left_hair < 0.2 and right_hair < 0.2:
        results['Hair Over Eyes'] = "✅ Eyes not covered by hair"
        score += 1
        score_breakdown['Hair Over Eyes'] = 1
    else:
        results['Hair Over Eyes'] = "❌ Hair covers eyes"
        score_breakdown['Hair Over Eyes'] = 0

    # 7. Frame Over Eyes
    # Use edge detection in eye region to find frame lines
    def frame_over_eye(eye_pts):
        x_eye, y_eye, w_eye, h_eye = cv2.boundingRect(np.array(eye_pts))
        eye_roi = gray[y_eye:y_eye + h_eye, x_eye:x_eye + w_eye]
        edges = cv2.Canny(eye_roi, 100, 200)
        edge_density = np.sum(edges > 0) / (edges.size + 1e-6)
        return edge_density
    left_frame = frame_over_eye(landmarks[36:42])
    right_frame = frame_over_eye(landmarks[42:48])
    results['Left Eye Frame Edge Density'] = f"{left_frame:.2f}"
    results['Right Eye Frame Edge Density'] = f"{right_frame:.2f}"
    if left_frame < 0.15 and right_frame < 0.15:
        results['Frame Over Eyes'] = "✅ No frame covering eyes"
        score += 1
        score_breakdown['Frame Over Eyes'] = 1
    else:
        results['Frame Over Eyes'] = "❌ Frame may cover eyes"
        score_breakdown['Frame Over Eyes'] = 0

    # 8. Creases/Spots/Pixelation
    # Creases/spots: abrupt lines or small dark/light spots
    img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # Use high-pass filter to find abrupt changes
    hp = cv2.Laplacian(img_gray, cv2.CV_64F)
    hp_std = np.std(hp)
    results['High-pass STD'] = f"{hp_std:.2f}"
    if hp_std < 30:
        results['Creases/Spots'] = "✅ No visible creases or spots"
        score += 1
        score_breakdown['Creases/Spots'] = 1
    else:
        results['Creases/Spots'] = "❌ Possible creases or spots"
        score_breakdown['Creases/Spots'] = 0
    # Pixelation: check for blocky artifacts (low high-frequency content)
    fft = np.fft.fft2(img_gray)
    fft_shift = np.fft.fftshift(fft)
    magnitude_spectrum = 20 * np.log(np.abs(fft_shift) + 1)
    high_freq = magnitude_spectrum[int(h/4):int(3*h/4), int(w/4):int(3*w/4)]
    high_freq_mean = np.mean(high_freq)
    results['High-Freq Mean'] = f"{high_freq_mean:.2f}"
    if high_freq_mean > 2:
        results['Pixelation'] = "✅ No pixelation detected"
        score += 1
        score_breakdown['Pixelation'] = 1
    else:
        results['Pixelation'] = "❌ Possible pixelation"
        score_breakdown['Pixelation'] = 0

    # 9. Children/Babies Handling (relaxed checks)
    if is_child:
        # Relax face size and centering
        if 0.5 <= face_height_ratio <= 0.8:
            results['Child Face Size'] = "✅ Child face size OK"
            score += 1
            score_breakdown['Child Face Size'] = 1
        else:
            results['Child Face Size'] = "❌ Child face size out of range"
            score_breakdown['Child Face Size'] = 0
        # For babies, relax mouth/eyes/centering
        if is_baby:
            results['Baby Relaxed Checks'] = "✅ Baby: relaxed mouth/eyes/centering checks"
            score += 1
            score_breakdown['Baby Relaxed'] = 1

    # --- HEAD POSITION AND FACIAL EXPRESSION ICAO LOGIC ---
    # For children 5 and under, skip expression, gaze, and centering checks
    skip_expression_gaze_centering = False
    if age is not None and age <= 5:
        skip_expression_gaze_centering = True

    # --- HEAD POSITION SUMMARY ---
    head_position_ok = False
    if (abs(angle) < 15) and ('Yaw Valid' in results and results['Yaw Valid'] == '✅') and ('Pitch Valid' in results and results['Pitch Valid'] == '✅'):
        results['Head Position'] = '✅ Portrait style (not tilted or turned)'
        head_position_ok = True
    else:
        results['Head Position'] = '❌ Not portrait style (tilted or turned)'

    # --- FACE SIZE FOR CHILDREN ---
    # If DPI is not known, use image height as proxy (assume 600dpi, 35x45mm passport photo)
    # 1mm ≈ 23.62 pixels at 600dpi
    mm_to_px = 23.62
    face_height_mm = (y1 - y) / mm_to_px
    results['Face Height (mm, approx)'] = f"{face_height_mm:.1f}mm"
    if is_child:
        # For children 9 and under: 22–36mm (reject if <17mm or >40mm)
        if face_height_mm < 17 or face_height_mm > 40:
            results['Child Face Size ICAO'] = '❌ Face height out of ICAO range for children (17–40mm)'
            score_breakdown['Child Face Size ICAO'] = 0
        elif 22 <= face_height_mm <= 36:
            results['Child Face Size ICAO'] = '✅ Face height within ICAO range for children (22–36mm)'
            score += 2
            score_breakdown['Child Face Size ICAO'] = 2
        else:
            results['Child Face Size ICAO'] = '⚠️ Face height borderline for children (17–22mm or 36–40mm)'
            score += 1
            score_breakdown['Child Face Size ICAO'] = 1

    # --- NEUTRAL EXPRESSION CHECK ---
    if not skip_expression_gaze_centering:
        # Use FER if available, else fallback to smile/mouth
        neutral_expression = False
        fer_result = None
        if FER_AVAILABLE:
            try:
                detector = FER(mtcnn=True)
                emotion = detector.top_emotion(img_color)
                fer_result = emotion
                if emotion and emotion[0] == 'neutral':
                    results['Neutral Expression'] = '✅ Neutral (FER)'
                    score += 2
                    score_breakdown['Neutral Expression'] = 2
                    neutral_expression = True
                else:
                    results['Neutral Expression'] = f"❌ Not neutral (FER: {emotion[0] if emotion else 'None'})"
                    score_breakdown['Neutral Expression'] = 0
            except Exception as e:
                results['Neutral Expression'] = f"⏭️ FER model error: {e}"
                score_breakdown['Neutral Expression'] = 0
        else:
            results['Neutral Expression'] = '⏭️ FER not available, using fallback.'
            score_breakdown['Neutral Expression'] = 0
        # Fallback: smile ratio and mouth closed
        if not neutral_expression:
            if smile_ratio < 5 and results.get('Mouth Closed', '').startswith('✅'):
                results['Neutral Expression (Fallback)'] = '✅ Neutral (no smile, mouth closed)'
                score += 1
                score_breakdown['Neutral Expression (Fallback)'] = 1
            else:
                results['Neutral Expression (Fallback)'] = '❌ Not neutral (smile or mouth open)'
                score_breakdown['Neutral Expression (Fallback)'] = 0
    else:
        results['Neutral Expression'] = '⏭️ Not required for children 5 and under'
        score_breakdown['Neutral Expression'] = 1

    # --- DIRECT GAZE AND CENTERING SKIP FOR BABIES ---
    if skip_expression_gaze_centering:
        results['Direct Gaze'] = '⏭️ Not required for children 5 and under'
        results['Face Centered'] = '⏭️ Not required for children 5 and under'

    # Append total score
    results['Total Score'] = score
    results['Breakdown'] = score_breakdown

    return results
    
mp_face_mesh = mp.solutions.face_mesh
mp_face_detection = mp.solutions.face_detection

def validate_passport_photo_mediapipe(image_path):
    img = cv2.imread(image_path)
    h, w, _ = img.shape

    results = {}
    score = 0
    score_breakdown = {}

    with mp_face_detection.FaceDetection(model_selection=1, min_detection_confidence=0.7) as face_detection:
        result = face_detection.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

        if not result.detections or len(result.detections) != 1:
            results['Face Detection'] = "❌ Not exactly one face detected"
            return results
        else:
            results['Face Detection'] = "✅ One face detected"
            score += 5
            score_breakdown['Face Detection'] = 5

    with mp_face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1, refine_landmarks=True) as face_mesh:
        mesh_results = face_mesh.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

        if not mesh_results.multi_face_landmarks:
            results['Landmarks'] = "❌ Failed to detect landmarks"
            return results
        else:
            face_landmarks = mesh_results.multi_face_landmarks[0]
            landmarks = face_landmarks.landmark

            # Pose check (Roll/Pitch/Yaw)
            left_eye = landmarks[33]
            right_eye = landmarks[263]
            nose_tip = landmarks[1]
            
            dx = (right_eye.x - left_eye.x) * w
            dy = (right_eye.y - left_eye.y) * h
            roll = np.degrees(np.arctan2(dy, dx))
            results['Roll Angle'] = f"{roll:.2f}°"
            if abs(roll) < 15:
                results['Pose Valid'] = "✅"
                score += 3
                score_breakdown['Pose'] = 3
            else:
                results['Pose Valid'] = "❌ Excessive roll"
                score_breakdown['Pose'] = 0

            # Mouth open
            top_lip = landmarks[13].y * h
            bottom_lip = landmarks[14].y * h
            mouth_open = bottom_lip - top_lip
            results['Mouth Open Distance'] = f"{mouth_open:.2f}px"
            if mouth_open > 10:
                results['Mouth Closed'] = "❌ Possibly open"
                score_breakdown['Mouth'] = 0
            else:
                results['Mouth Closed'] = "✅"
                score += 2
                score_breakdown['Mouth'] = 2

            # Smile ratio
            mouth_width = np.linalg.norm(
                [(landmarks[61].x - landmarks[291].x) * w,
                 (landmarks[61].y - landmarks[291].y) * h])
            mouth_height = np.linalg.norm(
                [(landmarks[13].x - landmarks[14].x) * w,
                 (landmarks[13].y - landmarks[14].y) * h])
            smile_ratio = mouth_width / (mouth_height + 1e-6)
            results['Smile Ratio'] = f"{smile_ratio:.2f}"
            if smile_ratio < 5:
                results['Expression Natural'] = "✅"
                score += 1
                score_breakdown['Smile'] = 1
            else:
                results['Expression Natural'] = "❌ Possibly smiling"
                score_breakdown['Smile'] = 0

            # Eyes open/closed
            eye_aspect_ratio = lambda p1, p2, p3, p4, p5, p6: (
                np.linalg.norm([landmarks[p2].x - landmarks[p6].x, landmarks[p2].y - landmarks[p6].y]) +
                np.linalg.norm([landmarks[p3].x - landmarks[p5].x, landmarks[p3].y - landmarks[p5].y])) / (
                2.0 * np.linalg.norm([landmarks[p1].x - landmarks[p4].x, landmarks[p1].y - landmarks[p4].y]) + 1e-6)

            left_ear = eye_aspect_ratio(33, 159, 158, 133, 153, 144)
            right_ear = eye_aspect_ratio(362, 386, 385, 263, 380, 373)
            results['Left EAR'] = f"{left_ear:.2f}"
            results['Right EAR'] = f"{right_ear:.2f}"
            if left_ear > 0.2 and right_ear > 0.2:
                results['Eyes Open'] = "✅"
                score += 2
                score_breakdown['Eyes'] = 2
            else:
                results['Eyes Open'] = "❌ Possibly closed"
                score_breakdown['Eyes'] = 0

            # TODO: Hair across eyes, shadows, background uniformity, glare, veil, glasses detection etc. would require OpenCV and heuristic logic.

    results['Total Score'] = score
    results['Breakdown'] = score_breakdown
    return results
    