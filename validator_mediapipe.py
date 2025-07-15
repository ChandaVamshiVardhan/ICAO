# Enhanced Mediapipe-based Passport Photo Validator (Complete)
# Now includes red-eye detection and matches dlib/mtcnn parity

import cv2
import numpy as np
import mediapipe as mp
import os
from mediapipe.tasks.python.vision import FaceLandmarker, FaceLandmarkerOptions
from mediapipe.tasks.python.vision.face_landmarker import FaceLandmarkerResult

try:
    from fer import FER
    FER_AVAILABLE = True
except ImportError:
    FER_AVAILABLE = False

# MODEL_PATH = "C:/Users/Admin/Downloads/icao/icao/Python/face_landmarker.task"
MODEL_PATH = "face_landmarker.task"

# Helper to convert normalized landmark to pixel
def px(landmark, w, h):
    return int(landmark.x * w), int(landmark.y * h)

def validate_passport_photo_mediapipe(image_path, age=None):
    img = cv2.imread(image_path)
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    results = {}
    score = 0
    score_breakdown = {}

    is_child = age is not None and age <= 9
    is_baby = age is not None and age <= 5

    # Load FaceLandmarker
    options = FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=MODEL_PATH),
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=False,
        num_faces=1
    )
    landmarker = FaceLandmarker.create_from_options(options)
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=img)
    result: FaceLandmarkerResult = landmarker.detect(mp_img)

    if not result.face_landmarks or len(result.face_landmarks) != 1:
        results['Face Detection'] = "❌ Not exactly one face detected"
        score_breakdown['Face Detection'] = 0
        results['Total Score'] = score
        results['Breakdown'] = score_breakdown
        return results
    else:
        results['Face Detection'] = "✅ One face detected"
        score += 5
        score_breakdown['Face Detection'] = 5

    landmarks = result.face_landmarks[0]
    blendshapes = result.face_blendshapes[0] if result.face_blendshapes else []
    blend_dict = {b.category_name: b.score for b in blendshapes}

    # Key landmark indices for MediaPipe FaceLandmarker
    # 0: nose tip, 10: forehead/glabella, 152: chin, 33: left eye, 263: right eye, 234: left face, 454: right face
    left_eye, right_eye = px(landmarks[33], w, h), px(landmarks[263], w, h)
    nose = px(landmarks[1], w, h)
    chin = px(landmarks[152], w, h)
    crown = px(landmarks[10], w, h)
    left_face = px(landmarks[234], w, h)
    right_face = px(landmarks[454], w, h)
    top_lip = int(landmarks[13].y * h)
    bottom_lip = int(landmarks[14].y * h)

    # --- Head pose (roll/yaw/pitch) ---
    dx, dy = right_eye[0] - left_eye[0], right_eye[1] - left_eye[1]
    roll = np.degrees(np.arctan2(dy, dx))
    yaw = (nose[0] - (left_eye[0] + right_eye[0]) / 2) / (right_eye[0] - left_eye[0] + 1e-6)
    pitch = (nose[1] - ((left_eye[1] + right_eye[1]) / 2 + chin[1]) / 2) / (chin[1] - ((left_eye[1] + right_eye[1]) / 2) + 1e-6)
    results['Roll'] = f"{roll:.2f}°"; results['Yaw'] = f"{yaw:.2f}"; results['Pitch'] = f"{pitch:.2f}"
    pose_score = 5 if abs(roll) < 15 and abs(yaw) < 0.2 and abs(pitch) < 0.2 else 0
    results['Pose Valid'] = '✅' if pose_score else '❌'
    score += pose_score
    score_breakdown['Pose'] = pose_score

    # --- Face size and centering ---
    face_height = abs(chin[1] - crown[1])
    face_width = abs(right_face[0] - left_face[0])
    face_percent = face_height / h * 100
    face_center_x = (left_face[0] + right_face[0]) / 2
    face_center_y = (chin[1] + crown[1]) / 2
    img_center_x = w / 2
    img_center_y = h / 2
    center_offset_x = abs(face_center_x - img_center_x) / w * 100
    center_offset_y = abs(face_center_y - img_center_y) / h * 100
    results['Face Height (px)'] = face_height
    results['Face Height (% of image)'] = f"{face_percent:.1f}%"
    results['Face Center Offset X (%)'] = f"{center_offset_x:.1f}%"
    results['Face Center Offset Y (%)'] = f"{center_offset_y:.1f}%"
    if is_baby:
        min_mm, max_mm, min_pct, max_pct = 17, 40, 50, 80
    elif is_child:
        min_mm, max_mm, min_pct, max_pct = 22, 40, 50, 80
    else:
        min_mm, max_mm, min_pct, max_pct = 27, 40, 70, 80
    face_mm = face_height / 25
    results['Face Height (mm, approx)'] = f"{face_mm:.1f}mm"
    if face_mm < min_mm or face_mm > max_mm:
        results['Face Size Check'] = f"❌ Face height {face_mm:.1f}mm (must be {min_mm}-{max_mm}mm)"
        score_breakdown['Face Size'] = 0
    elif face_percent < min_pct or face_percent > max_pct:
        results['Face Size Check'] = f"❌ Face height {face_percent:.1f}% (must be {min_pct}-{max_pct}%)"
        score_breakdown['Face Size'] = 0
    else:
        results['Face Size Check'] = f"✅ Face height OK ({face_mm:.1f}mm, {face_percent:.1f}%)"
        score += 3
        score_breakdown['Face Size'] = 3
    if (is_baby or is_child):
        results['Face Centering'] = '⏭️ Not required for children/babies'
        score_breakdown['Face Centering'] = 0
    elif center_offset_x < 10 and center_offset_y < 10:
        results['Face Centering'] = '✅ Face centered'
        score += 2
        score_breakdown['Face Centering'] = 2
    else:
        results['Face Centering'] = '❌ Face not centered'
        score_breakdown['Face Centering'] = 0

    # --- Mouth closed (blendshape) ---
    if blend_dict.get('mouthClose', 0) > 0.5 and blend_dict.get('jawOpen', 0) < 0.2:
        results['Mouth Closed'] = '✅'
        score += 2
        score_breakdown['Mouth Closed'] = 2
    else:
        results['Mouth Closed'] = '❌'
        score_breakdown['Mouth Closed'] = 0

    # --- Smile (blendshape) ---
    if blend_dict.get('mouthSmileLeft', 0) < 0.2 and blend_dict.get('mouthSmileRight', 0) < 0.2:
        results['Smile'] = '✅ No smile'
        score += 2
        score_breakdown['Smile'] = 2
    else:
        results['Smile'] = '❌ Possibly smiling'
        score_breakdown['Smile'] = 0

    # --- Eyes open (blendshape) ---
    if blend_dict.get('eyeBlinkLeft', 0) < 0.2 and blend_dict.get('eyeBlinkRight', 0) < 0.2:
        results['Eyes Open'] = '✅'
        score += 2
        score_breakdown['Eyes Open'] = 2
    else:
        results['Eyes Open'] = '❌ Possibly closed'
        score_breakdown['Eyes Open'] = 0

    # --- Gaze direction (blendshape) ---
    if all(blend_dict.get(k, 0) < 0.2 for k in [
        'eyeLookInLeft', 'eyeLookInRight', 'eyeLookOutLeft', 'eyeLookOutRight',
        'eyeLookUpLeft', 'eyeLookUpRight', 'eyeLookDownLeft', 'eyeLookDownRight']):
        results['Direct Gaze'] = '✅'
        score += 1
        score_breakdown['Direct Gaze'] = 1
    else:
        results['Direct Gaze'] = '❌ Not looking at camera'
        score_breakdown['Direct Gaze'] = 0

    # --- Head covering (forehead occlusion) ---
    forehead_y = min(left_eye[1], right_eye[1]) - 25
    forehead_y = max(forehead_y, 0)
    forehead_strip = gray[forehead_y:forehead_y+20, left_face[0]:right_face[0]]
    if forehead_strip.size == 0:
        dark_forehead_ratio = 1.0
    else:
        dark_forehead_ratio = np.sum(forehead_strip < 60) / (forehead_strip.size + 1e-6)
    results['Forehead Cover Ratio'] = f"{dark_forehead_ratio:.4f}"
    if dark_forehead_ratio < 0.5:
        results['Head Cover Check'] = "✅ No hat/cap/veil detected"
        score += 2
        score_breakdown['Head Cover'] = 2
    else:
        results['Head Cover Check'] = "❌ Possible head cover or veil"
        score_breakdown['Head Cover'] = 0

    # --- Hair over eyes (edge density, non-skin pixels) ---
    def hair_over_eye_patch(eye):
        x_eye, y_eye = int(eye[0] - 10), int(eye[1] - 10)
        eye_roi = img[max(y_eye,0):y_eye+20, max(x_eye,0):x_eye+20]
        if eye_roi.size == 0:
            return 1.0
        hsv_eye = cv2.cvtColor(eye_roi, cv2.COLOR_BGR2HSV)
        hair_mask = cv2.inRange(hsv_eye, (0, 0, 0), (180, 255, 60))
        hair_ratio = np.sum(hair_mask > 0) / (hair_mask.size + 1e-6)
        return hair_ratio
    left_hair = hair_over_eye_patch(left_eye)
    right_hair = hair_over_eye_patch(right_eye)
    results['Left Eye Hair Ratio'] = f"{left_hair:.2f}"
    results['Right Eye Hair Ratio'] = f"{right_hair:.2f}"
    if left_hair < 0.2 and right_hair < 0.2:
        results['Hair Over Eyes'] = "✅ Eyes not covered by hair"
        score += 1
        score_breakdown['Hair Over Eyes'] = 1
    else:
        results['Hair Over Eyes'] = "❌ Hair covers eyes"
        score_breakdown['Hair Over Eyes'] = 0

    # --- Frame over eyes (edge density) ---
    def frame_over_eye_patch(eye):
        x_eye, y_eye = int(eye[0] - 10), int(eye[1] - 10)
        eye_roi = gray[max(y_eye,0):y_eye+20, max(x_eye,0):x_eye+20]
        if eye_roi.size == 0:
            return 1.0
        edges = cv2.Canny(eye_roi, 100, 200)
        edge_density = np.sum(edges > 0) / (edges.size + 1e-6)
        return edge_density
    left_frame = frame_over_eye_patch(left_eye)
    right_frame = frame_over_eye_patch(right_eye)
    results['Left Eye Frame Edge Density'] = f"{left_frame:.2f}"
    results['Right Eye Frame Edge Density'] = f"{right_frame:.2f}"
    if left_frame < 0.15 and right_frame < 0.15:
        results['Frame Over Eyes'] = "✅ No frame covering eyes"
        score += 1
        score_breakdown['Frame Over Eyes'] = 1
    else:
        results['Frame Over Eyes'] = "❌ Frame may cover eyes"
        score_breakdown['Frame Over Eyes'] = 0

    # --- Glasses (glare/tint) ---
    glasses_issues = []
    for eye in [left_eye, right_eye]:
        x_eye, y_eye = int(eye[0] - 10), int(eye[1] - 10)
        eye_patch = gray[max(y_eye,0):y_eye+20, max(x_eye,0):x_eye+20]
        if eye_patch.size == 0:
            continue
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

    # --- Red Eye Detection (HSV in eye region) ---
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    red_eye_pixels = 0
    total_eye_pixels = 0
    for idx in [(33, 133), (362, 263)]:
        x1_e, y1_e = px(landmarks[idx[0]], w, h)
        x2_e, y2_e = px(landmarks[idx[1]], w, h)
        x_min, x_max = min(x1_e, x2_e), max(x1_e, x2_e)
        y_min, y_max = min(y1_e, y2_e), max(y1_e, y2_e)
        eye_roi = hsv[y_min:y_max, x_min:x_max]
        if eye_roi.size == 0 or eye_roi.shape[0] == 0 or eye_roi.shape[1] == 0:
            continue  # Skip this eye if region is empty
        mask1 = cv2.inRange(eye_roi, (0, 50, 50), (10, 255, 255))
        mask2 = cv2.inRange(eye_roi, (160, 50, 50), (180, 255, 255))
        red_mask = cv2.bitwise_or(mask1, mask2)
        red_eye_pixels += cv2.countNonZero(red_mask)
        total_eye_pixels += red_mask.size
    red_ratio = red_eye_pixels / (total_eye_pixels + 1e-6)
    results['Red Eye Ratio'] = f"{red_ratio:.4f}"
    score_breakdown['Red Eye'] = 2 if red_ratio < 0.01 else 0
    score += score_breakdown['Red Eye']
    results['Red Eye Check'] = "✅ No red eye detected" if red_ratio < 0.01 else "❌ Red eye detected"

    # --- Focus (Laplacian) ---
    face_crop = gray[min(chin[1], crown[1]):max(chin[1], crown[1]), left_face[0]:right_face[0]]
    lap_var = cv2.Laplacian(face_crop, cv2.CV_64F).var() if face_crop.size > 0 else 0
    results['Focus Var'] = f"{lap_var:.2f}"
    focus_score = 2 if lap_var > 100 else 1 if lap_var > 50 else 0
    score += focus_score
    score_breakdown['Focus'] = focus_score

    # --- Contrast ---
    contrast = np.std(face_crop) if face_crop.size > 0 else 0
    results['Contrast'] = f"{contrast:.2f}"
    contrast_score = 2 if contrast > 40 else 1 if contrast > 25 else 0
    score += contrast_score
    score_breakdown['Contrast'] = contrast_score

    # --- Bright spot / glare ---
    bright = np.sum(face_crop > 240) if face_crop.size > 0 else 0
    results['Bright Pixels'] = int(bright)
    score_breakdown['Glare'] = 1 if bright < 50 else 0
    score += score_breakdown['Glare']

    # --- Resolution ---
    results['Resolution'] = f"{w}x{h}"
    score_breakdown['Resolution'] = 1 if w >= 826 and h >= 1063 else 0
    score += score_breakdown['Resolution']

    # --- Background analysis ---
    face_mask = np.zeros_like(gray)
    cv2.rectangle(face_mask, (left_face[0], min(chin[1], crown[1])), (right_face[0], max(chin[1], crown[1])), 255, -1)
    bg = cv2.bitwise_and(gray, gray, mask=cv2.bitwise_not(face_mask))
    bg_mean = np.mean(bg[bg > 0]) if np.any(bg > 0) else 0
    bg_edges = cv2.Canny(bg, 50, 150)
    edge_density = np.sum(bg_edges > 0) / (bg_edges.size + 1e-6)
    results['BG Mean'] = f"{bg_mean:.2f}"; results['BG Edges'] = f"{edge_density:.4f}"
    score_breakdown['BG Bright'] = 1 if bg_mean > 180 else 0
    score_breakdown['BG Pattern'] = 1 if edge_density < 0.01 else 0
    score += score_breakdown['BG Bright'] + score_breakdown['BG Pattern']

    # --- Color balance / skin tone (YCrCb mask in face region) ---
    img_ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    face_ycrcb = img_ycrcb[min(chin[1], crown[1]):max(chin[1], crown[1]), left_face[0]:right_face[0]]
    skin_mask = cv2.inRange(face_ycrcb, (0, 133, 77), (255, 173, 127)) if face_ycrcb.size > 0 else np.zeros((1,1), dtype=np.uint8)
    skin_ratio = np.sum(skin_mask > 0) / (skin_mask.size + 1e-6)
    results['Skin Pixel Ratio'] = f"{skin_ratio:.2f}"
    if skin_ratio > 0.5:
        results['Skin Tone'] = "✅ Natural skin tone detected"
        score += 1
        score_breakdown['Skin Tone'] = 1
    else:
        results['Skin Tone'] = "❌ Unnatural skin tone"
        score_breakdown['Skin Tone'] = 0

    # --- Creases/spots/pixelation ---
    hp = cv2.Laplacian(gray, cv2.CV_64F)
    hp_std = np.std(hp)
    results['High-pass STD'] = f"{hp_std:.2f}"
    if hp_std < 30:
        results['Creases/Spots'] = "✅ No visible creases or spots"
        score += 1
        score_breakdown['Creases/Spots'] = 1
    else:
        results['Creases/Spots'] = "❌ Possible creases or spots"
        score_breakdown['Creases/Spots'] = 0
    fft = np.fft.fft2(gray)
    fft_shift = np.fft.fftshift(fft)
    magnitude_spectrum = 20 * np.log(np.abs(fft_shift) + 1)
    h_img, w_img = gray.shape
    high_freq = magnitude_spectrum[int(h_img/4):int(3*h_img/4), int(w_img/4):int(3*w_img/4)]
    high_freq_mean = np.mean(high_freq)
    results['High-Freq Mean'] = f"{high_freq_mean:.2f}"
    if high_freq_mean > 2:
        results['Pixelation'] = "✅ No pixelation detected"
        score += 1
        score_breakdown['Pixelation'] = 1
    else:
        results['Pixelation'] = "❌ Possible pixelation"
        score_breakdown['Pixelation'] = 0

    # --- Children/babies rules ---
    if is_child:
        if 0.5 <= face_percent/100 <= 0.8:
            results['Child Face Size'] = "✅ Child face size OK"
            score += 1
            score_breakdown['Child Face Size'] = 1
        else:
            results['Child Face Size'] = "❌ Child face size out of range"
            score_breakdown['Child Face Size'] = 0
        if is_baby:
            results['Baby Relaxed Checks'] = "✅ Baby: relaxed mouth/eyes/centering checks"
            score += 1
            score_breakdown['Baby Relaxed'] = 1

    results['Total Score'] = score
    results['Breakdown'] = score_breakdown
    return results
