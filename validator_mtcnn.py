# MTCNN-based Passport Photo Validator (Aligned with Dlib)
# Performs full ICAO/ISO checks with unified scoring and result fields

import cv2
import numpy as np
import os
from mtcnn.mtcnn import MTCNN

try:
    from fer import FER
    FER_AVAILABLE = True
except ImportError:
    FER_AVAILABLE = False


def validate_passport_photo_mtcnn(image_path, age=None):
    img = cv2.imread(image_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    results = {}
    score = 0
    score_breakdown = {}

    is_child = age is not None and age <= 9
    is_baby = age is not None and age <= 5

    detector = MTCNN()
    faces = detector.detect_faces(img)

    if len(faces) != 1:
        results['Face Count'] = f"❌ {len(faces)} faces detected (must be 1)"
        score_breakdown['Face Detection'] = 0
        results['Total Score'] = score
        results['Breakdown'] = score_breakdown
        return results

    results['Face Count'] = "✅ One face detected"
    score += 5
    score_breakdown['Face Detection'] = 5

    face = faces[0]
    x, y, w_box, h_box = face['box']
    x1, y1 = x + w_box, y + h_box

    # --- Face size as % of image height (ICAO/ISO) ---
    face_height = h_box
    face_percent = face_height / h * 100
    results['Face Height (px)'] = face_height
    results['Face Height (% of image)'] = f"{face_percent:.1f}%"
    # ICAO: 70-80% (32-36mm), reject <27mm or >40mm
    # Children 9 and under: 50-80% (22-36mm), reject <17mm or >40mm
    if is_baby:
        min_mm, max_mm, min_pct, max_pct = 17, 40, 50, 80
    elif is_child:
        min_mm, max_mm, min_pct, max_pct = 22, 40, 50, 80
    else:
        min_mm, max_mm, min_pct, max_pct = 27, 40, 70, 80
    # Assume 413px = 16.5mm (for 35x45mm @ 600dpi), so 1mm ≈ 25px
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

    # --- Face centering ---
    face_center_x = x + w_box / 2
    face_center_y = y + h_box / 2
    img_center_x = w / 2
    img_center_y = h / 2
    center_offset_x = abs(face_center_x - img_center_x) / w * 100
    center_offset_y = abs(face_center_y - img_center_y) / h * 100
    results['Face Center Offset X (%)'] = f"{center_offset_x:.1f}%"
    results['Face Center Offset Y (%)'] = f"{center_offset_y:.1f}%"
    # ICAO: face should be centered (allow up to 10% offset)
    if (is_baby and True) or (is_child and True):
        # Babies/children: centering not required
        results['Face Centering'] = '⏭️ Not required for children/babies'
        score_breakdown['Face Centering'] = 0
    elif center_offset_x < 10 and center_offset_y < 10:
        results['Face Centering'] = '✅ Face centered'
        score += 2
        score_breakdown['Face Centering'] = 2
    else:
        results['Face Centering'] = '❌ Face not centered'
        score_breakdown['Face Centering'] = 0

    # Multiple faces check
    results['Multiple Faces'] = "✅ Only one face"
    score += 2
    score_breakdown['Other Faces'] = 2

    # Landmarks
    keypoints = face['keypoints']
    left_eye = keypoints['left_eye']
    right_eye = keypoints['right_eye']
    nose = keypoints['nose']
    mouth_left = keypoints['mouth_left']
    mouth_right = keypoints['mouth_right']

    # Pose estimation (roll)
    eye_dx = right_eye[0] - left_eye[0]
    eye_dy = right_eye[1] - left_eye[1]
    roll = np.degrees(np.arctan2(eye_dy, eye_dx))
    results['Roll Estimate'] = f"{roll:.2f}°"
    results['Pose Valid'] = "✅" if abs(roll) < 15 else "❌ Excessive roll"
    pose_score = 5 if abs(roll) < 15 else 0
    score += pose_score
    score_breakdown['Pose'] = pose_score

    # Red eye detection (HSV-based)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    def red_eye_ratio(eye):
        x_eye, y_eye = int(eye[0] - 15), int(eye[1] - 15)
        eye_roi = hsv[y_eye:y_eye+30, x_eye:x_eye+30]
        mask1 = cv2.inRange(eye_roi, (0, 50, 50), (10, 255, 255))
        mask2 = cv2.inRange(eye_roi, (160, 50, 50), (180, 255, 255))
        red_mask = cv2.bitwise_or(mask1, mask2)
        return np.sum(red_mask > 0) / (red_mask.size + 1e-6)
    red_ratio = (red_eye_ratio(left_eye) + red_eye_ratio(right_eye)) / 2
    results['Red Eye Ratio'] = f"{red_ratio:.4f}"
    results['Red Eye Check'] = "✅ No red eye detected" if red_ratio < 0.01 else "❌ Red eye detected"
    red_score = 2 if red_ratio < 0.01 else 0
    score += red_score
    score_breakdown['Red Eye'] = red_score

    # Smile ratio
    mouth_width = np.linalg.norm(np.array(mouth_right) - np.array(mouth_left))
    mouth_height = abs(nose[1] - ((mouth_left[1] + mouth_right[1]) // 2))
    smile_ratio = mouth_width / (mouth_height + 1e-6)
    results['Smile Ratio'] = f"{smile_ratio:.2f}"
    smile_score = 2 if smile_ratio < 5 else 0
    score += smile_score
    results['Expression Natural'] = "✅" if smile_score else "❌ Possibly smiling"
    score_breakdown['Expression'] = smile_score

    # Focus (Laplacian)
    face_crop = gray[max(y,0):y1, max(x,0):x1]
    lap_var = cv2.Laplacian(face_crop, cv2.CV_64F).var()
    results['Focus (Laplacian Var)'] = f"{lap_var:.2f}"
    focus_score = 2 if lap_var > 100 else 1 if lap_var > 50 else 0
    score += focus_score
    score_breakdown['Focus'] = focus_score

    # Contrast
    contrast = np.std(face_crop)
    results['Face Contrast (STD)'] = f"{contrast:.2f}"
    contrast_score = 2 if contrast > 40 else 1 if contrast > 25 else 0
    score += contrast_score
    score_breakdown['Contrast'] = contrast_score

    # Background checks
    mask = np.zeros_like(gray)
    cv2.rectangle(mask, (x, y), (x1, y1), 255, -1)
    bg = cv2.bitwise_and(gray, gray, mask=cv2.bitwise_not(mask))
    bg_mean = np.mean(bg[bg > 0])
    bg_edges = cv2.Canny(bg, 50, 150)
    edge_density = np.sum(bg_edges > 0) / (bg_edges.size + 1e-6)
    results['Background Mean'] = f"{bg_mean:.2f}"
    results['Background Edge Density'] = f"{edge_density:.4f}"
    # --- Background color uniformity ---
    bg_std = np.std(bg[bg > 0])
    results['Background Uniformity (STD)'] = f"{bg_std:.2f}"
    if bg_std < 15:
        results['Background Uniformity'] = '✅ Uniform background'
        score += 1
        score_breakdown['Background Uniformity'] = 1
    else:
        results['Background Uniformity'] = '❌ Non-uniform background'
        score_breakdown['Background Uniformity'] = 0

    # Resolution check
    results['Resolution'] = f"{w}x{h}"
    res_score = 1 if w >= 826 and h >= 1063 else 0
    score += res_score
    score_breakdown['Resolution'] = res_score

    # Expression classifier (FER fallback)
    if FER_AVAILABLE:
        try:
            fer_detector = FER(mtcnn=True)
            emotion = fer_detector.top_emotion(img)
            results['Expression Classifier'] = f"{emotion[0] if emotion else 'None'}"
            fer_score = 1 if emotion and emotion[0] == 'neutral' else 0
            score += fer_score
            score_breakdown['Expression Classifier'] = fer_score
        except Exception as e:
            results['Expression Classifier'] = f"⏭️ FER model error: {e}"
            score_breakdown['Expression Classifier'] = 0
    else:
        results['Expression Classifier'] = '⏭️ FER not available'
        score_breakdown['Expression Classifier'] = 0

    # --- Yaw estimation (approximate) ---
    # Use nose and eyes for rough yaw estimate
    eye_mid_x = (left_eye[0] + right_eye[0]) / 2
    eye_dist = right_eye[0] - left_eye[0] + 1e-6
    yaw = (nose[0] - eye_mid_x) / eye_dist
    results['Yaw Estimate'] = f"{yaw:.2f}"
    if abs(yaw) < 0.2:
        results['Yaw Valid'] = "✅"
        score += 1
        score_breakdown['Yaw'] = 1
    else:
        results['Yaw Valid'] = "❌ Excessive yaw"
        score_breakdown['Yaw'] = 0

    # --- Mouth open detection (approximate) ---
    # Use vertical distance from nose to mouth line
    mouth_center_y = (mouth_left[1] + mouth_right[1]) // 2
    mouth_open = abs(mouth_center_y - nose[1])
    results['Mouth Open Distance (approx)'] = mouth_open
    if mouth_open < 18:  # Empirical threshold, may need tuning
        results['Mouth Closed'] = "✅"
        score += 2
        score_breakdown['Mouth'] = 2
    else:
        results['Mouth Closed'] = "❌ Mouth possibly open"
        score_breakdown['Mouth'] = 0

    # --- Flash reflection on skin (bright spots in face region) ---
    face_crop_color = img[max(y,0):y1, max(x,0):x1]
    bright_spots = np.sum(face_crop_color > 240)
    results['Bright Spots on Skin'] = int(bright_spots)
    if bright_spots < 50:
        results['No Flash Reflection'] = "✅"
        score += 3
        score_breakdown['Skin Flash'] = 3
    else:
        results['No Flash Reflection'] = "❌ Flash glare on skin"
        score_breakdown['Skin Flash'] = 0

    # --- Shadow detection (face and background) ---
    face_crop_gray = gray[max(y,0):y1, max(x,0):x1]
    shadow_pixels = np.sum(face_crop_gray < 50)
    shadow_ratio = shadow_pixels / (face_crop_gray.size + 1e-6)
    results['Face Shadow Ratio'] = f"{shadow_ratio:.2f}"
    if shadow_ratio < 0.1:
        results['Face Shadow'] = "✅ No strong shadows on face"
        score += 1
        score_breakdown['Face Shadow'] = 1
    else:
        results['Face Shadow'] = "❌ Strong shadows on face"
        score_breakdown['Face Shadow'] = 0
    bg_shadow_pixels = np.sum(bg[bg > 0] < 50)
    bg_shadow_ratio = bg_shadow_pixels / (bg[bg > 0].size + 1e-6)
    results['Background Shadow Ratio'] = f"{bg_shadow_ratio:.2f}"
    if bg_shadow_ratio < 0.1:
        results['Background Shadow'] = "✅ No strong shadows on background"
        score += 1
        score_breakdown['Background Shadow'] = 1
    else:
        results['Background Shadow'] = "❌ Strong shadows on background"
        score_breakdown['Background Shadow'] = 0

    # --- Color balance / skin tone (YCrCb mask in face region) ---
    img_ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    face_ycrcb = img_ycrcb[max(y,0):y1, max(x,0):x1]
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

    # --- Hair over eyes (approximate, small patch) ---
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
        results['Hair Over Eyes'] = "❌ Hair covers eyes (approximate)"
        score_breakdown['Hair Over Eyes'] = 0

    # --- Frame over eyes (approximate, small patch) ---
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
        results['Frame Over Eyes'] = "✅ No frame covering eyes (approximate)"
        score += 1
        score_breakdown['Frame Over Eyes'] = 1
    else:
        results['Frame Over Eyes'] = "❌ Frame may cover eyes (approximate)"
        score_breakdown['Frame Over Eyes'] = 0

    # --- Glasses (glare/tint, approximate, small patch) ---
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
        results['Glasses Check'] = "✅ No glare or tint detected (approximate)"
        score += 3
        score_breakdown['Glasses'] = 3
    else:
        results['Glasses Check'] = f"❌ Issues: {', '.join(glasses_issues)} (approximate)"
        score_breakdown['Glasses'] = 0

    # --- Head covering (forehead occlusion, approximate) ---
    # Estimate forehead region above eyes
    forehead_y = min(left_eye[1], right_eye[1]) - 25
    forehead_y = max(forehead_y, 0)
    forehead_strip = gray[forehead_y:forehead_y+20, x:x1]
    if forehead_strip.size == 0:
        dark_forehead_ratio = 1.0
    else:
        dark_forehead_ratio = np.sum(forehead_strip < 60) / (forehead_strip.size + 1e-6)
    results['Forehead Cover Ratio'] = f"{dark_forehead_ratio:.4f}"
    if dark_forehead_ratio < 0.5:
        results['Head Cover Check'] = "✅ No hat/cap/veil detected (approximate)"
        score += 2
        score_breakdown['Head Cover'] = 2
    else:
        results['Head Cover Check'] = "❌ Possible head cover or veil (approximate)"
        score_breakdown['Head Cover'] = 0

    # --- Gaze direction (approximate, using eye patch) ---
    def get_pupil_offset_patch(eye):
        x_eye, y_eye = int(eye[0] - 10), int(eye[1] - 10)
        eye_roi = gray[max(y_eye,0):y_eye+20, max(x_eye,0):x_eye+20]
        if eye_roi.size == 0:
            return 1.0
        min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(eye_roi)
        pupil_x = max_loc[0]
        center_x = eye_roi.shape[1] // 2
        return abs(pupil_x - center_x) / (eye_roi.shape[1] + 1e-6)
    left_pupil_offset = get_pupil_offset_patch(left_eye)
    right_pupil_offset = get_pupil_offset_patch(right_eye)
    results['Left Pupil Offset (approx)'] = f"{left_pupil_offset:.2f}"
    results['Right Pupil Offset (approx)'] = f"{right_pupil_offset:.2f}"
    if left_pupil_offset < 0.3 and right_pupil_offset < 0.3:
        results['Direct Gaze'] = "✅ Looking at camera (approximate)"
        score += 1
        score_breakdown['Direct Gaze'] = 1
    else:
        results['Direct Gaze'] = "❌ Not looking directly at camera (approximate)"
        score_breakdown['Direct Gaze'] = 0

    results['Total Score'] = score
    results['Breakdown'] = score_breakdown
    # At the end, add notes for requirements that cannot be checked automatically
    results['Manual Checks Recommended'] = [
        'Head coverings/uniforms (visual/manual check)',
        'Shadows on face/background (visual/manual check)',
        'Color balance/natural skin tones (visual/manual check)',
        'Damage/creases (visual/manual check)',
        'Head yaw/pitch (not estimated)',
        'Eyes open/visible, not covered by hair/frames (not estimated)',
        'Gaze direction (not estimated)',
        'Glasses (reflection, tint, frame occlusion; not estimated)'
    ]
    return results
