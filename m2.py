import cv2
import mediapipe as mp
import numpy as np
from PIL import Image, ImageFilter, ImageEnhance, ImageDraw
import os
import random

# Initialize MediaPipe Face Mesh with higher accuracy
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=True,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.7
)

def get_facial_landmarks(image):
    """Get precise facial landmarks with improved accuracy"""
    img_rgb = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    results = face_mesh.process(img_rgb)
    if not results.multi_face_landmarks:
        return None
    
    landmarks = results.multi_face_landmarks[0]
    h, w, _ = img_rgb.shape
    landmark_points = []
    for idx, lm in enumerate(landmarks.landmark):
        x, y = int(lm.x * w), int(lm.y * h)
        landmark_points.append((x, y, idx))  # Include landmark index
    return landmark_points

def apply_iso_compliant_modification(image, modification_type, hat_image_path=None, toy_image_path=None, background_image_path=None):
    """Apply modifications according to ISO/ICAO compliance standards"""
    modified_image = image.copy()
    img_array = np.array(modified_image)
    
    if modified_image.mode == 'RGBA':
        modified_image = modified_image.convert('RGB')
        img_array = np.array(modified_image)
    
    landmarks = get_facial_landmarks(modified_image)
    img_cv = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
    
    # ISO/ICAO Standard Modifications
    if modification_type == 'blur':
        # Gaussian blur with radius matching typical camera focus issues
        modified_image = modified_image.filter(ImageFilter.GaussianBlur(radius=7))
    
    elif modification_type == 'looking_away':
        # Standard 8° rotation threshold mentioned in ISO
        modified_image = modified_image.rotate(8)
    
    elif modification_type == 'ink_marked_creased':
        # Simulate document handling damage
        draw = ImageDraw.Draw(modified_image)
        for _ in range(3):
            x1 = random.randint(0, modified_image.width)
            y1 = random.randint(0, modified_image.height)
            x2 = x1 + random.randint(-50, 50)
            y2 = y1 + random.randint(-50, 50)
            draw.line((x1, y1, x2, y2), fill='blue', width=3)
    
    elif modification_type == 'unnatural_skin_tone':
        # Shift to unnatural skin tones while preserving texture
        img_hsv = cv2.cvtColor(img_array, cv2.COLOR_RGB2HSV)
        img_hsv[:, :, 0] = (img_hsv[:, :, 0] + 30) % 180  # Hue shift
        img_hsv[:, :, 1] = np.clip(img_hsv[:, :, 1] * 1.5, 0, 255)  # Increased saturation
        img_array = cv2.cvtColor(img_hsv, cv2.COLOR_HSV2RGB)
    
    elif modification_type == 'too_dark':
        # Reduce brightness to below acceptable threshold
        enhancer = ImageEnhance.Brightness(modified_image)
        modified_image = enhancer.enhance(0.4)
    
    elif modification_type == 'too_light':
        # Increase brightness beyond acceptable threshold
        enhancer = ImageEnhance.Brightness(modified_image)
        modified_image = enhancer.enhance(2.2)
    
    elif modification_type == 'washed_out':
        # Reduce color saturation significantly
        enhancer = ImageEnhance.Color(modified_image)
        modified_image = enhancer.enhance(0.1)
    
    elif modification_type == 'pixelation':
        # Severe pixelation as seen in low-quality documents
        small = modified_image.resize((modified_image.width//12, modified_image.height//12), Image.NEAREST)
        modified_image = small.resize((modified_image.width, modified_image.height), Image.NEAREST)
    
    elif modification_type == 'hair_across_eyes' and landmarks:
        # Cover eye area with realistic hair strands
        left_eye = next((x,y,idx) for x,y,idx in landmarks if idx == 33)
        right_eye = next((x,y,idx) for x,y,idx in landmarks if idx == 263)
        for i in range(15):
            thickness = random.randint(1, 3)
            y_offset = random.randint(-15, 15)
            cv2.line(img_cv, 
                    (left_eye[0] + random.randint(-10, 10), left_eye[1] + y_offset),
                    (right_eye[0] + random.randint(-10, 10), right_eye[1] + y_offset),
                    (random.randint(0, 30), random.randint(0, 30), random.randint(0, 30)), 
                    thickness)
    
    elif modification_type == 'eyes_closed' and landmarks:
        # Natural-looking closed eyes
        left_eye = next((x,y,idx) for x,y,idx in landmarks if idx == 33)
        right_eye = next((x,y,idx) for x,y,idx in landmarks if idx == 263)
        eye_width = 40
        eye_height = 8
        cv2.ellipse(img_cv, (left_eye[0], left_eye[1] + eye_height//2), 
                   (eye_width//2, eye_height//2), 0, 0, 180, (0, 0, 0), -1)
        cv2.ellipse(img_cv, (right_eye[0], right_eye[1] + eye_height//2), 
                   (eye_width//2, eye_height//2), 0, 0, 180, (0, 0, 0), -1)
    
    elif modification_type == 'varied_background' and background_image_path:
        # Replace background with non-compliant pattern
        background = Image.open(background_image_path).resize((modified_image.width, modified_image.height))
        background = background.convert('RGB')
        background_cv = cv2.cvtColor(np.array(background), cv2.COLOR_RGB2BGR)
        
        # Create mask using face landmarks
        mask = np.zeros(img_cv.shape[:2], dtype=np.uint8)
        face_points = np.array([(x,y) for x,y,idx in landmarks if idx in [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288]])
        cv2.fillPoly(mask, [face_points], 255)
        
        # Smooth mask edges
        mask = cv2.GaussianBlur(mask, (15,15), 0)
        mask = mask.astype(float)/255.0
        img_cv = (img_cv * mask[..., np.newaxis] + background_cv * (1-mask[..., np.newaxis])).astype(np.uint8)
    
    elif modification_type == 'roll_pitch_yaw':
        # Combined rotation exceeding 8° threshold
        modified_image = modified_image.rotate(10)
    
    elif modification_type == 'flash_reflection_on_skin' and landmarks:
        # Realistic flash reflection on cheek
        cheek = next((x,y,idx) for x,y,idx in landmarks if idx == 234)
        for i in range(1, 6):
            radius = i * 6
            alpha = 1.0 - (i * 0.2)
            overlay = img_cv.copy()
            cv2.circle(overlay, (cheek[0], cheek[1]), radius, (255, 255, 255), -1)
            img_cv = cv2.addWeighted(overlay, alpha, img_cv, 1 - alpha, 0)
    
    elif modification_type == 'red_eyes' and landmarks:
        # Red-eye effect with gradient
        left_eye = next((x,y,idx) for x,y,idx in landmarks if idx == 33)
        right_eye = next((x,y,idx) for x,y,idx in landmarks if idx == 263)
        for i in range(1, 4):
            radius = 12 - i * 3
            color = (0, 0, 255 - i * 60)
            cv2.circle(img_cv, (left_eye[0], left_eye[1]), radius, color, -1)
            cv2.circle(img_cv, (right_eye[0], right_eye[1]), radius, color, -1)
    
    elif modification_type == 'shadows_behind_head' and landmarks:
        # Natural shadow behind head
        forehead = next((x,y,idx) for x,y,idx in landmarks if idx == 10)
        overlay = img_cv.copy()
        cv2.ellipse(overlay, (forehead[0], forehead[1] + 60), 
                   (120, 180), 0, 0, 360, (50, 50, 50), -1)
        img_cv = cv2.addWeighted(overlay, 0.4, img_cv, 0.6, 0)
    
    elif modification_type == 'shadows_across_face' and landmarks:
        # Shadow across face
        left_eye = next((x,y,idx) for x,y,idx in landmarks if idx == 33)
        mouth = next((x,y,idx) for x,y,idx in landmarks if idx == 0)
        y_mid = (left_eye[1] + mouth[1]) // 2
        overlay = img_cv.copy()
        cv2.rectangle(overlay, (0, y_mid - 60), (modified_image.width, y_mid + 60), (0, 0, 0), -1)
        img_cv = cv2.addWeighted(overlay, 0.3, img_cv, 0.7, 0)
    
    elif modification_type == 'dark_tinted_lenses' and landmarks:
        # Tinted glasses with transparency
        left_eye = next((x,y,idx) for x,y,idx in landmarks if idx == 33)
        right_eye = next((x,y,idx) for x,y,idx in landmarks if idx == 263)
        eye_width = 45
        eye_height = 25
        
        overlay = img_cv.copy()
        cv2.rectangle(overlay, 
                     (left_eye[0] - eye_width//2, left_eye[1] - eye_height//2),
                     (left_eye[0] + eye_width//2, left_eye[1] + eye_height//2), 
                     (0, 50, 100), -1)
        cv2.rectangle(overlay, 
                     (right_eye[0] - eye_width//2, right_eye[1] - eye_height//2),
                     (right_eye[0] + eye_width//2, right_eye[1] + eye_height//2), 
                     (0, 50, 100), -1)
        img_cv = cv2.addWeighted(overlay, 0.6, img_cv, 0.4, 0)
    
    elif modification_type == 'flash_reflection_on_lenses' and landmarks:
        # Lens flare effect
        left_eye = next((x,y,idx) for x,y,idx in landmarks if idx == 33)
        right_eye = next((x,y,idx) for x,y,idx in landmarks if idx == 263)
        for i in range(3):
            size = 6 - i
            cv2.circle(img_cv, (left_eye[0] - 12 + i*3, left_eye[1] - i*2), size, (255, 255, 255), -1)
            cv2.circle(img_cv, (right_eye[0] + 12 - i*3, right_eye[1] - i*2), size, (255, 255, 255), -1)
    
    elif modification_type == 'frames_too_heavy' and landmarks:
        # Thick eyeglass frames
        left_eye = next((x,y,idx) for x,y,idx in landmarks if idx == 33)
        right_eye = next((x,y,idx) for x,y,idx in landmarks if idx == 263)
        eye_width = 45
        eye_height = 25
        for i in range(5, 16, 3):
            cv2.rectangle(img_cv, 
                         (left_eye[0] - eye_width//2 - i, left_eye[1] - eye_height//2 - i),
                         (left_eye[0] + eye_width//2 + i, left_eye[1] + eye_height//2 + i), 
                         (50, 50, 50), 3)
            cv2.rectangle(img_cv, 
                         (right_eye[0] - eye_width//2 - i, right_eye[1] - eye_height//2 - i),
                         (right_eye[0] + eye_width//2 + i, right_eye[1] + eye_height//2 + i), 
                         (50, 50, 50), 3)
    
    elif modification_type == 'frame_covering_eyes' and landmarks:
        # Frames covering eyes
        left_eye = next((x,y,idx) for x,y,idx in landmarks if idx == 33)
        right_eye = next((x,y,idx) for x,y,idx in landmarks if idx == 263)
        eye_width = 45
        eye_height = 35
        overlay = img_cv.copy()
        cv2.rectangle(overlay, 
                     (left_eye[0] - eye_width//2, left_eye[1] - eye_height//2),
                     (left_eye[0] + eye_width//2, left_eye[1] + eye_height//2), 
                     (0, 0, 0), -1)
        cv2.rectangle(overlay, 
                     (right_eye[0] - eye_width//2, right_eye[1] - eye_height//2),
                     (right_eye[0] + eye_width//2, right_eye[1] + eye_height//2), 
                     (0, 0, 0), -1)
        img_cv = cv2.addWeighted(overlay, 0.8, img_cv, 0.2, 0)
    
    elif modification_type == 'hat' and landmarks and hat_image_path:
        # ISO-compliant hat placement
        hat = Image.open(hat_image_path).convert("RGBA")
        forehead = next((x,y,idx) for x,y,idx in landmarks if idx == 10)
        face_left = next((x,y,idx) for x,y,idx in landmarks if idx == 234)
        face_right = next((x,y,idx) for x,y,idx in landmarks if idx == 454)
        
        # Calculate hat size based on face width
        face_width = abs(face_right[0] - face_left[0])
        hat_width = int(face_width * 1.3)
        hat_height = int(hat_width * hat.size[1] / hat.size[0])
        hat = hat.resize((hat_width, hat_height))
        hat_array = np.array(hat)
        
        # Position hat above forehead
        hat_x = forehead[0] - hat_width//2
        hat_y = forehead[1] - hat_height - 15
        
        # Blend hat with image
        for i in range(hat_array.shape[0]):
            for j in range(hat_array.shape[1]):
                if hat_array[i, j, 3] > 0:
                    img_y = hat_y + i
                    img_x = hat_x + j
                    if 0 <= img_y < img_cv.shape[0] and 0 <= img_x < img_cv.shape[1]:
                        alpha = hat_array[i, j, 3] / 255.0
                        img_cv[img_y, img_x] = (
                            img_cv[img_y, img_x] * (1 - alpha) + 
                            hat_array[i, j, :3] * alpha
                        ).astype(np.uint8)
    
    elif modification_type == 'veil_over_face':
        # Semi-transparent veil
        overlay = np.zeros_like(img_cv, dtype=np.uint8)
        cv2.rectangle(overlay, (0, 0), (modified_image.width, modified_image.height), (200, 200, 200), -1)
        for y in range(overlay.shape[0]):
            alpha = 0.3 + 0.4 * (y / overlay.shape[0])
            overlay[y, :] = (overlay[y, :] * alpha).astype(np.uint8)
        img_cv = cv2.addWeighted(img_cv, 0.7, overlay, 0.3, 0)
    
    elif modification_type == 'mouth_open' and landmarks:
        # Open mouth effect
        mouth_top = next((x,y,idx) for x,y,idx in landmarks if idx == 13)
        mouth_bottom = next((x,y,idx) for x,y,idx in landmarks if idx == 14)
        mouth_left = next((x,y,idx) for x,y,idx in landmarks if idx == 61)
        mouth_right = next((x,y,idx) for x,y,idx in landmarks if idx == 291)
        
        mouth_center = ((mouth_left[0] + mouth_right[0])//2, 
                       (mouth_top[1] + mouth_bottom[1])//2)
        axes = ((mouth_right[0] - mouth_left[0])//2, 
               (mouth_bottom[1] - mouth_top[1])//2)
        cv2.ellipse(img_cv, mouth_center, axes, 0, 0, 360, (0, 0, 0), -1)
    
    elif modification_type == 'other_faces_or_toys' and landmarks and toy_image_path:
        # Additional face/toy in photo
        toy = Image.open(toy_image_path).convert("RGBA")
        face_left = next((x,y,idx) for x,y,idx in landmarks if idx == 234)
        
        toy_width = int(abs(landmarks[33][0] - landmarks[263][0]) * 0.7)
        toy_height = int(toy_width * toy.size[1] / toy.size[0])
        toy = toy.resize((toy_width, toy_height))
        toy_array = np.array(toy)
        
        toy_x = face_left[0] - toy_width - random.randint(15, 30)
        toy_y = face_left[1] - toy_height//2 + random.randint(-15, 15)
        
        for i in range(toy_array.shape[0]):
            for j in range(toy_array.shape[1]):
                if toy_array[i, j, 3] > 0:
                    img_y = toy_y + i
                    img_x = toy_x + j
                    if 0 <= img_y < img_cv.shape[0] and 0 <= img_x < img_cv.shape[1]:
                        alpha = toy_array[i, j, 3] / 255.0
                        img_cv[img_y, img_x] = (
                            img_cv[img_y, img_x] * (1 - alpha) + 
                            toy_array[i, j, :3] * alpha
                        ).astype(np.uint8)
    
    # Convert back to PIL Image
    modified_image = Image.fromarray(cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB))
    return modified_image

def generate_iso_compliant_test_images(input_image_path, output_folder, hat_path=None, toy_path=None, bg_path=None):
    """Generate all ISO/ICAO test cases"""
    image = Image.open(input_image_path)
    os.makedirs(output_folder, exist_ok=True)
    
    modifications = [
        'blur', 'looking_away', 'ink_marked_creased', 'unnatural_skin_tone',
        'too_dark', 'too_light', 'washed_out', 'pixelation', 'hair_across_eyes',
        'eyes_closed', 'varied_background', 'roll_pitch_yaw', 'flash_reflection_on_skin',
        'red_eyes', 'shadows_behind_head', 'shadows_across_face', 'dark_tinted_lenses',
        'flash_reflection_on_lenses', 'frames_too_heavy', 'frame_covering_eyes',
        'hat', 'veil_over_face', 'mouth_open', 'other_faces_or_toys'
    ]
    
    for mod in modifications:
        try:
            modified_img = apply_iso_compliant_modification(
                image, mod, hat_path, toy_path, bg_path
            )
            output_path = os.path.join(output_folder, f"ISO_{mod}.jpg")
            modified_img.save(output_path, "JPEG", quality=95)
            print(f"Generated {mod} test case")
        except Exception as e:
            print(f"Failed to generate {mod}: {str(e)}")

# Example usage
if __name__ == "__main__":
    input_img = "C:\\Users\\Admin\\ALL_PROJECTS\\IM\\01-rounak1.jpg"
    hat_img ="C:\\Users\\Admin\\Downloads\\R.png"
    toy_img = "C:\\Users\\Admin\\Downloads\\PinkMonkey_Toons.png"
    bg_img = "C:\\Users\\Admin\\Downloads\\nsu3cSp.jpg"
    output_dir = "iso_test_cases"
    
    generate_iso_compliant_test_images(input_img, output_dir, hat_img, toy_img, bg_img)