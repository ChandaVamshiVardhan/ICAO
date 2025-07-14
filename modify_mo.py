import cv2
import mediapipe as mp
import numpy as np
from PIL import Image, ImageFilter, ImageEnhance, ImageDraw
import os

# Initialize MediaPipe Face Mesh
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1, refine_landmarks=True, min_detection_confidence=0.5)

# Function to get facial landmarks using MediaPipe
def get_facial_landmarks(image):
    img_rgb = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    results = face_mesh.process(img_rgb)
    if not results.multi_face_landmarks:
        return None
    
    landmarks = results.multi_face_landmarks[0]
    h, w, _ = img_rgb.shape
    landmark_points = []
    for lm in landmarks.landmark:
        x, y = int(lm.x * w), int(lm.y * h)
        landmark_points.append((x, y))
    return landmark_points

# Function to apply a single modification and return the modified image
def apply_single_modification(image, modification_type, hat_image_path=None, toy_image_path=None, background_image_path=None):
    modified_image = image.copy()
    img_array = np.array(modified_image)
    
    # Convert image to RGB if it has an alpha channel
    if modified_image.mode == 'RGBA':
        modified_image = modified_image.convert('RGB')
        img_array = np.array(modified_image)
    
    # Get facial landmarks
    landmarks = get_facial_landmarks(modified_image)
    
    # Convert to OpenCV format for modifications
    img_cv = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
    
    # Apply the specified modification
    if modification_type == 'blur':
        modified_image = modified_image.filter(ImageFilter.GaussianBlur(radius=5))
        img_cv = cv2.cvtColor(np.array(modified_image), cv2.COLOR_RGB2BGR)
    
    elif modification_type == 'looking_away':
        modified_image = modified_image.rotate(30)
        img_cv = cv2.cvtColor(np.array(modified_image), cv2.COLOR_RGB2BGR)
    
    elif modification_type == 'ink_marked_creased':
        draw = ImageDraw.Draw(modified_image)
        draw.line((0, 0, modified_image.width, modified_image.height), fill='blue', width=5)
        draw.line((0, modified_image.height, modified_image.width, 0), fill='blue', width=5)
        img_cv = cv2.cvtColor(np.array(modified_image), cv2.COLOR_RGB2BGR)
    
    elif modification_type == 'unnatural_skin_tone':
        img_array[:, :, 1] = np.clip(img_array[:, :, 1] * 1.5, 0, 255)  # Boost green
        img_array[:, :, 0] = np.clip(img_array[:, :, 0] * 0.8, 0, 255)  # Reduce red
        img_array[:, :, 2] = np.clip(img_array[:, :, 2] * 0.8, 0, 255)  # Reduce blue
        modified_image = Image.fromarray(img_array)
        img_cv = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
    
    elif modification_type == 'too_dark':
        enhancer = ImageEnhance.Brightness(modified_image)
        modified_image = enhancer.enhance(0.3)
        img_cv = cv2.cvtColor(np.array(modified_image), cv2.COLOR_RGB2BGR)
    
    elif modification_type == 'too_light':
        enhancer = ImageEnhance.Brightness(modified_image)
        modified_image = enhancer.enhance(2.0)
        img_cv = cv2.cvtColor(np.array(modified_image), cv2.COLOR_RGB2BGR)
    
    elif modification_type == 'washed_out':
        enhancer = ImageEnhance.Color(modified_image)
        modified_image = enhancer.enhance(0.2)
        img_cv = cv2.cvtColor(np.array(modified_image), cv2.COLOR_RGB2BGR)
    
    elif modification_type == 'pixelation':
        small = modified_image.resize((modified_image.width // 10, modified_image.height // 10), Image.NEAREST)
        modified_image = small.resize((modified_image.width, modified_image.height), Image.NEAREST)
        img_cv = cv2.cvtColor(np.array(modified_image), cv2.COLOR_RGB2BGR)
    
    elif modification_type == 'hair_across_eyes' and landmarks:
        # Use landmarks to place hair across eyes (e.g., between eye landmarks)
        left_eye = landmarks[33]  # Left eye outer corner
        right_eye = landmarks[263]  # Right eye outer corner
        for i in range(5):
            y = left_eye[1] + i * 5
            cv2.line(img_cv, (left_eye[0], y), (right_eye[0], y), (0, 0, 0), 2)
    
    elif modification_type == 'eyes_closed' and landmarks:
        # Cover eyes with black patches
        left_eye = landmarks[33]
        right_eye = landmarks[263]
        eye_width = 40
        eye_height = 20
        cv2.rectangle(img_cv, (left_eye[0] - eye_width // 2, left_eye[1] - eye_height // 2),
                      (left_eye[0] + eye_width // 2, left_eye[1] + eye_height // 2), (0, 0, 0), -1)
        cv2.rectangle(img_cv, (right_eye[0] - eye_width // 2, right_eye[1] - eye_height // 2),
                      (right_eye[0] + eye_width // 2, right_eye[1] + eye_height // 2), (0, 0, 0), -1)
    
    elif modification_type == 'varied_background' and background_image_path:
        # Load background image
        background = Image.open(background_image_path).resize((modified_image.width, modified_image.height))
        background = background.convert('RGB')
        background_cv = cv2.cvtColor(np.array(background), cv2.COLOR_RGB2BGR)
        
        # Simple thresholding to segment the white background
        gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(gray, 240, 255, cv2.THRESH_BINARY_INV)
        mask = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        foreground = cv2.bitwise_and(img_cv, mask)
        background_part = cv2.bitwise_and(background_cv, cv2.bitwise_not(mask))
        img_cv = cv2.add(foreground, background_part)
    
    elif modification_type == 'roll_pitch_yaw':
        modified_image = modified_image.rotate(45)
        img_cv = cv2.cvtColor(np.array(modified_image), cv2.COLOR_RGB2BGR)
    
    elif modification_type == 'flash_reflection_on_skin' and landmarks:
        # Place flash reflection on cheek (e.g., landmark 234 for right cheek)
        cheek = landmarks[234]
        cv2.circle(img_cv, cheek, 20, (255, 255, 255), -1)
    
    elif modification_type == 'red_eyes' and landmarks:
        # Place red circles over eyes
        left_eye = landmarks[33]
        right_eye = landmarks[263]
        cv2.circle(img_cv, left_eye, 10, (0, 0, 255), -1)
        cv2.circle(img_cv, right_eye, 10, (0, 0, 255), -1)
    
    elif modification_type == 'shadows_behind_head' and landmarks:
        # Place shadow behind head (e.g., around landmark 10 - top of forehead)
        forehead = landmarks[10]
        cv2.ellipse(img_cv, (forehead[0], forehead[1] + 50), (100, 150), 0, 0, 360, (128, 128, 128), -1)
    
    elif modification_type == 'shadows_across_face' and landmarks:
        # Draw shadow across face (between eyes and mouth)
        left_eye = landmarks[33]
        right_eye = landmarks[263]
        mouth = landmarks[0]
        y_mid = (left_eye[1] + mouth[1]) // 2
        cv2.rectangle(img_cv, (0, y_mid - 50), (modified_image.width, y_mid + 50), (0, 0, 0, 128), -1)
    
    elif modification_type == 'dark_tinted_lenses' and landmarks:
        # Darken lens area (approximate using eye landmarks)
        left_eye = landmarks[33]
        right_eye = landmarks[263]
        eye_width = 40
        eye_height = 20
        cv2.rectangle(img_cv, (left_eye[0] - eye_width // 2, left_eye[1] - eye_height // 2),
                      (left_eye[0] + eye_width // 2, left_eye[1] + eye_height // 2), (0, 0, 0, 150), -1)
        cv2.rectangle(img_cv, (right_eye[0] - eye_width // 2, right_eye[1] - eye_height // 2),
                      (right_eye[0] + eye_width // 2, right_eye[1] + eye_height // 2), (0, 0, 0, 150), -1)
    
    elif modification_type == 'flash_reflection_on_lenses' and landmarks:
        left_eye = landmarks[33]
        right_eye = landmarks[263]
        cv2.circle(img_cv, (left_eye[0] - 10, left_eye[1]), 5, (255, 255, 255), -1)
        cv2.circle(img_cv, (right_eye[0] + 10, right_eye[1]), 5, (255, 255, 255), -1)
    
    elif modification_type == 'frames_too_heavy' and landmarks:
        left_eye = landmarks[33]
        right_eye = landmarks[263]
        eye_width = 40
        eye_height = 20
        cv2.rectangle(img_cv, (left_eye[0] - eye_width // 2 - 5, left_eye[1] - eye_height // 2 - 5),
                      (left_eye[0] + eye_width // 2 + 5, left_eye[1] + eye_height // 2 + 5), (0, 0, 0), 10)
        cv2.rectangle(img_cv, (right_eye[0] - eye_width // 2 - 5, right_eye[1] - eye_height // 2 - 5),
                      (right_eye[0] + eye_width // 2 + 5, right_eye[1] + eye_height // 2 + 5), (0, 0, 0), 10)
    
    elif modification_type == 'frame_covering_eyes' and landmarks:
        left_eye = landmarks[33]
        right_eye = landmarks[263]
        eye_width = 40
        eye_height = 40  # Extend to cover eyes
        cv2.rectangle(img_cv, (left_eye[0] - eye_width // 2, left_eye[1] - eye_height // 2),
                      (left_eye[0] + eye_width // 2, left_eye[1] + eye_height // 2), (0, 0, 0), -1)
        cv2.rectangle(img_cv, (right_eye[0] - eye_width // 2, right_eye[1] - eye_height // 2),
                      (right_eye[0] + eye_width // 2, right_eye[1] + eye_height // 2), (0, 0, 0), -1)
    
    elif modification_type == 'hat' and landmarks and hat_image_path:
        # Load hat image
        hat = Image.open(hat_image_path).convert("RGBA")
        forehead = landmarks[10]
        hat_width = int(abs(landmarks[33][0] - landmarks[263][0]) * 1.5)  # 1.5x eye distance
        hat_height = int(hat_width * hat.size[1] / hat.size[0])
        hat = hat.resize((hat_width, hat_height))
        hat_array = np.array(hat)
        
        # Place hat above forehead
        hat_x = forehead[0] - hat_width // 2
        hat_y = forehead[1] - hat_height - 20
        for i in range(hat_array.shape[0]):
            for j in range(hat_array.shape[1]):
                if hat_array[i, j, 3] > 0:  # Check alpha channel
                    img_y = hat_y + i
                    img_x = hat_x + j
                    if 0 <= img_y < img_cv.shape[0] and 0 <= img_x < img_cv.shape[1]:
                        img_cv[img_y, img_x] = hat_array[i, j, :3]
    
    elif modification_type == 'veil_over_face':
        overlay = np.zeros_like(img_cv, dtype=np.uint8)
        cv2.rectangle(overlay, (0, 0), (modified_image.width, modified_image.height), (255, 255, 255, 100), -1)
        img_cv = cv2.addWeighted(img_cv, 0.7, overlay, 0.3, 0)
    
    elif modification_type == 'mouth_open' and landmarks:
        # Draw an open mouth using mouth landmarks
        mouth_left = landmarks[61]
        mouth_right = landmarks[291]
        mouth_top = landmarks[0]
        mouth_bottom = landmarks[17]
        mouth_points = np.array([mouth_left, mouth_top, mouth_right, mouth_bottom], np.int32)
        cv2.fillPoly(img_cv, [mouth_points], (0, 0, 0))
    
    elif modification_type == 'other_faces_or_toys' and landmarks and toy_image_path:
        # Load toy image
        toy = Image.open(toy_image_path).convert("RGBA")
        face_left = landmarks[234]  # Left cheek
        toy_width = 100
        toy_height = int(toy_width * toy.size[1] / toy.size[0])
        toy = toy.resize((toy_width, toy_height))
        toy_array = np.array(toy)
        
        # Place toy to the left of the face
        toy_x = face_left[0] - toy_width - 20
        toy_y = face_left[1] - toy_height // 2
        for i in range(toy_array.shape[0]):
            for j in range(toy_array.shape[1]):
                if toy_array[i, j, 3] > 0:  # Check alpha channel
                    img_y = toy_y + i
                    img_x = toy_x + j
                    if 0 <= img_y < img_cv.shape[0] and 0 <= img_x < img_cv.shape[1]:
                        img_cv[img_y, img_x] = toy_array[i, j, :3]
    
    # Convert back to PIL Image
    modified_image = Image.fromarray(cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB))
    return modified_image

# Function to generate and save images, each with one modification
def generate_and_save_modified_images(input_image_path, hat_image_path, toy_image_path, background_image_path, output_folder="output_images"):
    # Load the input image
    image = Image.open(input_image_path)
    
    # List of modifications to apply (one per image)
    modifications = [
        'blur',
        'looking_away',
        'ink_marked_creased',
        'unnatural_skin_tone',
        'too_dark',
        'too_light',
        'washed_out',
        'pixelation',
        'hair_across_eyes',
        'eyes_closed',
        'varied_background',
        'roll_pitch_yaw',
        'flash_reflection_on_skin',
        'red_eyes',
        'shadows_behind_head',
        'shadows_across_face',
        'dark_tinted_lenses',
        'flash_reflection_on_lenses',
        'frames_too_heavy',
        'frame_covering_eyes',
        'hat',
        'veil_over_face',
        'mouth_open',
        'other_faces_or_toys'
    ]
    
    # Create the output folder
    os.makedirs(output_folder, exist_ok=True)
    print(f"Created output folder: {output_folder}")
    
    # Apply each modification and save the result
    for mod in modifications:
        try:
            modified_image = apply_single_modification(image, mod, hat_image_path, toy_image_path, background_image_path)
            output_path = os.path.join(output_folder, f"{mod}.jpg")
            modified_image.save(output_path, format="JPEG")
            print(f"Saved image with {mod} modification to {output_path}")
        except Exception as e:
            print(f"Error applying {mod}: {str(e)}")

# Example usage
if __name__ == "__main__":
    # Paths to your images
    input_image_path = "C:\\Users\\Admin\\ALL_PROJECTS\\IM\\01-rounak1.jpg"
    hat_image_path = "C:\\Users\\Admin\\Downloads\\R.png"
    toy_image_path = "C:\\Users\\Admin\\Downloads\\PinkMonkey_Toons.png"
    background_image_path = "C:\\Users\\Admin\\Downloads\\nsu3cSp.jpg"

    # Generate and save the modified images
    generate_and_save_modified_images(input_image_path, hat_image_path, toy_image_path, background_image_path, output_folder="output1_images")