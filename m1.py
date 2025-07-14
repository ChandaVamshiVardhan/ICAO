import cv2
import mediapipe as mp
import numpy as np
from PIL import Image, ImageFilter, ImageEnhance, ImageDraw
import os
import random

from PIL import ExifTags

def correct_image_orientation(image):
    try:
        for orientation in ExifTags.TAGS.keys():
            if ExifTags.TAGS[orientation] == 'Orientation':
                break
        exif = dict(image._getexif().items())
        if exif[orientation] == 3:
            image = image.rotate(180, expand=True)
        elif exif[orientation] == 6:
            image = image.rotate(270, expand=True)
        elif exif[orientation] == 8:
            image = image.rotate(90, expand=True)
    except Exception:
        pass  # Skip if image has no EXIF or if an error occurs
    return image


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
    image = correct_image_orientation(image)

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
        # More natural looking creases
        for _ in range(5):
            x1 = random.randint(0, modified_image.width)
            y1 = random.randint(0, modified_image.height)
            x2 = random.randint(0, modified_image.width)
            y2 = random.randint(0, modified_image.height)
            draw.line((x1, y1, x2, y2), fill='blue', width=3)
        img_cv = cv2.cvtColor(np.array(modified_image), cv2.COLOR_RGB2BGR)
    
    elif modification_type == 'unnatural_skin_tone':
        # More subtle unnatural skin tone
        img_array = np.array(modified_image)
        img_hsv = cv2.cvtColor(img_array, cv2.COLOR_RGB2HSV)
        img_hsv[:, :, 0] = (img_hsv[:, :, 0] + 20) % 180  # Shift hue
        img_hsv[:, :, 1] = np.clip(img_hsv[:, :, 1] * 1.3, 0, 255)  # Increase saturation
        img_array = cv2.cvtColor(img_hsv, cv2.COLOR_HSV2RGB)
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
        # More natural looking hair strands across eyes
        left_eye = landmarks[33]  # Left eye outer corner
        right_eye = landmarks[263]  # Right eye outer corner
        for i in range(10):  # More strands
            y_offset = random.randint(-20, 20)
            thickness = random.randint(1, 3)
            cv2.line(img_cv, 
                     (left_eye[0] + random.randint(-10, 10), left_eye[1] + y_offset),
                     (right_eye[0] + random.randint(-10, 10), right_eye[1] + y_offset),
                     (random.randint(0, 50), random.randint(0, 50), random.randint(0, 50)), 
                     thickness)
    
    elif modification_type == 'eyes_closed' and landmarks:
        # More natural looking closed eyes with curved lines
        left_eye = landmarks[33]
        right_eye = landmarks[263]
        eye_width = 40
        eye_height = 10
        
        # Left eye (curved)
        cv2.ellipse(img_cv, 
                   (left_eye[0], left_eye[1] + eye_height//2),
                   (eye_width//2, eye_height//2),
                   0, 0, 180, (0, 0, 0), -1)
        
        # Right eye (curved)
        cv2.ellipse(img_cv, 
                   (right_eye[0], right_eye[1] + eye_height//2),
                   (eye_width//2, eye_height//2),
                   0, 0, 180, (0, 0, 0), -1)
    
    # elif modification_type == 'varied_background' and background_image_path:
    #     # Improved background replacement with better blending
    #     background = Image.open(background_image_path).resize((modified_image.width, modified_image.height))
    #     background = background.convert('RGB')
    #     background_cv = cv2.cvtColor(np.array(background), cv2.COLOR_RGB2BGR)
        
    #     # Create mask using face landmarks for better segmentation
    #     mask = np.zeros(img_cv.shape[:2], dtype=np.uint8)
    #     if landmarks:
    #         face_points = np.array([landmarks[i] for i in [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 
    #                                                      397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136]])
    #         cv2.fillPoly(mask, [face_points], 255)
        
    #     # Apply morphological operations to smooth the mask
    #     kernel = np.ones((5,5), np.uint8)
    #     mask = cv2.dilate(mask, kernel, iterations=1)
    #     mask = cv2.erode(mask, kernel, iterations=1)
    #     mask = cv2.GaussianBlur(mask, (5,5), 0)
        
    #     mask = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    #     mask = mask.astype(float)/255.0
    #     img_cv = (img_cv * mask + background_cv * (1-mask)).astype(np.uint8)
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
        # More realistic flash reflection with gradient
        cheek = landmarks[234]
        for i in range(1, 6):
            radius = i * 5
            alpha = 1.0 - (i * 0.15)
            overlay = img_cv.copy()
            cv2.circle(overlay, cheek, radius, (255, 255, 255), -1)
            img_cv = cv2.addWeighted(overlay, alpha, img_cv, 1 - alpha, 0)
    
    elif modification_type == 'red_eyes' and landmarks:
        # More realistic red eyes with gradient
        left_eye = landmarks[33]
        right_eye = landmarks[263]
        for i in range(1, 4):
            radius = 10 - i * 2
            color = (0, 0, 255 - i * 50)
            cv2.circle(img_cv, left_eye, radius, color, -1)
            cv2.circle(img_cv, right_eye, radius, color, -1)
    
    elif modification_type == 'shadows_behind_head' and landmarks:
        # More natural shadow with gradient
        forehead = landmarks[10]
        overlay = img_cv.copy()
        cv2.ellipse(overlay, 
                   (forehead[0], forehead[1] + 50), 
                   (100, 150), 0, 0, 360, 
                   (50, 50, 50), -1)
        img_cv = cv2.addWeighted(overlay, 0.5, img_cv, 0.5, 0)
    
    elif modification_type == 'shadows_across_face' and landmarks:
        # More natural shadow across face with gradient
        left_eye = landmarks[33]
        right_eye = landmarks[263]
        mouth = landmarks[0]
        y_mid = (left_eye[1] + mouth[1]) // 2
        
        overlay = img_cv.copy()
        cv2.rectangle(overlay, 
                     (0, y_mid - 50), 
                     (modified_image.width, y_mid + 50), 
                     (0, 0, 0), -1)
        img_cv = cv2.addWeighted(overlay, 0.3, img_cv, 0.7, 0)
    
    elif modification_type == 'dark_tinted_lenses' and landmarks:
        # More realistic tinted lenses with transparency
        left_eye = landmarks[33]
        right_eye = landmarks[263]
        eye_width = 40
        eye_height = 20
        
        overlay = img_cv.copy()
        cv2.rectangle(overlay, 
                      (left_eye[0] - eye_width // 2, left_eye[1] - eye_height // 2),
                      (left_eye[0] + eye_width // 2, left_eye[1] + eye_height // 2), 
                      (0, 50, 100), -1)
        cv2.rectangle(overlay, 
                      (right_eye[0] - eye_width // 2, right_eye[1] - eye_height // 2),
                      (right_eye[0] + eye_width // 2, right_eye[1] + eye_height // 2), 
                      (0, 50, 100), -1)
        img_cv = cv2.addWeighted(overlay, 0.6, img_cv, 0.4, 0)
    
    elif modification_type == 'flash_reflection_on_lenses' and landmarks:
        left_eye = landmarks[33]
        right_eye = landmarks[263]
        # More realistic lens flare effect
        for i in range(3):
            size = 5 - i
            cv2.circle(img_cv, (left_eye[0] - 10 + i*2, left_eye[1] - i), size, (255, 255, 255), -1)
            cv2.circle(img_cv, (right_eye[0] + 10 - i*2, right_eye[1] - i), size, (255, 255, 255), -1)
    
    elif modification_type == 'frames_too_heavy' and landmarks:
        left_eye = landmarks[33]
        right_eye = landmarks[263]
        eye_width = 40
        eye_height = 20
        # More realistic thick frames
        for i in range(5, 15, 2):
            cv2.rectangle(img_cv, 
                         (left_eye[0] - eye_width // 2 - i, left_eye[1] - eye_height // 2 - i),
                         (left_eye[0] + eye_width // 2 + i, left_eye[1] + eye_height // 2 + i), 
                         (50, 50, 50), 2)
            cv2.rectangle(img_cv, 
                         (right_eye[0] - eye_width // 2 - i, right_eye[1] - eye_height // 2 - i),
                         (right_eye[0] + eye_width // 2 + i, right_eye[1] + eye_height // 2 + i), 
                         (50, 50, 50), 2)
    
    elif modification_type == 'frame_covering_eyes' and landmarks:
        left_eye = landmarks[33]
        right_eye = landmarks[263]
        eye_width = 40
        eye_height = 40
        # More realistic frame covering eyes
        overlay = img_cv.copy()
        cv2.rectangle(overlay, 
                     (left_eye[0] - eye_width // 2, left_eye[1] - eye_height // 2),
                     (left_eye[0] + eye_width // 2, left_eye[1] + eye_height // 2), 
                     (0, 0, 0), -1)
        cv2.rectangle(overlay, 
                     (right_eye[0] - eye_width // 2, right_eye[1] - eye_height // 2),
                     (right_eye[0] + eye_width // 2, right_eye[1] + eye_height // 2), 
                     (0, 0, 0), -1)
        img_cv = cv2.addWeighted(overlay, 0.8, img_cv, 0.2, 0)
    
    elif modification_type == 'hat' and landmarks and hat_image_path:
        # Load hat image
        hat = Image.open(hat_image_path).convert("RGBA")
        forehead = landmarks[10]  # Forehead landmark
        hat_width = int(abs(landmarks[33][0] - landmarks[263][0]) * 1.5)  # 1.5x eye distance
        hat_height = int(hat_width * hat.size[1] / hat.size[0])
        hat = hat.resize((hat_width, hat_height))
        hat_array = np.array(hat)
        
        # Place hat above forehead
        hat_x = forehead[0] - hat_width // 2
        hat_y = forehead[1] - hat_height - 20
        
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
        # More realistic veil effect
        overlay = np.zeros_like(img_cv, dtype=np.uint8)
        cv2.rectangle(overlay, (0, 0), (modified_image.width, modified_image.height), (200, 200, 200), -1)
        
        # Create a gradient veil
        for y in range(overlay.shape[0]):
            alpha = 0.3 + 0.4 * (y / overlay.shape[0])  # More opaque at bottom
            overlay[y, :] = (overlay[y, :] * alpha).astype(np.uint8)
        
        img_cv = cv2.addWeighted(img_cv, 0.7, overlay, 0.3, 0)
    
    elif modification_type == 'mouth_open' and landmarks:
        # More realistic open mouth
        mouth_top = landmarks[13]  # Upper lip
        mouth_bottom = landmarks[14]  # Lower lip
        mouth_left = landmarks[61]
        mouth_right = landmarks[291]
        
        # Create a black oval for open mouth
        mouth_center = ((mouth_left[0] + mouth_right[0]) // 2, 
                       (mouth_top[1] + mouth_bottom[1]) // 2)
        axes = ((mouth_right[0] - mouth_left[0]) // 2, 
               (mouth_bottom[1] - mouth_top[1]) // 2)
        cv2.ellipse(img_cv, mouth_center, axes, 0, 0, 360, (0, 0, 0), -1)
    
    elif modification_type == 'other_faces_or_toys' and landmarks and toy_image_path:
        # Improved toy placement
        toy = Image.open(toy_image_path).convert("RGBA")
        face_left = landmarks[234]  # Left cheek
        
        # Size toy proportionally to face
        toy_width = int(abs(landmarks[33][0] - landmarks[263][0]) * 0.8)  # 0.8x eye distance
        toy_height = int(toy_width * toy.size[1] / toy.size[0])
        toy = toy.resize((toy_width, toy_height))
        toy_array = np.array(toy)
        
        # Place toy to the left of the face with some randomness
        toy_x = face_left[0] - toy_width - random.randint(10, 30)
        toy_y = face_left[1] - toy_height // 2 + random.randint(-20, 20)
        
        # Blend toy with background
        for i in range(toy_array.shape[0]):
            for j in range(toy_array.shape[1]):
                if toy_array[i, j, 3] > 0:  # Check alpha channel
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

# # Function to generate and save images, each with one modification
# def generate_and_save_modified_images(input_image_path, hat_image_path, toy_image_path, background_image_path, output_folder="output_images"):
#     # Load the input image
#     image = Image.open(input_image_path)
    
#     # List of modifications to apply (one per image)
#     modifications = [
#         'blur',
#         'looking_away',
#         'ink_marked_creased',
#         'unnatural_skin_tone',
#         'too_dark',
#         'too_light',
#         'washed_out',
#         'pixelation',
#         'hair_across_eyes',
#         'eyes_closed',
#         'varied_background',
#         'roll_pitch_yaw',
#         'flash_reflection_on_skin',
#         'red_eyes',
#         'shadows_behind_head',
#         'shadows_across_face',
#         'dark_tinted_lenses',
#         'flash_reflection_on_lenses',
#         'frames_too_heavy',
#         'frame_covering_eyes',
#         'hat',
#         'veil_over_face',
#         'mouth_open',
#         'other_faces_or_toys'
#     ]
    
#     # Create the output folder
#     os.makedirs(output_folder, exist_ok=True)
#     print(f"Created output folder: {output_folder}")
    
#     # Apply each modification and save the result
#     for mod in modifications:
#         try:
#             modified_image = apply_single_modification(image, mod, hat_image_path, toy_image_path, background_image_path)
#             output_path = os.path.join(output_folder, f"{mod}.jpg")
#             modified_image.save(output_path, format="JPEG", quality=95)
#             print(f"Saved image with {mod} modification to {output_path}")
#         except Exception as e:
#             print(f"Error applying {mod}: {str(e)}")

# # Example usage
# if __name__ == "__main__":
#     # Paths to your images
#     input_image_path = "C:\\Users\\Admin\\ALL_PROJECTS\\IM\\01-rounak1.jpg"
#     hat_image_path = "C:\\Users\\Admin\\Downloads\\R.png"
#     toy_image_path = "C:\\Users\\Admin\\Downloads\\PinkMonkey_Toons.png"
#     background_image_path = "C:\\Users\\Admin\\Downloads\\nsu3cSp.jpg"

#     # Generate and save the modified images
#     generate_and_save_modified_images(input_image_path, hat_image_path, toy_image_path, background_image_path, output_folder="output_images_m1_1")

def process_all_images(input_folder, hat_image_path, toy_image_path, background_image_path, output_base_folder="modify"):
    # Create the base output folder
    os.makedirs(output_base_folder, exist_ok=True)
    print(f"Created base output folder: {output_base_folder}")
    
    # List all image files in the input folder
    image_files = [f for f in os.listdir(input_folder) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    print(f"Found {len(image_files)} images to process.")

    # target_size = (500, 640)
    
    # Process each image
    for idx, image_file in enumerate(image_files, start=1):
        input_image_path = os.path.join(input_folder, image_file)
        output_subfolder = os.path.join(output_base_folder, f"folder_{idx}")
        os.makedirs(output_subfolder, exist_ok=True)
        print(f"\nProcessing image {idx}/{len(image_files)}: {image_file}")
        print(f"Creating subfolder: {output_subfolder}")
        
        # Load the input image
        image = Image.open(input_image_path)
        if image.mode == 'RGBA':
            image = image.convert('RGB')  # Remove alpha channel for JPEG
        # Save the original image as 'input.jpg' in the subfolder
        # image = image.resize(target_size) 
        original_output_path = os.path.join(output_subfolder, "input.jpg")
        image.save(original_output_path, format="JPEG", quality=95)
        print(f"Saved original image as: {original_output_path}")
        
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
        
        # Apply each modification and save the result
        for mod in modifications:
            try:
                modified_image = apply_single_modification(
                    image, mod, hat_image_path, toy_image_path, background_image_path
                )
                output_path = os.path.join(output_subfolder, f"{mod}.jpg")
                modified_image.save(output_path, format="JPEG", quality=95)
                print(f"Saved {mod} modification to {output_path}")
            except Exception as e:
                print(f"Error applying {mod} to {image_file}: {str(e)}")

# Example usage
if __name__ == "__main__":
    # Paths to your assets
    hat_image_path = "C:\\Users\\Admin\\Downloads\\R.png"
    toy_image_path = "C:\\Users\\Admin\\Downloads\\PinkMonkey_Toons.png"
    background_image_path = "C:\\Users\\Admin\\Downloads\\nsu3cSp.jpg"
    
    # Path to the folder containing 104 input images
    input_folder = "C:\\Users\\Admin\\ALL_PROJECTS\\IM"  # Update this path

    # Process all images in the input folder
    process_all_images(input_folder, hat_image_path, toy_image_path, background_image_path, output_base_folder="modify2")