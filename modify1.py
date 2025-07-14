import cv2
import mediapipe as mp
import numpy as np
from PIL import Image, ImageFilter, ImageEnhance, ImageDraw, ImageFont
import os
import logging
from typing import Optional, Tuple, List, Dict
from dataclasses import dataclass
from enum import Enum
import json

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class ModificationType(Enum):
    """Enumeration of all available photo modifications"""
    BLUR = 'blur'
    LOOKING_AWAY = 'looking_away'
    INK_MARKED_CREASED = 'ink_marked_creased'
    UNNATURAL_SKIN_TONE = 'unnatural_skin_tone'
    TOO_DARK = 'too_dark'
    TOO_LIGHT = 'too_light'
    WASHED_OUT = 'washed_out'
    PIXELATION = 'pixelation'
    HAIR_ACROSS_EYES = 'hair_across_eyes'
    EYES_CLOSED = 'eyes_closed'
    VARIED_BACKGROUND = 'varied_background'
    ROLL_PITCH_YAW = 'roll_pitch_yaw'
    FLASH_REFLECTION_ON_SKIN = 'flash_reflection_on_skin'
    RED_EYES = 'red_eyes'
    SHADOWS_BEHIND_HEAD = 'shadows_behind_head'
    SHADOWS_ACROSS_FACE = 'shadows_across_face'
    DARK_TINTED_LENSES = 'dark_tinted_lenses'
    FLASH_REFLECTION_ON_LENSES = 'flash_reflection_on_lenses'
    FRAMES_TOO_HEAVY = 'frames_too_heavy'
    FRAME_COVERING_EYES = 'frame_covering_eyes'
    HAT = 'hat'
    VEIL_OVER_FACE = 'veil_over_face'
    MOUTH_OPEN = 'mouth_open'
    OTHER_FACES_OR_TOYS = 'other_faces_or_toys'
    # New additions
    OVEREXPOSED = 'overexposed'
    UNDEREXPOSED = 'underexposed'
    MOTION_BLUR = 'motion_blur'
    NOISE = 'noise'
    LOW_RESOLUTION = 'low_resolution'
    COMPRESSION_ARTIFACTS = 'compression_artifacts'

@dataclass
class FacialLandmarks:
    """Container for facial landmark points"""
    points: List[Tuple[int, int]]
    
    def get_left_eye(self) -> Tuple[int, int]:
        return self.points[33] if len(self.points) > 33 else (0, 0)
    
    def get_right_eye(self) -> Tuple[int, int]:
        return self.points[263] if len(self.points) > 263 else (0, 0)
    
    def get_forehead(self) -> Tuple[int, int]:
        return self.points[10] if len(self.points) > 10 else (0, 0)
    
    def get_mouth_center(self) -> Tuple[int, int]:
        return self.points[0] if len(self.points) > 0 else (0, 0)
    
    def get_left_cheek(self) -> Tuple[int, int]:
        return self.points[234] if len(self.points) > 234 else (0, 0)
    
    def get_right_cheek(self) -> Tuple[int, int]:
        return self.points[454] if len(self.points) > 454 else (0, 0)

class PhotoQualityModifier:
    """Enhanced photo quality modifier with better error handling and features"""
    
    def __init__(self, min_detection_confidence: float = 0.5, max_num_faces: int = 1):
        """Initialize the modifier with MediaPipe face mesh"""
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=True,
            max_num_faces=max_num_faces,
            refine_landmarks=True,
            min_detection_confidence=min_detection_confidence
        )
        self.modification_config = self._load_default_config()
    
    def _load_default_config(self) -> Dict:
        """Load default configuration for modifications"""
        return {
            'blur_radius': 5,
            'rotation_angle': 30,
            'brightness_dark': 0.3,
            'brightness_light': 2.0,
            'color_saturation': 0.2,
            'pixelation_factor': 10,
            'noise_intensity': 25,
            'compression_quality': 10
        }
    
    def get_facial_landmarks(self, image: Image.Image) -> Optional[FacialLandmarks]:
        """Extract facial landmarks using MediaPipe with enhanced error handling"""
        try:
            # Convert PIL to OpenCV format
            img_array = np.array(image)
            if len(img_array.shape) == 3 and img_array.shape[2] == 3:
                img_rgb = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
            else:
                img_rgb = img_array
            
            results = self.face_mesh.process(img_rgb)
            
            if not results.multi_face_landmarks:
                logger.warning("No face landmarks detected")
                return None
            
            landmarks = results.multi_face_landmarks[0]
            h, w = img_rgb.shape[:2]
            
            landmark_points = []
            for lm in landmarks.landmark:
                x, y = int(lm.x * w), int(lm.y * h)
                # Ensure coordinates are within image bounds
                x = max(0, min(x, w - 1))
                y = max(0, min(y, h - 1))
                landmark_points.append((x, y))
            
            return FacialLandmarks(landmark_points)
            
        except Exception as e:
            logger.error(f"Error extracting facial landmarks: {str(e)}")
            return None
    
    def _ensure_image_mode(self, image: Image.Image) -> Image.Image:
        """Ensure image is in RGB mode"""
        if image.mode == 'RGBA':
            # Create white background for transparency
            background = Image.new('RGB', image.size, (255, 255, 255))
            background.paste(image, mask=image.split()[-1])
            return background
        elif image.mode != 'RGB':
            return image.convert('RGB')
        return image
    
    def _apply_blur(self, image: Image.Image, **kwargs) -> Image.Image:
        """Apply Gaussian blur"""
        radius = kwargs.get('intensity', self.modification_config['blur_radius'])
        return image.filter(ImageFilter.GaussianBlur(radius=radius))
    
    def _apply_motion_blur(self, image: Image.Image, **kwargs) -> Image.Image:
        """Apply motion blur effect"""
        img_array = np.array(image)
        kernel_size = kwargs.get('intensity', 15)
        kernel = np.zeros((kernel_size, kernel_size))
        kernel[int((kernel_size-1)/2), :] = np.ones(kernel_size)
        kernel = kernel / kernel_size
        
        img_cv = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
        blurred = cv2.filter2D(img_cv, -1, kernel)
        return Image.fromarray(cv2.cvtColor(blurred, cv2.COLOR_BGR2RGB))
    
    def _apply_looking_away(self, image: Image.Image, **kwargs) -> Image.Image:
        """Apply rotation to simulate looking away"""
        angle = kwargs.get('intensity', self.modification_config['rotation_angle'])
        return image.rotate(angle, fillcolor=(255, 255, 255))
    
    def _apply_ink_marked_creased(self, image: Image.Image, **kwargs) -> Image.Image:
        """Add ink marks and creases"""
        modified_image = image.copy()
        draw = ImageDraw.Draw(modified_image)
        
        # Add ink marks
        draw.line((0, 0, modified_image.width, modified_image.height), fill='blue', width=5)
        draw.line((0, modified_image.height, modified_image.width, 0), fill='blue', width=5)
        
        # Add crease effect
        draw.line((modified_image.width//3, 0, modified_image.width//3, modified_image.height), 
                 fill='gray', width=2)
        return modified_image
    
    def _apply_unnatural_skin_tone(self, image: Image.Image, **kwargs) -> Image.Image:
        """Modify skin tone to appear unnatural"""
        img_array = np.array(image)
        intensity = kwargs.get('intensity', 1.5)
        
        # Boost green, reduce red and blue
        img_array[:, :, 1] = np.clip(img_array[:, :, 1] * intensity, 0, 255)
        img_array[:, :, 0] = np.clip(img_array[:, :, 0] * 0.8, 0, 255)
        img_array[:, :, 2] = np.clip(img_array[:, :, 2] * 0.8, 0, 255)
        
        return Image.fromarray(img_array)
    
    def _apply_brightness_adjustment(self, image: Image.Image, factor: float) -> Image.Image:
        """Apply brightness adjustment"""
        enhancer = ImageEnhance.Brightness(image)
        return enhancer.enhance(factor)
    
    def _apply_too_dark(self, image: Image.Image, **kwargs) -> Image.Image:
        """Make image too dark"""
        factor = kwargs.get('intensity', self.modification_config['brightness_dark'])
        return self._apply_brightness_adjustment(image, factor)
    
    def _apply_too_light(self, image: Image.Image, **kwargs) -> Image.Image:
        """Make image too light"""
        factor = kwargs.get('intensity', self.modification_config['brightness_light'])
        return self._apply_brightness_adjustment(image, factor)
    
    def _apply_washed_out(self, image: Image.Image, **kwargs) -> Image.Image:
        """Apply washed out effect"""
        saturation = kwargs.get('intensity', self.modification_config['color_saturation'])
        enhancer = ImageEnhance.Color(image)
        return enhancer.enhance(saturation)
    
    def _apply_pixelation(self, image: Image.Image, **kwargs) -> Image.Image:
        """Apply pixelation effect"""
        factor = kwargs.get('intensity', self.modification_config['pixelation_factor'])
        small = image.resize((image.width // factor, image.height // factor), Image.NEAREST)
        return small.resize((image.width, image.height), Image.NEAREST)
    
    def _apply_noise(self, image: Image.Image, **kwargs) -> Image.Image:
        """Add noise to the image"""
        img_array = np.array(image)
        intensity = kwargs.get('intensity', self.modification_config['noise_intensity'])
        
        noise = np.random.randint(-intensity, intensity, img_array.shape, dtype=np.int16)
        noisy_image = np.clip(img_array.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        
        return Image.fromarray(noisy_image)
    
    def _apply_compression_artifacts(self, image: Image.Image, **kwargs) -> Image.Image:
        """Simulate compression artifacts"""
        import io
        quality = kwargs.get('intensity', self.modification_config['compression_quality'])
        
        # Save with low quality and reload
        buffer = io.BytesIO()
        image.save(buffer, format='JPEG', quality=quality)
        buffer.seek(0)
        return Image.open(buffer)
    
    def _apply_landmark_based_modification(self, image: Image.Image, landmarks: FacialLandmarks, 
                                         modification_type: str, **kwargs) -> Image.Image:
        """Apply modifications that require facial landmarks"""
        img_array = np.array(image)
        img_cv = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
        
        if modification_type == 'hair_across_eyes':
            left_eye = landmarks.get_left_eye()
            right_eye = landmarks.get_right_eye()
            for i in range(5):
                y = left_eye[1] + i * 5
                cv2.line(img_cv, (left_eye[0], y), (right_eye[0], y), (0, 0, 0), 3)
        
        elif modification_type == 'eyes_closed':
            self._draw_closed_eyes(img_cv, landmarks)
        
        elif modification_type == 'red_eyes':
            self._draw_red_eyes(img_cv, landmarks)
        
        elif modification_type == 'flash_reflection_on_skin':
            cheek = landmarks.get_right_cheek()
            cv2.circle(img_cv, cheek, 25, (255, 255, 255), -1)
        
        elif modification_type == 'shadows_across_face':
            self._draw_face_shadow(img_cv, landmarks, image.height, image.width)
        
        elif modification_type == 'dark_tinted_lenses':
            self._draw_tinted_glasses(img_cv, landmarks)
        
        elif modification_type == 'flash_reflection_on_lenses':
            self._draw_lens_reflection(img_cv, landmarks)
        
        elif modification_type == 'frames_too_heavy':
            self._draw_heavy_frames(img_cv, landmarks)
        
        elif modification_type == 'mouth_open':
            self._draw_open_mouth(img_cv, landmarks)
        
        return Image.fromarray(cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB))
    
    def _draw_closed_eyes(self, img_cv: np.ndarray, landmarks: FacialLandmarks):
        """Draw closed eyes"""
        left_eye = landmarks.get_left_eye()
        right_eye = landmarks.get_right_eye()
        eye_width, eye_height = 50, 25
        
        for eye in [left_eye, right_eye]:
            cv2.ellipse(img_cv, eye, (eye_width//2, eye_height//2), 0, 0, 360, (0, 0, 0), -1)
    
    def _draw_red_eyes(self, img_cv: np.ndarray, landmarks: FacialLandmarks):
        """Draw red eyes effect"""
        left_eye = landmarks.get_left_eye()
        right_eye = landmarks.get_right_eye()
        
        cv2.circle(img_cv, left_eye, 12, (0, 0, 255), -1)
        cv2.circle(img_cv, right_eye, 12, (0, 0, 255), -1)
    
    def _draw_face_shadow(self, img_cv: np.ndarray, landmarks: FacialLandmarks, 
                         height: int, width: int):
        """Draw shadow across face"""
        left_eye = landmarks.get_left_eye()
        mouth = landmarks.get_mouth_center()
        y_mid = (left_eye[1] + mouth[1]) // 2
        
        # Create gradient shadow
        overlay = img_cv.copy()
        cv2.rectangle(overlay, (0, y_mid - 40), (width, y_mid + 40), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.4, img_cv, 0.6, 0, img_cv)
    
    def _draw_tinted_glasses(self, img_cv: np.ndarray, landmarks: FacialLandmarks):
        """Draw dark tinted glasses"""
        left_eye = landmarks.get_left_eye()
        right_eye = landmarks.get_right_eye()
        eye_width, eye_height = 50, 30
        
        # Draw glasses lenses
        overlay = img_cv.copy()
        for eye in [left_eye, right_eye]:
            cv2.ellipse(overlay, eye, (eye_width//2, eye_height//2), 0, 0, 360, (0, 0, 0), -1)
        
        cv2.addWeighted(overlay, 0.7, img_cv, 0.3, 0, img_cv)
    
    def _draw_lens_reflection(self, img_cv: np.ndarray, landmarks: FacialLandmarks):
        """Draw flash reflection on glasses"""
        left_eye = landmarks.get_left_eye()
        right_eye = landmarks.get_right_eye()
        
        cv2.circle(img_cv, (left_eye[0] - 15, left_eye[1] - 10), 8, (255, 255, 255), -1)
        cv2.circle(img_cv, (right_eye[0] + 15, right_eye[1] - 10), 8, (255, 255, 255), -1)
    
    def _draw_heavy_frames(self, img_cv: np.ndarray, landmarks: FacialLandmarks):
        """Draw heavy glasses frames"""
        left_eye = landmarks.get_left_eye()
        right_eye = landmarks.get_right_eye()
        eye_width, eye_height = 55, 35
        
        for eye in [left_eye, right_eye]:
            cv2.ellipse(img_cv, eye, (eye_width//2, eye_height//2), 0, 0, 360, (0, 0, 0), 8)
        
        # Draw bridge
        bridge_start = (left_eye[0] + 25, left_eye[1])
        bridge_end = (right_eye[0] - 25, right_eye[1])
        cv2.line(img_cv, bridge_start, bridge_end, (0, 0, 0), 6)
    
    def _draw_open_mouth(self, img_cv: np.ndarray, landmarks: FacialLandmarks):
        """Draw open mouth"""
        mouth_center = landmarks.get_mouth_center()
        cv2.ellipse(img_cv, mouth_center, (15, 20), 0, 0, 360, (0, 0, 0), -1)
    
    def apply_modification(self, image: Image.Image, modification_type: ModificationType, 
                          hat_image_path: Optional[str] = None,
                          toy_image_path: Optional[str] = None,
                          background_image_path: Optional[str] = None,
                          **kwargs) -> Image.Image:
        """Apply a single modification to the image with enhanced error handling"""
        try:
            # Ensure proper image format
            image = self._ensure_image_mode(image)
            
            # Get modification name
            mod_name = modification_type.value
            
            # Simple modifications that don't require landmarks
            simple_modifications = {
                'blur': self._apply_blur,
                'motion_blur': self._apply_motion_blur,
                'looking_away': self._apply_looking_away,
                'ink_marked_creased': self._apply_ink_marked_creased,
                'unnatural_skin_tone': self._apply_unnatural_skin_tone,
                'too_dark': self._apply_too_dark,
                'too_light': self._apply_too_light,
                'overexposed': self._apply_too_light,
                'underexposed': self._apply_too_dark,
                'washed_out': self._apply_washed_out,
                'pixelation': self._apply_pixelation,
                'low_resolution': self._apply_pixelation,
                'noise': self._apply_noise,
                'compression_artifacts': self._apply_compression_artifacts,
            }
            
            if mod_name in simple_modifications:
                return simple_modifications[mod_name](image, **kwargs)
            
            # Modifications requiring landmarks
            landmarks = self.get_facial_landmarks(image)
            if landmarks is None:
                logger.warning(f"Could not detect face for {mod_name} modification")
                return image
            
            landmark_modifications = [
                'hair_across_eyes', 'eyes_closed', 'red_eyes', 'flash_reflection_on_skin',
                'shadows_across_face', 'dark_tinted_lenses', 'flash_reflection_on_lenses',
                'frames_too_heavy', 'mouth_open'
            ]
            
            if mod_name in landmark_modifications:
                return self._apply_landmark_based_modification(image, landmarks, mod_name, **kwargs)
            
            # Special cases requiring external images
            if mod_name == 'varied_background' and background_image_path:
                return self._apply_background_change(image, background_image_path, landmarks)
            
            if mod_name == 'hat' and hat_image_path:
                return self._apply_hat(image, hat_image_path, landmarks)
            
            if mod_name == 'other_faces_or_toys' and toy_image_path:
                return self._apply_toy(image, toy_image_path, landmarks)
            
            # Default modifications
            if mod_name == 'roll_pitch_yaw':
                return image.rotate(45, fillcolor=(255, 255, 255))
            
            if mod_name == 'veil_over_face':
                return self._apply_veil(image)
            
            logger.warning(f"Unknown modification type: {mod_name}")
            return image
            
        except Exception as e:
            logger.error(f"Error applying {modification_type.value}: {str(e)}")
            return image
    
    def _apply_background_change(self, image: Image.Image, background_path: str, 
                               landmarks: FacialLandmarks) -> Image.Image:
        """Change background with improved segmentation"""
        try:
            background = Image.open(background_path).resize(image.size).convert('RGB')
            
            # Simple background removal based on color thresholding
            img_array = np.array(image)
            background_array = np.array(background)
            
            # Create mask for white/light background
            gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
            _, mask = cv2.threshold(gray, 240, 255, cv2.THRESH_BINARY_INV)
            
            # Apply morphological operations to clean up mask
            kernel = np.ones((3, 3), np.uint8)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            
            # Create 3-channel mask
            mask_3d = np.stack([mask] * 3, axis=-1) / 255.0
            
            # Blend images
            result = img_array * mask_3d + background_array * (1 - mask_3d)
            return Image.fromarray(result.astype(np.uint8))
            
        except Exception as e:
            logger.error(f"Error changing background: {str(e)}")
            return image
    
    def _apply_hat(self, image: Image.Image, hat_path: str, landmarks: FacialLandmarks) -> Image.Image:
        """Apply hat with better positioning"""
        try:
            hat_image = Image.open(hat_path).convert('RGBA')
            image_with_hat = image.copy().convert('RGBA')
            
            forehead = landmarks.get_forehead()
            left_eye = landmarks.get_left_eye()
            right_eye = landmarks.get_right_eye()
            
            # Calculate hat size based on face width
            face_width = abs(left_eye[0] - right_eye[0]) * 1.8
            hat_width = int(face_width)
            hat_height = int(hat_width * hat_image.size[1] / hat_image.size[0])
            
            hat_resized = hat_image.resize((hat_width, hat_height))
            
            # Position hat above forehead
            hat_x = forehead[0] - hat_width // 2
            hat_y = forehead[1] - hat_height - 30
            
            image_with_hat.paste(hat_resized, (hat_x, hat_y), hat_resized)
            return image_with_hat.convert('RGB')
            
        except Exception as e:
            logger.error(f"Error applying hat: {str(e)}")
            return image
    
    def _apply_toy(self, image: Image.Image, toy_path: str, landmarks: FacialLandmarks) -> Image.Image:
        """Apply toy/object next to face"""
        try:
            toy_image = Image.open(toy_path).convert('RGBA')
            image_with_toy = image.copy().convert('RGBA')
            
            left_cheek = landmarks.get_left_cheek()
            
            # Resize toy
            toy_size = 120
            toy_resized = toy_image.resize((toy_size, toy_size))
            
            # Position toy to the left of face
            toy_x = max(0, left_cheek[0] - toy_size - 30)
            toy_y = left_cheek[1] - toy_size // 2
            
            image_with_toy.paste(toy_resized, (toy_x, toy_y), toy_resized)
            return image_with_toy.convert('RGB')
            
        except Exception as e:
            logger.error(f"Error applying toy: {str(e)}")
            return image
    
    def _apply_veil(self, image: Image.Image) -> Image.Image:
        """Apply veil effect"""
        overlay = Image.new('RGBA', image.size, (255, 255, 255, 100))
        image_rgba = image.convert('RGBA')
        combined = Image.alpha_composite(image_rgba, overlay)
        return combined.convert('RGB')
    
    def generate_all_modifications(self, input_image_path: str, output_folder: str = "output_images",
                                 hat_image_path: Optional[str] = None,
                                 toy_image_path: Optional[str] = None,
                                 background_image_path: Optional[str] = None,
                                 save_config: bool = True) -> Dict[str, str]:
        """Generate all possible modifications and save them"""
        try:
            # Load input image
            image = Image.open(input_image_path)
            logger.info(f"Loaded input image: {input_image_path}")
            
            # Create output directory
            os.makedirs(output_folder, exist_ok=True)
            
            results = {}
            modification_info = {}
            
            # Process each modification
            for modification in ModificationType:
                try:
                    logger.info(f"Applying {modification.value}...")
                    
                    modified_image = self.apply_modification(
                        image, modification,
                        hat_image_path=hat_image_path,
                        toy_image_path=toy_image_path,
                        background_image_path=background_image_path
                    )
                    
                    # Save the modified image
                    output_path = os.path.join(output_folder, f"{modification.value}.jpg")
                    modified_image.save(output_path, format="JPEG", quality=95)
                    
                    results[modification.value] = output_path
                    modification_info[modification.value] = {
                        'status': 'success',
                        'output_path': output_path,
                        'modification_type': modification.value
                    }
                    
                    logger.info(f"✓ Saved: {output_path}")
                    
                except Exception as e:
                    logger.error(f"✗ Failed to apply {modification.value}: {str(e)}")
                    modification_info[modification.value] = {
                        'status': 'failed',
                        'error': str(e),
                        'modification_type': modification.value
                    }
            
            # Save configuration and results
            if save_config:
                config_path = os.path.join(output_folder, "modification_results.json")
                with open(config_path, 'w') as f:
                    json.dump(modification_info, f, indent=2)
                logger.info(f"Saved configuration: {config_path}")
            
            return results
            
        except Exception as e:
            logger.error(f"Error in generate_all_modifications: {str(e)}")
            return {}

def main():
    """Example usage of the enhanced photo modifier"""
    # Initialize the modifier
    modifier = PhotoQualityModifier()
    
    # Paths (update these to your actual file paths)
    input_image_path = "C:\\Users\\Admin\\ALL_PROJECTS\\IM\\01-rounak1.jpg"
    hat_image_path = "C:\\Users\\Admin\\Downloads\\R.png"
    toy_image_path = "C:\\Users\\Admin\\Downloads\\PinkMonkey_Toons.png"
    background_image_path = "C:\\Users\\Admin\\Downloads\\nsu3cSp.jpg"
    output_folder = "C:\\Users\\Admin\\Downloads\\icao\\icao\\Python\\o_i"
    
    # Generate all modifications
    results = modifier.generate_all_modifications(
        input_image_path=input_image_path,
        output_folder=output_folder,
        hat_image_path=hat_image_path,
        toy_image_path=toy_image_path,
        background_image_path=background_image_path
    )
    
    print(f"\nGenerated {len(results)} modified images in '{output_folder}'")
    print("\nSuccessful modifications:")
    for mod_name, path in results.items():
        print(f"  - {mod_name}: {path}")

if __name__ == "__main__":
    main()