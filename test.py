import os
import pandas as pd
from validator_m1 import validate_passport_photo
from PIL import Image

# 📁 Folder with images
IMAGE_DIR = 'C:\\Users\\Admin\\pr1\\images_new\\validation\\real'

# 📄 List to hold validation results
results = []

# 🧭 Loop through all image files
for filename in os.listdir(IMAGE_DIR):
    if filename.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.jp2')):
        img_path = os.path.join(IMAGE_DIR, filename)
        try:
            # Validate using your function
            result = validate_passport_photo(img_path)
            result['Filename'] = filename
            results.append(result)
        except Exception as e:
            print(f"❌ Error processing {filename}: {e}")
            results.append({'Filename': filename, 'Error': str(e)})

# 🧾 Convert to DataFrame
df = pd.DataFrame(results)

# 🧮 Reorder columns to show filename first
cols = ['Filename'] + [col for col in df.columns if col != 'Filename']
df = df[cols]

# 💾 Save to Excel
df.to_excel('results_all.xlsx', index=False)
print("✅ Results saved to results_all.xlsx")
