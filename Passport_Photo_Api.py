from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import JSONResponse
import shutil
import os
import uuid
import json

import numpy as np
#from validator_m1 import validate_passport_photo
from validator_mtcnn import validate_passport_photo_mtcnn
from validator_mediapipe import validate_passport_photo_mediapipe

app = FastAPI()
UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

@app.post("/validate")
async def validate_photo(
    file: UploadFile = File(...),
    age: int = Form(None),
    method: str = Form("")  # Options: dlib, mediapipe, mtcnn
):
    # Save uploaded file
    file_ext = os.path.splitext(file.filename)[1].lower()
    filename = f"{uuid.uuid4().hex}{file_ext}"
    file_path = os.path.join(UPLOAD_DIR, filename)

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    # Run validation
    try:
        if method.lower() == "mediapipe":
            results = validate_passport_photo_mediapipe(file_path)
        elif method.lower() == "mtcnn":  # default to mtcnn
            results = validate_passport_photo_mtcnn(file_path, age=age)
        # else:  # default to dlib
        #     results = validate_passport_photo(file_path, age=age)

        # Ensure JSON serializability
        def convert(o):
            if isinstance(o, (np.integer, np.floating)):
                return o.item()
            if isinstance(o, (np.ndarray,)):
                return o.tolist()
            raise TypeError(f"Object of type {type(o)} is not JSON serializable")

        safe_results = json.loads(json.dumps(results, default=convert))
        return JSONResponse(content=safe_results)

    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})

    finally:
        if os.path.exists(file_path):
            os.remove(file_path)

@app.get("/")
def root():
    return {"message": "Passport photo validation API is running."}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("Passport_Photo_Api:app", host="0.0.0.0", port=8000, reload=True)
