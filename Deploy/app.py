import os
import base64
import cv2
import numpy as np
from flask import Flask, request, jsonify, render_template
from deepface import DeepFace
import pickle
from threading import Lock
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)

DATASET_DIR = "dataset"
EMBEDDINGS_PATH = "embeddings.pkl"
lock = Lock()

# Create directories if they don't exist
if not os.path.exists(DATASET_DIR):
    os.makedirs(DATASET_DIR)

# Enhanced embeddings database structure with backward compatibility
if os.path.exists(EMBEDDINGS_PATH):
    with open(EMBEDDINGS_PATH, "rb") as f:
        embeddings_db = pickle.load(f)
        # Ensure the database has the new structure
        if "samples_count" not in embeddings_db:
            embeddings_db["samples_count"] = {}
            # Count samples for each name
            for name in embeddings_db["names"]:
                embeddings_db["samples_count"][name] = embeddings_db["samples_count"].get(name, 0) + 1
        if "metadata" not in embeddings_db:
            embeddings_db["metadata"] = {"version": "2.0", "total_embeddings": len(embeddings_db["embeddings"])}
else:
    embeddings_db = {
        "embeddings": [],
        "names": [],
        "samples_count": {},
        "metadata": {"version": "2.0", "total_embeddings": 0}
    }

def save_embeddings_db():
    with open(EMBEDDINGS_PATH, "wb") as f:
        pickle.dump(embeddings_db, f)

def preprocess_base64_img(base64_img):
    try:
        if "," in base64_img:
            header, encoded = base64_img.split(",", 1)
        else:
            encoded = base64_img
        
        data = base64.b64decode(encoded)
        nparr = np.frombuffer(data, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img is None:
            raise ValueError("Could not decode image")
            
        return img
    except Exception as e:
        logger.error(f"Error preprocessing image: {str(e)}")
        raise

def normalize(vec):
    vec = np.array(vec)
    norm = np.linalg.norm(vec)
    if norm == 0:
        return vec
    return vec / norm

def get_face_embedding(img):
    """Enhanced face embedding extraction with better error handling"""
    try:
        # Try with Facenet and opencv detector (more reliable)
        embedding_obj = DeepFace.represent(
            img_path=img, 
            model_name="Facenet", 
            enforce_detection=False,  # Changed to False to handle edge cases
            detector_backend="opencv",
            align=True
        )
    except Exception as e:
        logger.warning(f"Facenet with opencv failed: {str(e)}")
        try:
            # Try with different detector
            embedding_obj = DeepFace.represent(
                img_path=img, 
                model_name="Facenet", 
                enforce_detection=False,
                detector_backend="ssd",
                align=True
            )
        except Exception as e2:
            logger.warning(f"Facenet with ssd failed: {str(e2)}")
            try:
                # Final fallback to VGG-Face
                embedding_obj = DeepFace.represent(
                    img_path=img, 
                    model_name="VGG-Face", 
                    enforce_detection=False,
                    detector_backend="opencv",
                    align=True
                )
            except Exception as e3:
                logger.error(f"All embedding methods failed: {str(e3)}")
                raise Exception("Could not extract face features from the image")
    
    # Handle both list and single object responses
    if isinstance(embedding_obj, list) and len(embedding_obj) > 0:
        embedding = embedding_obj[0]["embedding"]
    elif hasattr(embedding_obj, 'embedding'):
        embedding = embedding_obj.embedding
    else:
        embedding = embedding_obj
    
    return normalize(embedding)

def enhance_image(img):
    """Image enhancement for better face recognition"""
    try:
        # Convert to LAB color space for better lighting normalization
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        
        # Apply CLAHE to L channel for contrast enhancement
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        l = clahe.apply(l)
        
        # Merge back and convert to BGR
        enhanced_lab = cv2.merge([l, a, b])
        enhanced_img = cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)
        
        return enhanced_img
    except Exception as e:
        logger.warning(f"Image enhancement failed, using original: {str(e)}")
        return img

def cosine_similarity(a, b):
    a = np.array(a)
    b = np.array(b)
    dot_product = np.dot(a, b)
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    
    if norm_a == 0 or norm_b == 0:
        return 0.0
    
    return dot_product / (norm_a * norm_b)

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/register", methods=["POST"])
def register():
    data = request.json
    name = data.get("name", "").strip()
    img_b64 = data.get("image")

    if not name or not img_b64:
        return jsonify({"success": False, "message": "Name or image missing."}), 400

    # Check if name already exists
    with lock:
        if name in embeddings_db["samples_count"]:
            return jsonify({"success": False, "message": f"Name '{name}' already exists. Use a different name."}), 400

    try:
        img = preprocess_base64_img(img_b64)
        
        # Enhance image for better recognition
        enhanced_img = enhance_image(img)
        
        # Save original image
        filename = f"{name}_{embeddings_db['samples_count'].get(name, 0) + 1}.jpg"
        filepath = os.path.join(DATASET_DIR, filename)
        cv2.imwrite(filepath, img)
        
        # Get embedding from enhanced image
        embedding = get_face_embedding(enhanced_img)
        
        with lock:
            embeddings_db["embeddings"].append(embedding)
            embeddings_db["names"].append(name)
            embeddings_db["samples_count"][name] = embeddings_db["samples_count"].get(name, 0) + 1
            embeddings_db["metadata"]["total_embeddings"] = len(embeddings_db["embeddings"])
            save_embeddings_db()

        logger.info(f"Successfully registered face for: {name}")
        return jsonify({"success": True, "message": f"Face registered for {name}."})

    except Exception as e:
        logger.error(f"Registration error: {str(e)}")
        return jsonify({"success": False, "message": f"Face not detected or error: {str(e)}"}), 400

@app.route("/recognize", methods=["POST"])
def recognize():
    data = request.json
    img_b64 = data.get("image")
    if not img_b64:
        return jsonify({"success": False, "message": "Image missing."}), 400

    try:
        img = preprocess_base64_img(img_b64)
        enhanced_img = enhance_image(img)

        # Use multiple face detection methods
        recognized_faces = []
        
        # Method 1: Try DeepFace face detection first
        try:
            face_objs = DeepFace.extract_faces(
                img_path=enhanced_img,
                detector_backend="opencv",
                enforce_detection=False,
                align=True
            )
            
            for face_obj in face_objs:
                if "facial_area" in face_obj:
                    x, y, w, h = (face_obj["facial_area"]["x"], face_obj["facial_area"]["y"], 
                                 face_obj["facial_area"]["w"], face_obj["facial_area"]["h"])
                    
                    face_img = enhanced_img[y:y+h, x:x+w]
                    
                    try:
                        embedding = get_face_embedding(face_img)
                        
                        max_sim = -1
                        identity = "Unknown"
                        confidence = 0.0

                        # Calculate similarity with all stored embeddings
                        for db_emb, db_name in zip(embeddings_db["embeddings"], embeddings_db["names"]):
                            sim = cosine_similarity(embedding, db_emb)
                            if sim > max_sim:
                                max_sim = sim
                                identity = db_name
                                confidence = sim

                        # Adjust threshold based on requirements
                        if max_sim > 0.6:  # Increased threshold for better accuracy
                            recognized_faces.append({
                                "box": [int(x), int(y), int(w), int(h)], 
                                "name": identity,
                                "confidence": round(confidence * 100, 2)
                            })
                        else:
                            recognized_faces.append({
                                "box": [int(x), int(y), int(w), int(h)], 
                                "name": "Unknown",
                                "confidence": round(confidence * 100, 2)
                            })
                            
                    except Exception as e:
                        logger.warning(f"Face embedding failed: {str(e)}")
                        recognized_faces.append({
                            "box": [int(x), int(y), int(w), int(h)], 
                            "name": "Unknown",
                            "confidence": 0.0
                        })
                        
        except Exception as e:
            logger.warning(f"DeepFace face detection failed: {str(e)}")
            # Fallback to OpenCV Haar cascades
            try:
                face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
                gray = cv2.cvtColor(enhanced_img, cv2.COLOR_BGR2GRAY)
                faces = face_cascade.detectMultiScale(gray, 1.1, 4, minSize=(30, 30))

                for (x, y, w, h) in faces:
                    recognized_faces.append({
                        "box": [int(x), int(y), int(w), int(h)], 
                        "name": "Unknown",
                        "confidence": 0.0
                    })
            except Exception as e2:
                logger.error(f"All face detection methods failed: {str(e2)}")

        return jsonify({"success": True, "faces": recognized_faces})

    except Exception as e:
        logger.error(f"Recognition error: {str(e)}")
        return jsonify({"success": False, "message": str(e)}), 500

@app.route("/database_info", methods=["GET"])
def database_info():
    """Get information about the current database"""
    with lock:
        total_people = len(embeddings_db["samples_count"])
        total_embeddings = embeddings_db["metadata"]["total_embeddings"]
        
        return jsonify({
            "success": True,
            "total_people": total_people,
            "total_embeddings": total_embeddings,
            "people": list(embeddings_db["samples_count"].keys())
        })

@app.route("/delete_user", methods=["POST"])
def delete_user():
    """Delete a user and all their data"""
    data = request.json
    name = data.get("name", "").strip()
    
    if not name:
        return jsonify({"success": False, "message": "Name is required."}), 400
    
    with lock:
        if name not in embeddings_db["samples_count"]:
            return jsonify({"success": False, "message": f"User '{name}' not found."}), 404
        
        # Remove all embeddings for this user
        indices_to_remove = [i for i, db_name in enumerate(embeddings_db["names"]) if db_name == name]
        
        # Remove in reverse order to maintain index integrity
        for index in sorted(indices_to_remove, reverse=True):
            embeddings_db["embeddings"].pop(index)
            embeddings_db["names"].pop(index)
        
        # Remove from samples count
        del embeddings_db["samples_count"][name]
        
        # Update metadata
        embeddings_db["metadata"]["total_embeddings"] = len(embeddings_db["embeddings"])
        
        # Delete image files
        try:
            for filename in os.listdir(DATASET_DIR):
                if filename.startswith(f"{name}_"):
                    filepath = os.path.join(DATASET_DIR, filename)
                    if os.path.exists(filepath):
                        os.remove(filepath)
        except Exception as e:
            logger.warning(f"Error deleting image files for {name}: {str(e)}")
        
        save_embeddings_db()
        
        logger.info(f"Successfully deleted user: {name}")
        return jsonify({"success": True, "message": f"User '{name}' and all their data have been deleted."})

@app.route("/check_username", methods=["POST"])
def check_username():
    """Check if username is available"""
    data = request.json
    name = data.get("name", "").strip()
    
    if not name:
        return jsonify({"success": False, "available": False, "message": "Username is required."}), 400
    
    with lock:
        available = name not in embeddings_db["samples_count"]
        
        return jsonify({
            "success": True,
            "available": available,
            "message": f"Username '{name}' is {'available' if available else 'already taken'}."
        })

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)