import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
from PIL import Image
import streamlit as st

st.set_page_config(page_title="Face Mesh Detection", layout="centered")
st.title("468 3D Face Mesh Detection")
st.write("Upload a photo or take a picture with your webcam to detect 468 facial landmarks using MediaPipe.")

show_points = st.sidebar.checkbox("Show Landmark Dots", value=True)
show_contours = st.sidebar.checkbox("Show Mesh Connections", value=True)
max_faces = st.sidebar.slider("Max Faces to Detect", 1, 5, 2)

mode = st.radio("Choose Input Method:", ["Upload an Image", "Use Webcam Snapshot"])

image_file = None
if mode == "Upload an Image":
    image_file = st.file_uploader("Upload a face image", type=["jpg", "jpeg", "png"])
else:
    image_file = st.camera_input("Take a photo")

@st.cache_resource
def load_landmarker(num_faces):
    base_options = python.BaseOptions(model_asset_path="face_landmarker.task")
    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        output_face_blendshapes=False,
        output_facial_transformation_matrixes=False,
        num_faces=num_faces,
    )
    return vision.FaceLandmarker.create_from_options(options)

if image_file is not None:
    image_rgb = np.array(Image.open(image_file).convert("RGB"))
    annotated = image_rgb.copy()
    h, w, _ = annotated.shape

    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
    detector = load_landmarker(max_faces)
    results = detector.detect(mp_image)

    if results.face_landmarks:
        for face_landmarks in results.face_landmarks:
            if show_contours:
                for conn in vision.FaceLandmarksConnections.FACE_LANDMARKS_TESSELATION:
                    start = face_landmarks[conn.start]
                    end = face_landmarks[conn.end]
                    cv2.line(
                        annotated,
                        (int(start.x * w), int(start.y * h)),
                        (int(end.x * w), int(end.y * h)),
                        (200, 200, 200),
                        1,
                    )
            if show_points:
                for lm in face_landmarks:
                    cv2.circle(annotated, (int(lm.x * w), int(lm.y * h)), 1, (0, 255, 0), -1)

        st.success(f"Detected {len(results.face_landmarks)} face(s)!")
        st.image(annotated, caption="Detected 468 Face Landmarks", use_container_width=True)
    else:
        st.warning("No face detected. Try a clearer image with better lighting.")