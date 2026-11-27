import streamlit as st
import cv2
import torch
import tempfile
import time

from ultralytics import YOLO
from PIL import Image
from pathlib import Path


# Page configuration
st.set_page_config(
    page_title="RiverVision AI",
    page_icon="🌊",
    layout="wide"
)


# Device configuration
device = "mps" if torch.backends.mps.is_available() else "cpu"


# Load trained model
@st.cache_resource
def load_model():

    model_path = (
        Path(__file__).parent
        / "checkpoints/yolo/yolov8n_rivervision/weights/best.pt"
    )

    return YOLO(str(model_path))


model = load_model()


# Sidebar navigation
st.sidebar.title("🌊 RiverVision AI")

page = st.sidebar.radio(
    "Navigation",
    ["Home", "Image Detection", "Video Detection"]
)

confidence = st.sidebar.slider(
    "Confidence Threshold",
    min_value=0.10,
    max_value=1.0,
    value=0.25,
    step=0.05
)


# HOME PAGE
if page == "Home":

    st.title("🌊 RiverVision AI")

    st.subheader(
        "Floating Waste and River Vegetation Detection"
    )

    st.write(
        """
        RiverVision AI is a deep learning-based environmental
        monitoring system designed to detect floating waste
        and river vegetation in images and videos.
        """
    )

    st.divider()

    st.subheader("Detection Categories")

    col1, col2 = st.columns(2)

    with col1:
        st.info("Floating Waste")
        st.write(
            "Detects floating garbage and waste materials."
        )

    with col2:
        st.info("River Vegetation")
        st.write(
            "Detects vegetation present in river environments."
        )

    st.divider()

    st.subheader("Project Highlights")

    col1, col2, col3 = st.columns(3)

    col1.metric("Detection Classes", 2)
    col2.metric("Detection Model", "YOLOv8n")
    col3.metric("Video Benchmark FPS", 29.39)

    st.subheader("Technologies Used")

    st.write(
        "Python | PyTorch | YOLOv8 | OpenCV | Streamlit"
    )


# IMAGE DETECTION PAGE
elif page == "Image Detection":

    st.title("Image Detection")

    uploaded_image = st.file_uploader(
        "Upload a river image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_image is not None:

        image = Image.open(uploaded_image).convert("RGB")

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Original Image")
            st.image(image)

        if st.button("Detect Objects"):

            with st.spinner("Detecting objects..."):

                results = model.predict(
                    source=image,
                    conf=confidence,
                    device=device,
                    verbose=False
                )

                result = results[0]

                detected_image = result.plot()

                detected_image = cv2.cvtColor(
                    detected_image,
                    cv2.COLOR_BGR2RGB
                )

            with col2:
                st.subheader("Detected Image")
                st.image(detected_image)

            # Count detected objects
            classes = result.boxes.cls.cpu().tolist()

            floating_waste = classes.count(0)
            river_vegetation = classes.count(1)

            st.subheader("Detection Summary")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Floating Waste",
                floating_waste
            )

            col2.metric(
                "River Vegetation",
                river_vegetation
            )

            col3.metric(
                "Total Objects",
                len(classes)
            )

            st.success("Image detection completed!")


# VIDEO DETECTION PAGE
elif page == "Video Detection":

    st.title("Video Detection")

    uploaded_video = st.file_uploader(
        "Upload a river video",
        type=["mp4", "mov", "avi"]
    )

    if uploaded_video is not None:

        st.subheader("Original Video")

        left, center, right = st.columns([1, 3, 1])

        with center:
            st.video(uploaded_video)

        if st.button("Process Video"):

            # Save uploaded video temporarily
            with tempfile.TemporaryDirectory() as temp_dir:

                video_path = Path(temp_dir) / uploaded_video.name

                video_path.write_bytes(
                    uploaded_video.getvalue()
                )

                cap = cv2.VideoCapture(str(video_path))

                if not cap.isOpened():
                    st.error("Unable to open the video.")
                    st.stop()

                total_frames = int(
                    cap.get(cv2.CAP_PROP_FRAME_COUNT)
                )

                progress_bar = st.progress(0)

                left, center, right = st.columns([1, 3, 1])

                with center:
                    frame_placeholder = st.empty()

                fps_placeholder = st.empty()

                processed_frames = 0
                start_time = time.time()

                try:

                    while cap.isOpened():

                        success, frame = cap.read()

                        if not success:
                            break

                        results = model.predict(
                            source=frame,
                            conf=confidence,
                            device=device,
                            verbose=False
                        )

                        annotated_frame = results[0].plot()

                        annotated_frame = cv2.cvtColor(
                            annotated_frame,
                            cv2.COLOR_BGR2RGB
                        )

                        processed_frames += 1

                        elapsed_time = time.time() - start_time

                        processing_fps = (
                            processed_frames / elapsed_time
                        )

                        # Display detected frame
                        frame_placeholder.image(
                            annotated_frame
                        )

                        fps_placeholder.write(
                            f"Processing FPS: {processing_fps:.2f}"
                        )

                        if total_frames > 0:

                            progress_bar.progress(
                                min(
                                    processed_frames / total_frames,
                                    1.0
                                )
                            )

                finally:
                    cap.release()

                total_time = time.time() - start_time

                if processed_frames > 0:

                    st.success("Video detection completed!")

                    st.subheader("Video Detection Summary")

                    col1, col2, col3 = st.columns(3)

                    col1.metric(
                        "Processed Frames",
                        processed_frames
                    )

                    col2.metric(
                        "Processing Time",
                        f"{total_time:.2f} sec"
                    )

                    col3.metric(
                        "Average FPS",
                        f"{processed_frames / total_time:.2f}"
                    )

                else:
                    st.error("No video frames could be processed.")


# Sidebar footer
st.sidebar.divider()
st.sidebar.caption(
    "RiverVision AI | Environmental Monitoring"
)