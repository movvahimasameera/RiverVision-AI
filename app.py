
import streamlit as st
import torch
import cv2
import pandas as pd
import tempfile
import time
import os

from ultralytics import YOLO
from PIL import Image
from pathlib import Path


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="RiverVision AI",
    page_icon="🌊",
    layout="wide"
)


# ==========================================
# 2. DEVICE AND MODEL CONFIGURATION
# ==========================================

device = "mps" if torch.backends.mps.is_available() else "cpu"

BASE_DIR = Path(__file__).parent

MODEL_PATH = BASE_DIR / (
    "checkpoints/yolo/yolov8n_rivervision/weights/best.pt"
)

COMPARISON_PATH = BASE_DIR / (
    "checkpoints/final_model_comparison/final_model_comparison.csv"
)


# ==========================================
# 3. LOAD TRAINED MODEL
# ==========================================

@st.cache_resource
def load_model():
    return YOLO(str(MODEL_PATH))


if not MODEL_PATH.exists():
    st.error(f"Model file not found: {MODEL_PATH}")
    st.stop()

model = load_model()


# ==========================================
# 4. SIDEBAR NAVIGATION
# ==========================================

st.sidebar.title("🌊 RiverVision AI")

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Image Detection",
        "Video Detection",
        "Model Comparison",
        "About Project"
    ]
)

st.sidebar.divider()

st.sidebar.subheader("Detection Settings")

confidence = st.sidebar.slider(
    "Confidence Threshold",
    min_value=0.05,
    max_value=0.95,
    value=0.25,
    step=0.05
)

st.sidebar.write("Model: YOLOv8n")
st.sidebar.write(f"Device: {device.upper()}")

st.sidebar.divider()

st.sidebar.caption(
    "RiverVision AI | Environmental Monitoring"
)


# ==========================================
# 5. HOME PAGE
# ==========================================

if page == "Home":

    st.title("🌊 RiverVision AI")

    st.subheader(
        "Intelligent River Waste and Vegetation Detection"
    )

    st.write(
        "RiverVision AI is a deep learning-based "
        "environmental monitoring system designed to "
        "detect floating waste and river vegetation "
        "in images and videos."
    )

    st.divider()

    st.header("Project Highlights")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Detection Classes", "2")
    col2.metric("Models Compared", "2")
    col3.metric("Recorded Video FPS", "29.39")
    col4.metric("Selected Model", "YOLOv8n")

    st.caption(
        "FPS measured during the original MacBook video experiment."
    )

    st.divider()

    st.header("Detection Categories")

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("🗑️ Floating Waste")

        st.write(
            "Detects floating garbage, plastic waste "
            "and other unwanted materials in rivers."
        )

    with col2:

        st.subheader("🌿 River Vegetation")

        st.write(
            "Detects aquatic plants and vegetation "
            "present in river environments."
        )

    st.divider()

    st.header("Application Features")

    st.markdown("""
    - Image-based object detection
    - Near-real-time video processing
    - Bounding boxes and confidence scores
    - Object counting
    - Model performance comparison
    - Adjustable confidence threshold
    """)


# ==========================================
# 6. IMAGE DETECTION PAGE
# ==========================================

elif page == "Image Detection":

    st.title("📷 Image Detection")

    st.write(
        "Upload a river image to detect floating waste "
        "and river vegetation."
    )

    uploaded_file = st.file_uploader(
        "Upload an image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:

        image = Image.open(uploaded_file).convert("RGB")

        if st.button("Detect Objects", type="primary"):

            with st.spinner("Detecting objects..."):

                results = model.predict(
                    source=image,
                    conf=confidence,
                    imgsz=640,
                    device=device,
                    verbose=False
                )

                detected_image = results[0].plot()

                detected_rgb = cv2.cvtColor(
                    detected_image,
                    cv2.COLOR_BGR2RGB
                )

                classes = results[0].boxes.cls.cpu().tolist()

                waste_count = classes.count(0)
                vegetation_count = classes.count(1)

                success, buffer = cv2.imencode(
                    ".jpg",
                    detected_image
                )

                st.session_state["image_result"] = {
                    "file": uploaded_file.getvalue(),
                    "confidence": confidence,
                    "image": detected_rgb,
                    "waste": waste_count,
                    "vegetation": vegetation_count,
                    "total": len(classes),
                    "download": buffer.tobytes() if success else None
                }

        result = st.session_state.get("image_result")

        if (
            result is not None
            and result["file"] == uploaded_file.getvalue()
            and result["confidence"] == confidence
        ):

            st.success("Detection completed successfully!")

            col1, col2 = st.columns(2)

            with col1:

                st.subheader("Original Image")
                st.image(image)

            with col2:

                st.subheader("Detected Image")
                st.image(result["image"])

            st.divider()

            st.subheader("Detection Summary")

            col1, col2, col3 = st.columns(3)

            col1.metric("Floating Waste", result["waste"])
            col2.metric("River Vegetation", result["vegetation"])
            col3.metric("Total Detections", result["total"])

        else:

            st.subheader("Original Image")
            st.image(image, width=600)


# ==========================================
# 7. VIDEO DETECTION PAGE
# ==========================================

elif page == "Video Detection":

    st.title("🎥 Video Detection")

    st.write(
        "Upload a river video to detect floating waste "
        "and river vegetation in individual frames."
    )

    uploaded_video = st.file_uploader(
        "Upload a river video",
        type=["mp4", "avi", "mov"]
    )

    if uploaded_video is not None:

        st.subheader("Original Video")

        left, center, right = st.columns([1, 3, 1])

        with center:
            st.video(uploaded_video)

        if st.button("Process Video", type="primary"):

            st.session_state.pop("video_result", None)

            input_path = None
            output_path = None
            cap = None
            writer = None

            try:

                # Create temporary input video

                suffix = Path(uploaded_video.name).suffix

                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=suffix
                ) as temp_video:

                    temp_video.write(uploaded_video.getvalue())
                    input_path = temp_video.name

                # Read input video

                cap = cv2.VideoCapture(input_path)

                if not cap.isOpened():
                    raise ValueError("Unable to open video.")

                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                fps = cap.get(cv2.CAP_PROP_FPS)

                total_frames = int(
                    cap.get(cv2.CAP_PROP_FRAME_COUNT)
                )

                if fps <= 0:
                    fps = 30

                # Create output video

                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=".mp4"
                ) as temp_output:

                    output_path = temp_output.name

                fourcc = cv2.VideoWriter_fourcc(*"mp4v")

                writer = cv2.VideoWriter(
                    output_path,
                    fourcc,
                    fps,
                    (width, height)
                )

                if not writer.isOpened():
                    raise ValueError("Unable to create output video.")

                progress_bar = st.progress(0)
                status = st.empty()
                left, center, right = st.columns([1, 3, 1])
                with center:
                    frame_preview = st.empty()

                processed_frames = 0

                start_time = time.time()

                # Process each frame

                while True:

                    ret, frame = cap.read()

                    if not ret:
                        break

                    results = model.predict(
                        source=frame,
                        conf=confidence,
                        imgsz=640,
                        device=device,
                        verbose=False
                    )

                    annotated_frame = results[0].plot()

                    writer.write(annotated_frame)

                    processed_frames += 1

                    # Update preview every 10 frames

                    if processed_frames % 10 == 0:

                        frame_preview.image(
                            annotated_frame,
                            channels="BGR",
                            caption="Detection Preview"
                        )

                        if total_frames > 0:

                            progress = min(
                                processed_frames / total_frames,
                                1.0
                            )

                            progress_bar.progress(progress)

                        status.write(
                            f"Processed {processed_frames} frames"
                        )

                cap.release()
                writer.release()

                total_time = time.time() - start_time

                if processed_frames == 0:
                    raise ValueError("No video frames were processed.")

                processing_fps = (
                    processed_frames / total_time
                )

                progress_bar.progress(100)
                status.success("Video processing completed!")

                frame_preview.empty()

                # Store video results

                with open(output_path, "rb") as video_file:

                    st.session_state["video_result"] = {
                        "file_id": uploaded_video.file_id,
                        "confidence": confidence,
                        "video": video_file.read(),
                        "frames": processed_frames,
                        "fps": processing_fps,
                        "time": total_time
                    }

            except Exception as error:

                st.error(f"Video processing failed: {error}")

            finally:

                if cap is not None:
                    cap.release()

                if writer is not None:
                    writer.release()

                if input_path and os.path.exists(input_path):
                    os.remove(input_path)

                if output_path and os.path.exists(output_path):
                    os.remove(output_path)

        # Display saved video results

        video_result = st.session_state.get("video_result")

        if (
            video_result is not None
            and video_result["file_id"] == uploaded_video.file_id
            and video_result["confidence"] == confidence
        ):

            st.divider()

            st.subheader("Video Processing Summary")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Processed Frames",
                video_result["frames"]
            )

            col2.metric(
                "Processing FPS",
                round(video_result["fps"], 2)
            )

            col3.metric(
                "Processing Time",
                f'{video_result["time"]:.2f} sec'
            )

            st.subheader("Detected Video")

            left, center, right = st.columns([1, 3, 1])

            with center:
                st.video(
                    video_result["video"],
                    format="video/mp4"
                )

# ==========================================
# 8. MODEL COMPARISON PAGE
# ==========================================

elif page == "Model Comparison":

    st.title("📊 Model Comparison")

    st.write(
        "Performance comparison between the optimized "
        "Custom CNN and fine-tuned YOLOv8n."
    )

    if COMPARISON_PATH.exists():

        comparison_df = pd.read_csv(
            COMPARISON_PATH,
            index_col=0
        )

        st.subheader("Overall Model Performance")

        st.dataframe(comparison_df.round(4))

        # Detection metrics

        st.subheader("Detection Performance")

        detection_metrics = [
            "Precision",
            "Recall",
            "F1 Score",
            "Mean IoU"
        ]

        available_metrics = [
            metric for metric in detection_metrics
            if metric in comparison_df.index
        ]

        if available_metrics:

            detection_df = (
                comparison_df.loc[available_metrics] * 100
            )

            st.bar_chart(detection_df)

            st.caption("Detection performance in percentage.")

        # mAP comparison

        st.subheader("Mean Average Precision Comparison")

        map_metrics = [
            "mAP@50",
            "mAP@75",
            "mAP@50-95",
            "mAR@100"
        ]

        available_metrics = [
            metric for metric in map_metrics
            if metric in comparison_df.index
        ]

        if available_metrics:

            map_df = (
                comparison_df.loc[available_metrics] * 100
            )

            st.bar_chart(map_df)

            st.caption("mAP and mAR values in percentage.")

        # Speed comparison

        st.subheader("Forward-Pass Speed Comparison")

        if "FPS" in comparison_df.index:

            st.bar_chart(
                comparison_df.loc[["FPS"]].T
            )

        # Model complexity

        st.subheader("Model Complexity")

        if "Total Parameters" in comparison_df.index:

            st.bar_chart(
                comparison_df.loc[["Total Parameters"]].T
            )

        # Training time

        st.subheader("Training Time Comparison")

        if "Training Time (Minutes)" in comparison_df.index:

            st.bar_chart(
                comparison_df.loc[
                    ["Training Time (Minutes)"]
                ].T
            )

        st.divider()

        st.subheader("Final Model Selection")

        st.success("Selected Model: Fine-tuned YOLOv8n")

        st.write(
            "YOLOv8n achieved better precision, recall, "
            "F1 score and mAP than the Custom CNN."
        )

        st.write(
            "The Custom CNN achieved faster forward-pass "
            "inference with fewer parameters."
        )

    else:

        st.warning(
            "Model comparison CSV file was not found."
        )

        st.write(COMPARISON_PATH)


# ==========================================
# 9. ABOUT PROJECT PAGE
# ==========================================

elif page == "About Project":

    st.title("ℹ️ About RiverVision AI")

    st.header("Project Overview")

    st.write(
        "RiverVision AI is an AI-powered environmental "
        "monitoring prototype that detects floating waste "
        "and river vegetation using deep learning."
    )

    st.header("Problem Statement")

    st.write(
        "Manual river monitoring is time-consuming. "
        "This project explores automated object detection "
        "to support environmental monitoring."
    )

    st.header("Dataset")

    st.write(
        "Floating Waste and River Vegetation Dataset"
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Training Images", "1,096")
    col2.metric("Validation Images", "310")
    col3.metric("Testing Images", "158")

    st.header("Project Methodology")

    st.markdown("""
    1. Dataset collection and exploration
    2. Data cleaning and preprocessing
    3. Custom CNN architecture development
    4. Custom CNN training and optimization
    5. YOLOv8n transfer learning
    6. Model evaluation and comparison
    7. Image and video object detection
    8. Streamlit application development
    """)

    st.header("Technologies Used")

    st.markdown("""
    - Python
    - PyTorch
    - Convolutional Neural Networks
    - YOLOv8n
    - OpenCV
    - NumPy
    - Pandas
    - Matplotlib
    - Streamlit
    """)

    st.header("Applications")

    st.markdown("""
    - River pollution monitoring
    - Floating waste identification
    - Aquatic vegetation monitoring
    - Environmental research
    - Support for river cleaning initiatives
    """)

    st.header("Limitations")

    st.write(
        "Detection performance depends on image quality, "
        "lighting, object size and training data. "
        "The application is a research prototype and "
        "may miss objects or produce incorrect detections."
    )

    st.header("Future Enhancements")

    st.markdown("""
    - Improve detection accuracy
    - Expand the training dataset
    - Waste severity estimation
    - Drone-based river monitoring
    - Object tracking
    """)

    st.divider()

    st.caption(
        "RiverVision AI — Deep Learning for Environmental Monitoring"
    )
