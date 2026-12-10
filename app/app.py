from pathlib import Path
from io import BytesIO
import hashlib
import json
import threading

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, UnidentifiedImageError

st.set_page_config(
    page_title="Natural Scene Classification",
    page_icon="🌄", layout="centered"
)
ROOT = Path(__file__).resolve().parent

DISPLAY_NAMES = {
    "buildings": "Buildings", "forest": "Forest", "glacier": "Glacier",
    "mountain": "Mountain", "sea": "Sea", "street": "Street"
}


@st.cache_resource
def load_resources():
    # Load resources once and verify the packaged model identity.
    metadata = json.loads(
        (ROOT / "model_metadata.json").read_text(encoding="utf-8")
    )
    model_path = ROOT / "model.keras"
    actual_hash = hashlib.sha256(model_path.read_bytes()).hexdigest()

    if actual_hash != metadata["model_sha256"]:
        raise ValueError("The model does not match its metadata.")

    model = tf.keras.models.load_model(model_path, compile=False)
    if model.output_shape[-1] != len(metadata["classes"]):
        raise ValueError("The class count does not match the model.")

    # Serialise inference calls to the shared cached model.
    return model, metadata, threading.Lock()


st.title("🌄 Natural Scene Classification")
st.write(
    "Upload a photograph to classify its scene into one of "
    "the six project categories."
)

with st.expander("About the project"):
    st.write(
        "Project 3.6 — scene classification using CNNs and Transfer "
        "Learning. The application uses MobileNetV2 pretrained on "
        "ImageNet, with a classifier adapted to the Intel dataset."
    )

try:
    model, metadata, inference_lock = load_resources()
except Exception:
    st.error(
        "The model cannot be loaded. Check the application files "
        "and library versions."
    )
    st.stop()

uploaded = st.file_uploader(
    "Choose a JPEG or PNG image", type=["jpg", "jpeg", "png"]
)
st.caption(
    "The image is sent to the application server for processing. "
    "The application does not explicitly save it to disk."
)

if uploaded is not None:
    # Validate file size before decoding the uploaded image.
    if uploaded.size > 10 * 1024 * 1024:
        st.error("Choose an image smaller than 10 MB.")
        st.stop()

    image_bytes = uploaded.getvalue()

    try:
        with Image.open(BytesIO(image_bytes)) as source:
            if source.format not in {"JPEG", "PNG"}:
                raise ValueError("Unsupported format.")
            if source.width * source.height > 20_000_000:
                raise ValueError("The image exceeds 20 megapixels.")
            if getattr(source, "n_frames", 1) != 1:
                raise ValueError("Use a static image.")

            source.load()
            preview = source.convert("RGB")

    except (
        UnidentifiedImageError, OSError, ValueError,
        Image.DecompressionBombError
    ) as error:
        st.error(f"The image cannot be processed: {error}")
        st.stop()

    st.image(preview, caption="Uploaded image", width="stretch")

    if st.button("Classify image", type="primary"):
        try:
            # Match the RGB decoding and bilinear resizing used in evaluation.
            tensor = tf.io.decode_image(
                image_bytes, channels=3, expand_animations=False
            )
            tensor = tf.image.resize(
                tensor,
                [metadata["image_size"], metadata["image_size"]],
                method="bilinear"
            )
            tensor = tf.expand_dims(tensor, axis=0)

            # Normalisation is included in the saved model.
            with st.spinner("Classifying image..."):
                with inference_lock:
                    scores = model(tensor, training=False).numpy()[0]

            if (
                len(scores) != len(metadata["classes"])
                or not np.isfinite(scores).all()
                or not np.isclose(scores.sum(), 1.0, atol=1e-3)
            ):
                raise ValueError("Invalid model output.")

        except Exception:
            st.error("Classification could not be completed.")
            st.stop()

        # Display the highest-scoring category and all six class scores.
        predicted_index = int(np.argmax(scores))
        predicted_class = metadata["classes"][predicted_index]

        st.subheader(f"Predicted category: {DISPLAY_NAMES[predicted_class]}")
        st.metric(
            "Model score", f"{100 * float(scores[predicted_index]):.2f}%"
        )

        order = np.argsort(scores)[::-1]
        st.dataframe(
            {
                "Category": [
                    DISPLAY_NAMES[metadata["classes"][index]]
                    for index in order
                ],
                "Score (%)": [
                    round(100 * float(scores[index]), 2)
                    for index in order
                ]
            },
            hide_index=True, width="stretch"
        )
        st.caption(
            "The score does not represent certainty. The model chooses among "
            "known classes even for images from other domains."
        )
