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
    page_icon="🌄",
    layout="centered"
)

ROOT = Path(__file__).resolve().parent

DISPLAY_NAMES = {
    "buildings": "Clădiri",
    "forest": "Pădure",
    "glacier": "Ghețar",
    "mountain": "Munte",
    "sea": "Mare",
    "street": "Stradă"
}


@st.cache_resource
def load_resources():
    metadata = json.loads(
        (ROOT / "model_metadata.json").read_text(encoding="utf-8")
    )

    model_path = ROOT / "model.keras"
    actual_hash = hashlib.sha256(model_path.read_bytes()).hexdigest()

    if actual_hash != metadata["model_sha256"]:
        raise ValueError("Modelul nu corespunde metadatelor.")

    model = tf.keras.models.load_model(model_path, compile=False)

    if model.output_shape[-1] != len(metadata["classes"]):
        raise ValueError("Numărul claselor nu corespunde modelului.")

    return model, metadata, threading.Lock()


st.title("🌄 Natural Scene Classification")
st.write(
    "Încarcă o fotografie pentru clasificarea scenei în una dintre "
    "cele șase categorii ale proiectului."
)

with st.expander("Despre proiect"):
    st.write(
        "Proiect 3.6 — clasificarea scenelor folosind CNN și Transfer "
        "Learning. Aplicația utilizează MobileNetV2 preantrenat pe "
        "ImageNet, cu un clasificator adaptat datasetului Intel."
    )

try:
    model, metadata, inference_lock = load_resources()
except Exception:
    st.error(
        "Modelul nu poate fi încărcat. Verifică fișierele aplicației "
        "și versiunile bibliotecilor."
    )
    st.stop()

uploaded = st.file_uploader(
    "Alege o imagine JPEG sau PNG",
    type=["jpg", "jpeg", "png"]
)

st.caption(
    "Imaginea este transmisă serverului aplicației pentru procesare. "
    "Aplicația nu o salvează explicit pe disc."
)

if uploaded is not None:
    if uploaded.size > 10 * 1024 * 1024:
        st.error("Alege o imagine mai mică de 10 MB.")
        st.stop()

    image_bytes = uploaded.getvalue()

    try:
        with Image.open(BytesIO(image_bytes)) as source:
            if source.format not in {"JPEG", "PNG"}:
                raise ValueError("Format nesuportat.")

            if source.width * source.height > 20_000_000:
                raise ValueError("Imaginea depășește 20 de megapixeli.")

            if getattr(source, "n_frames", 1) != 1:
                raise ValueError("Folosește o imagine statică.")

            source.load()
            preview = source.convert("RGB")

    except (
        UnidentifiedImageError,
        OSError,
        ValueError,
        Image.DecompressionBombError
    ) as error:
        st.error(f"Imaginea nu poate fi procesată: {error}")
        st.stop()

    st.image(preview, caption="Imagine încărcată", width="stretch")

    if st.button("Clasifică imaginea", type="primary"):
        try:
            # Același flux de decodare/redimensionare ca la evaluare.
            tensor = tf.io.decode_image(
                image_bytes,
                channels=3,
                expand_animations=False
            )
            tensor = tf.image.resize(
                tensor,
                [metadata["image_size"], metadata["image_size"]],
                method="bilinear"
            )
            tensor = tf.expand_dims(tensor, axis=0)

            # Normalizarea este deja inclusă în model.
            with st.spinner("Se clasifică imaginea..."):
                with inference_lock:
                    scores = model(tensor, training=False).numpy()[0]

            if (
                len(scores) != len(metadata["classes"])
                or not np.isfinite(scores).all()
                or not np.isclose(scores.sum(), 1.0, atol=1e-3)
            ):
                raise ValueError("Ieșire invalidă a modelului.")

        except Exception:
            st.error("Clasificarea nu a putut fi efectuată.")
            st.stop()

        predicted_index = int(np.argmax(scores))
        predicted_class = metadata["classes"][predicted_index]

        st.subheader(
            f"Categoria prezisă: {DISPLAY_NAMES[predicted_class]}"
        )
        st.metric(
            "Scorul modelului",
            f"{100 * float(scores[predicted_index]):.2f}%"
        )

        order = np.argsort(scores)[::-1]

        st.dataframe(
            {
                "Categorie": [
                    DISPLAY_NAMES[metadata["classes"][index]]
                    for index in order
                ],
                "Scor (%)": [
                    round(100 * float(scores[index]), 2)
                    for index in order
                ]
            },
            hide_index=True,
            width="stretch"
        )

        st.caption(
            "Scorul nu reprezintă o certitudine. Modelul alege dintre "
            "clasele cunoscute inclusiv pentru imagini din alte domenii."
        )
