"""
app.py — CLIP Metin-Görsel Arama Arayüzü

Doğal dilde yazılan sorguyla CIFAR-100 veri setinde
zero-shot görsel arama yapar.

Kullanım:
    streamlit run app.py

Ön koşul: create_index.py ile indeks oluşturulmuş olmalıdır.
"""

import streamlit as st
import numpy as np
import torch
from src.clip_engine import load_clip, search
from src.dataset import load_cifar100


INDEX_FILE = "cifar100_image_index.npy"


@st.cache_resource
def init_model():
    model, processor, device = load_clip()
    return model, processor, device


@st.cache_data
def init_dataset():
    return load_cifar100(subset_size=1000)


@st.cache_resource
def init_index():
    try:
        index = np.load(INDEX_FILE)
        return index
    except FileNotFoundError:
        return None


def main():
    st.set_page_config(page_title="CLIP Görsel Arama", layout="wide")
    st.title("CLIP Zero-Shot Görsel Arama Motoru")
    st.caption("Doğal dille tarif edin, CLIP en benzer görselleri bulsun.")

    # Bileşenleri yükle
    model, processor, device = init_model()
    dataset, class_names = init_dataset()
    image_index = init_index()

    if image_index is None:
        st.error(
            f"'{INDEX_FILE}' bulunamadı. "
            "Önce `python create_index.py` çalıştırarak indeksi oluşturun."
        )
        return

    st.success(f"{len(dataset)} resimde arama yapmaya hazır. İndeks boyutu: {image_index.shape}")
    st.divider()

    # Arama
    col_input, col_settings = st.columns([3, 1])

    with col_input:
        query = st.text_input(
            "Arama sorgusu:",
            placeholder="Örn: a red car, a fish in water, a tall building..."
        )

    with col_settings:
        top_k = st.slider("Sonuç sayısı", min_value=3, max_value=12, value=6)

    if not query:
        st.info("Bir sorgu yazarak aramaya başlayın.")
        return

    # Arama yap
    indices, scores = search(query, model, processor, image_index, device, top_k=top_k)

    if len(indices) == 0:
        st.warning("Sonuç bulunamadı.")
        return

    st.subheader(f"'{query}' için en benzer {len(indices)} görsel:")

    # Sonuçları grid'de göster
    cols = st.columns(3)
    for i, (idx, score) in enumerate(zip(indices, scores)):
        col = cols[i % 3]
        image, label_idx = dataset[int(idx)]
        label = class_names[label_idx]

        with col:
            st.image(image, use_container_width=True)
            st.markdown(f"**Skor:** {score:.4f} | **Etiket:** {label}")


if __name__ == "__main__":
    main()
