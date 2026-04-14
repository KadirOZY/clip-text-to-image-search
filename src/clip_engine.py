"""
clip_engine.py — CLIP Vektör Arama Motoru

İki aşamalı çalışır:
1. İndeksleme: Resimleri CLIP encoder'dan geçirip vektöre dönüştürür
2. Arama: Metin sorgusunu vektöre çevirip, resim vektörleriyle kosinüs benzerliği hesaplar
"""

import torch
import numpy as np
from transformers import AutoProcessor, AutoModel
from tqdm import tqdm


CLIP_MODEL_NAME = "openai/clip-vit-base-patch32"


def get_device() -> str:
    """Kullanılabilir en iyi cihazı döndürür (GPU varsa cuda, yoksa cpu)."""
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def load_clip(device: str = None):
    """CLIP model ve processor'ını yükler."""
    if device is None:
        device = get_device()

    processor = AutoProcessor.from_pretrained(CLIP_MODEL_NAME)
    model = AutoModel.from_pretrained(CLIP_MODEL_NAME).to(device)
    model.eval()
    return model, processor, device


def build_image_index(dataset, model, processor, device: str, batch_size: int = 64) -> np.ndarray:
    """
    Veri setindeki tüm resimleri CLIP ile vektöre dönüştürür.

    Her resim, CLIP'in image encoder'ından geçerek sabit boyutlu
    (512 boyutlu) bir vektöre dönüşür. Bu vektörler numpy array
    olarak döndürülür.

    Args:
        dataset: PIL Image döndüren bir dataset (dataset[i] → (image, label))
        batch_size: Aynı anda işlenecek resim sayısı

    Returns:
        (N, 512) boyutunda numpy array — N resmin vektör temsili
    """
    all_vectors = []

    with torch.no_grad():
        for i in tqdm(range(0, len(dataset), batch_size), desc="İndeksleniyor"):
            end = min(i + batch_size, len(dataset))
            batch_images = [dataset[j][0] for j in range(i, end)]

            inputs = processor(images=batch_images, return_tensors="pt", padding=True).to(device)
            vectors = model.get_image_features(**inputs)

            # Normalize et — kosinüs benzerliği için gerekli
            vectors = vectors / vectors.norm(dim=-1, keepdim=True)
            all_vectors.append(vectors.cpu())

    index = torch.cat(all_vectors).numpy()
    return index


def search(query: str, model, processor, image_index: np.ndarray, device: str, top_k: int = 6) -> tuple:
    """
    Metin sorgusuna göre en benzer resimleri bulur.

    Adımlar:
    1. Metni CLIP text encoder ile vektöre çevir
    2. Metin vektörünü normalize et
    3. Tüm resim vektörleriyle dot product hesapla (= kosinüs benzerliği)
    4. En yüksek skorlu top_k sonucu döndür

    Returns:
        (indices, scores) — en benzer resimlerin indeksleri ve skorları
    """
    index_tensor = torch.from_numpy(image_index).to(device)

    with torch.no_grad():
        inputs = processor(text=[query], return_tensors="pt", padding=True).to(device)
        text_vector = model.get_text_features(**inputs)

        # Normalize
        text_vector = text_vector / text_vector.norm(dim=-1, keepdim=True)

        # Benzerlik hesapla
        scores = (text_vector @ index_tensor.T).squeeze()

        top_scores, top_indices = torch.topk(scores, min(top_k, len(scores)))

    return top_indices.cpu().numpy(), top_scores.cpu().numpy()
