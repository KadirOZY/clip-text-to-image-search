"""
create_index.py — Resim Vektör İndeksi Oluşturma

CIFAR-100 veri setindeki resimleri CLIP ile vektöre dönüştürür
ve .npy dosyasına kaydeder. Arama yapılmadan önce bir kez çalıştırılmalıdır.

Kullanım:
    python create_index.py
"""

import numpy as np
from src.clip_engine import load_clip, build_image_index, get_device
from src.dataset import load_cifar100


INDEX_FILE = "cifar100_image_index.npy"
SUBSET_SIZE = 1000  # Demo için 1000 resim, tamamı için None


def main():
    print("CLIP Vektör İndeksleme Başlıyor")
    print("=" * 50)

    # Cihaz ve model
    device = get_device()
    print(f"Cihaz: {device}")

    model, processor, device = load_clip(device)
    print("CLIP modeli yüklendi.")

    # Veri seti
    dataset, class_names = load_cifar100(subset_size=SUBSET_SIZE)
    print(f"Veri seti: {len(dataset)} resim, {len(class_names)} sınıf")

    # İndeksleme
    index = build_image_index(dataset, model, processor, device)
    print(f"İndeks boyutu: {index.shape}")

    # Kaydet
    np.save(INDEX_FILE, index)
    print(f"İndeks '{INDEX_FILE}' dosyasına kaydedildi.")
    print("Artık 'streamlit run app.py' ile arama yapabilirsiniz.")


if __name__ == "__main__":
    main()
