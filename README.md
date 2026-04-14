# CLIP Zero-Shot Görsel Arama Motoru

OpenAI CLIP modelini kullanarak doğal dilde metin sorgularıyla görsel arama yapan bir sistem. CIFAR-100 veri setinde zero-shot (önceden etiket görmeden) arama yapabilir.

## Nasıl Çalışır

```
            CLIP Image Encoder
Resimler ──────────────────────→ Resim Vektörleri ──┐
                                                     ├─→ Kosinüs Benzerliği → Sıralama
Metin    ──────────────────────→ Metin Vektörü ─────┘
            CLIP Text Encoder
```

1. **İndeksleme:** Veri setindeki her resim CLIP image encoder'dan geçerek 512 boyutlu bir vektöre dönüşür
2. **Arama:** Kullanıcı sorgusu CLIP text encoder ile vektöre çevrilir
3. **Eşleştirme:** Metin vektörü ile tüm resim vektörleri arasında kosinüs benzerliği hesaplanır
4. **Sonuç:** En yüksek benzerlik skoruna sahip görseller döndürülür

## Proje Yapısı

```
├── src/
│   ├── __init__.py
│   ├── clip_engine.py     # CLIP model yükleme, indeksleme ve arama
│   └── dataset.py         # CIFAR-100 veri seti yönetimi
│
├── create_index.py        # İndeks oluşturma scripti (bir kez çalıştırılır)
├── app.py                 # Streamlit arama arayüzü
├── requirements.txt
├── .gitignore
└── README.md
```

## Teknolojiler

| Teknoloji | Kullanım Amacı |
|-----------|----------------|
| CLIP (openai/clip-vit-base-patch32) | Resim ve metin vektörleme |
| CIFAR-100 | Demo veri seti (100 sınıf, 1000 resim subset) |
| Streamlit | Arama arayüzü |
| PyTorch | Tensor işlemleri, GPU desteği |
| NumPy | Vektör indeksi saklama (.npy) |

## Kurulum ve Çalıştırma

```bash
git clone https://github.com/KadirOZY/clip-text-to-image-search.git
cd clip-text-to-image-search

python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Mac/Linux

pip install -r requirements.txt

# 1. İndeks oluştur (bir kez)
python create_index.py

# 2. Arama uygulamasını başlat
streamlit run app.py
```

CIFAR-100 ve CLIP modeli ilk çalıştırmada otomatik indirilir.

## Kullanım

Sorgu kutusuna doğal dilde bir açıklama yazın:

```
a red car
a fish in water
a tall building at night
a small bird on a tree
```

CLIP, bu metni hiç görmemiş olsa bile anlamsal olarak en benzer görselleri bulur (zero-shot).

## Mimari Kararlar

**İki aşamalı pipeline:** İndeksleme (offline) ve arama (online) ayrı tutulur. İndeksleme yoğun hesaplama gerektirir ama bir kez yapılır. Arama milisaniyeler sürer.

**Vektör normalizasyonu:** Hem resim hem metin vektörleri L2 normalize edilir. Bu sayede dot product = kosinüs benzerliği olur ve hesaplama hızlanır.

**GPU desteği:** `get_device()` otomatik olarak GPU varsa kullanır. İndeksleme GPU'da ~10x daha hızlıdır.

**Modüler yapı:** `clip_engine.py` hiçbir UI koduna bağımlı değildir. Streamlit yerine Flask veya CLI ile de kullanılabilir.
