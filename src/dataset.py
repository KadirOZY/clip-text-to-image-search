"""
dataset.py — CIFAR-100 Veri Seti Yönetimi

CIFAR-100 veri setini yükler ve demo için alt küme oluşturur.
"""

import torchvision
from torch.utils.data import Subset


def load_cifar100(subset_size: int = 1000):
    """
    CIFAR-100 train setini yükler.

    Args:
        subset_size: Demo için kullanılacak resim sayısı.
                     None verilirse tüm set kullanılır (50.000 resim).

    Returns:
        (dataset, class_names) — veri seti ve sınıf etiketleri
    """
    full_dataset = torchvision.datasets.CIFAR100(
        root="./data",
        train=True,
        download=True
    )

    class_names = full_dataset.classes

    if subset_size and subset_size < len(full_dataset):
        dataset = Subset(full_dataset, range(subset_size))
    else:
        dataset = full_dataset

    return dataset, class_names
