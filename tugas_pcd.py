
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Membaca foto
gambar = cv2.imread("foto_saya.jpg")
gambar = cv2.cvtColor(gambar, cv2.COLOR_BGR2RGB)

# Gaussian Noise
noise_gaussian = np.random.normal(
    0, 25, gambar.shape
)
gambar_gaussian = np.clip(
    gambar.astype(float) + noise_gaussian,
    0, 255
).astype(np.uint8)

# Mengurangi Gaussian Noise
hasil_gaussian = cv2.GaussianBlur(
    gambar_gaussian, (5, 5), 0
)

# Salt & Pepper Noise
gambar_sp = gambar.copy()
jumlah_noise = int(0.05 * gambar.size / 3)

# Titik putih
for i in range(jumlah_noise):
    y = np.random.randint(0, gambar.shape[0])
    x = np.random.randint(0, gambar.shape[1])
    gambar_sp[y, x] = 255

# Titik hitam
for i in range(jumlah_noise):
    y = np.random.randint(0, gambar.shape[0])
    x = np.random.randint(0, gambar.shape[1])
    gambar_sp[y, x] = 0

# Mengurangi Salt & Pepper Noise
hasil_sp = cv2.medianBlur(gambar_sp, 5)

# Menampilkan hasil
judul = [
    "Gambar Asli",
    "Gaussian Noise",
    "Gaussian Blur",
    "Salt & Pepper",
    "Median Filter"
]

hasil = [
    gambar,
    gambar_gaussian,
    hasil_gaussian,
    gambar_sp,
    hasil_sp
]

plt.figure(figsize=(15, 8))

for i in range(5):
    plt.subplot(2, 3, i+1)
    plt.imshow(hasil[i])
    plt.title(judul[i])
    plt.axis("off")

plt.tight_layout()
plt.show()


# =====================================
# NOMOR 2: PENGATURAN KECERAHAN RGB
# =====================================

# Menambah kecerahan sebesar 50
terang = np.clip(
    gambar.astype(int) + 50,
    0, 255
).astype(np.uint8)

# Mengurangi kecerahan sebesar 50
gelap = np.clip(
    gambar.astype(int) - 50,
    0, 255
).astype(np.uint8)

# Menampilkan gambar
plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.imshow(gambar)
plt.title("Gambar Asli")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(terang)
plt.title("Kecerahan +50")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(gelap)
plt.title("Kecerahan -50")
plt.axis("off")

plt.tight_layout()
plt.show()


# =====================================
# MENAMPILKAN HISTOGRAM RGB
# =====================================

nama_gambar = [
    ("Histogram Gambar Asli", gambar),
    ("Histogram Lebih Terang", terang),
    ("Histogram Lebih Gelap", gelap)
]

warna = ["red", "green", "blue"]

for judul, img in nama_gambar:

    plt.figure(figsize=(8, 5))

    for channel, warna_channel in enumerate(warna):

        histogram = cv2.calcHist(
            [img], [channel], None,
            [256], [0, 256]
        )

        plt.plot(
            histogram,
            color=warna_channel,
            label=warna_channel.upper()
        )

    plt.title(judul)
    plt.xlabel("Intensitas Piksel (0-255)")
    plt.ylabel("Jumlah Piksel")
    plt.xlim([0, 256])
    plt.legend()
    plt.grid()
    plt.show()



# =====================================
# NOMOR 3A: GRAYSCALE
# =====================================

grayscale = cv2.cvtColor(
    gambar,
    cv2.COLOR_RGB2GRAY
)

plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.imshow(gambar)
plt.title("Gambar Asli")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(grayscale, cmap="gray")
plt.title("Gambar Grayscale")
plt.axis("off")

plt.tight_layout()
plt.show()



# =====================================
# NOMOR 3B: CITRA NEGATIF
# =====================================

negatif = 255 - gambar

plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.imshow(gambar)
plt.title("Gambar Asli")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(negatif)
plt.title("Gambar Negatif")
plt.axis("off")

plt.tight_layout()
plt.show()
