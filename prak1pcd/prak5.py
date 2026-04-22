import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage.exposure import match_histograms

image = cv2.imread(r'Zoro2.jpeg')        # gambar asli
reference = cv2.imread(r'Zoro.jpeg')  # gambar referensi

if image is None:
    print("Error: Gambar input tidak ditemukan!")
    exit()

if reference is None:
    print("Error: Gambar referensi tidak ditemukan!")
    exit()

# ==========================
# Convert ke RGB
# ==========================
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
reference_rgb = cv2.cvtColor(reference, cv2.COLOR_BGR2RGB)

# ==========================
# Histogram Specification
# ==========================
matched = match_histograms(image_rgb, reference_rgb, channel_axis=-1)

# ==========================
# Fungsi histogram
# ==========================
def plot_hist(img, title):
    colors = ('r', 'g', 'b')
    for i, col in enumerate(colors):
        hist = cv2.calcHist([img], [i], None, [256], [0,256])
        plt.plot(hist, color=col)
    plt.title(title)

# ==========================
# Tampilkan hasil
# ==========================
plt.figure(figsize=(12,8))

# Gambar asli
plt.subplot(3,2,1)
plt.imshow(image_rgb)
plt.title('Gambar Asli')
plt.axis('off')

# Histogram asli
plt.subplot(3,2,2)
plot_hist(image_rgb, 'Histogram Asli')

# Gambar referensi
plt.subplot(3,2,3)
plt.imshow(reference_rgb)
plt.title('Gambar Referensi')
plt.axis('off')

# Histogram referensi
plt.subplot(3,2,4)
plot_hist(reference_rgb, 'Histogram Referensi')

# Gambar hasil
plt.subplot(3,2,5)
plt.imshow(matched.astype(np.uint8))
plt.title('Hasil Histogram Specification')
plt.axis('off')

# Histogram hasil
plt.subplot(3,2,6)
plot_hist(matched.astype(np.uint8), 'Histogram Hasil')

plt.tight_layout()
plt.show()

# ==========================
# Simpan hasil
# ==========================
cv2.imwrite('hasil.jpg', cv2.cvtColor(matched.astype(np.uint8), cv2.COLOR_RGB2BGR))