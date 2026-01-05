import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt

# =====================
# 參數設定（你可以微調）
# =====================
VIDEO_PATH = "test_video.mp4"  # ← 換成你的影片
FPS = 30                       # PVS-50 通常 25/30
ROI_RATIO = (0.35, 0.35, 0.3, 0.3)
# (x_ratio, y_ratio, w_ratio, h_ratio) 先取畫面中間一塊

# band-pass: 0.7–4 Hz（42–240 bpm）
LOWCUT = 0.7
HIGHCUT = 4.0
ORDER = 3


def bandpass(signal, fs, low, high, order=3):
    nyq = 0.5 * fs
    b, a = butter(order, [low / nyq, high / nyq], btype="band")
    return filtfilt(b, a, signal)


# =====================
# 讀影片 + 抽 ROI
# =====================
cap = cv2.VideoCapture(VIDEO_PATH)
values = []

ret, frame = cap.read()
if not ret:
    raise RuntimeError("讀不到影片")

h, w, _ = frame.shape
x = int(w * ROI_RATIO[0])
y = int(h * ROI_RATIO[1])
rw = int(w * ROI_RATIO[2])
rh = int(h * ROI_RATIO[3])

cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    roi = frame[y:y+rh, x:x+rw]

    # 先用 G channel（最保守）
    g = roi[:, :, 1]
    values.append(np.mean(g))

cap.release()
signal = np.array(values)

# =====================
# 預處理
# =====================
signal = signal - np.mean(signal)           # remove DC
signal_filt = bandpass(signal, FPS, LOWCUT, HIGHCUT)

# =====================
# 頻域分析
# =====================
n = len(signal_filt)
freqs = np.fft.rfftfreq(n, d=1/FPS)
fft_mag = np.abs(np.fft.rfft(signal_filt))

# =====================
# 畫圖
# =====================
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(signal_filt)
plt.title("Filtered rPPG signal (time domain)")
plt.xlabel("Frame")
plt.ylabel("Amplitude")

plt.subplot(1, 2, 2)
plt.plot(freqs, fft_mag)
plt.xlim(0, 5)
plt.title("Frequency spectrum")
plt.xlabel("Frequency (Hz)")
plt.ylabel("Magnitude")

plt.tight_layout()
plt.show()
