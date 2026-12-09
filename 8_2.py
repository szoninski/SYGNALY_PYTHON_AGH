import numpy as np
import matplotlib.pyplot as plt
from scipy import signal

# --- Parametry ---
Fs = 360            # częstotliwość próbkowania [Hz]
N = 1000            # liczba próbek
t = np.arange(N) / Fs

# --- Sztuczny sygnał EKG ---
hr = 72 / 60                        # tętno 72 udery/min
beat_period = 1 / hr

def ecg_beat(x):
    # przybliżony kształt uderzenia: P, Q, R, S, T
    p  = 0.10 * np.exp(-((x - 0.200)**2) / (2 * 0.020**2))
    q  = -0.10 * np.exp(-((x - 0.305)**2) / (2 * 0.006**2))
    r  = 1.00 * np.exp(-((x - 0.330)**2) / (2 * 0.008**2))
    s  = -0.15 * np.exp(-((x - 0.355)**2) / (2 * 0.008**2))
    tw = 0.25 * np.exp(-((x - 0.550)**2) / (2 * 0.060**2))
    return p + q + r + s + tw

rng = np.random.default_rng(0)
ecg = np.zeros(N)
for phase in np.arange(0, t[-1] + beat_period, beat_period):
    idx = t - phase
    mask = (idx > 0) & (idx < 0.8)
    ecg[mask] += ecg_beat(idx[mask])
ecg += 0.01 * rng.standard_normal(N)      # lekki szum

# --- Zniekształcenie: sinusoida 50 Hz o amplitudzie 0.2 ---
f_noise = 50
xd = ecg + 0.2 * np.sin(2 * np.pi * f_noise * t)

# --- Filtr wąskopasmowy (notch) 50 Hz ---
f0 = 50
Q = 30
b, a = signal.iirnotch(f0, Q, fs=Fs)
y = signal.filtfilt(b, a, xd)

# --- Charakterystyka filtru ---
w, H = signal.freqz(b, a, worN=4000, fs=Fs)
mag_H = np.abs(H)

# --- Widma amplitudowe ---
def spectrum(sig):
    X = np.fft.rfft(sig)
    f = np.fft.rfftfreq(len(sig), 1 / Fs)
    return f, np.abs(X) / (N / 2)

f_e, E = spectrum(ecg)
f_d, D = spectrum(xd)
f_y, Y = spectrum(y)

# --- Wykresy (układ jak na Fig. 8.2) ---
fig = plt.figure(figsize=(14, 8))

# lewa kolumna: sygnały w czasie
ax1 = fig.add_subplot(3, 2, 1)
ax1.plot(t, ecg, 'r.-', markersize=3, label='ECG')
ax1.set_ylabel('ECG')
ax1.legend(); ax1.grid(True)

ax2 = fig.add_subplot(3, 2, 3, sharex=ax1)
ax2.plot(t, xd, 'k.-', markersize=3, label='distorted ECG')
ax2.set_ylabel('distorted')
ax2.legend(); ax2.grid(True)

ax3 = fig.add_subplot(3, 2, 5, sharex=ax1)
ax3.plot(t, y, 'b.-', markersize=3, label='distorted ECG after filtration')
ax3.set_xlabel('t (s)')
ax3.set_ylabel('filtered')
ax3.legend(); ax3.grid(True)

# prawa kolumna: widma
ax4 = fig.add_subplot(2, 2, 2)
ax4.plot(f_e, E, 'r', label='ECG')
ax4.plot(w, mag_H, 'b', label='filter')
ax4.plot(f_d, D, 'k--', label='distorted ECG')
ax4.set_xlim(0, Fs / 2)
ax4.set_ylim(0, 1.2)
ax4.set_ylabel('Magnitude')
ax4.legend(); ax4.grid(True)

ax5 = fig.add_subplot(2, 2, 4)
ax5.plot(f_e, E, 'r', label='ECG')
ax5.plot(w, mag_H, 'b', label='filter')
ax5.plot(f_d, D, 'k--', label='distorted ECG')
ax5.set_xlim(0, 60)
ax5.set_ylim(0, 0.2)
ax5.set_xlabel('F (Hz)')
ax5.set_ylabel('Magnitude')
ax5.legend(); ax5.grid(True)

plt.suptitle('8.2 Attenuating undesired frequency component')
plt.tight_layout()
plt.show()