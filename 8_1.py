# New Python file
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal

# --- Parametry ---
Fs = 100            
N = 1000            
T = 1               
f0 = 1 / T          

t = np.arange(N) / Fs   # wektor czasu 0..9.99 s

# --- Sygnał: fala prostokątna (funkcja square) ---
x = signal.square(2 * np.pi * f0 * t)

# --- 3. harmoniczna (dla porównania): sin(2*pi*3*f0*t)/(3*pi/4)... ---
# amplituda 3. harmonicznej fali prostokątnej = 4/(3*pi)
h3 = (4 / (3 * np.pi)) * np.sin(2 * np.pi * 3 * f0 * t)

# --- Projekt filtru pasmowoprzepustowego (Butterworth, pasmo 2.5-3.5 Hz) ---
order = 4
wn = [2.5, 3.5]                       # [Hz]
sos = signal.butter(order, wn, btype='bandpass', fs=Fs, output='sos')
y = signal.sosfiltfilt(sos, x)        # filtrowanie zerowej fazy

# --- Charakterystyka częstotliwościowa filtru ---
w, H = signal.sosfreqz(sos, worN=2000, fs=Fs)
mag_H = np.abs(H)

# --- Widma amplitudowe (FFT) ---
def spectrum(sig):
    X = np.fft.rfft(sig)
    f = np.fft.rfftfreq(len(sig), 1 / Fs)
    return f, np.abs(X) / (N / 2)     # normalizacja amplitudy

f_x, X = spectrum(x)
f_y, Y = spectrum(y)

# --- Wykresy (układ jak na Fig. 8.1) ---
fig, axs = plt.subplots(2, 2, figsize=(14, 8))

# lewy górny: sygnał i 3. harmoniczna, pełny czas
axs[0, 0].plot(t, x, 'r', label='signal')
axs[0, 0].plot(t, h3, 'k.-', label='3rd harmonic')
axs[0, 0].set_xlim(0, 10)
axs[0, 0].set_xlabel('t (s)')
axs[0, 0].legend()
axs[0, 0].grid(True)

# lewy dolny: fragment 0-2 s po filtracji
axs[1, 0].plot(t, x, 'r', label='signal')
axs[1, 0].plot(t, y, 'k.-', label='filtered (3rd harmonic)')
axs[1, 0].set_xlim(0, 2)
axs[1, 0].set_xlabel('t (s)')
axs[1, 0].legend()
axs[1, 0].grid(True)

# prawy górny: widmo sygnału + filtr, pełny zakres
axs[0, 1].plot(f_x, X, 'r', label='signal')
axs[0, 1].plot(w, mag_H, 'b', label='filter')
axs[0, 1].plot(3, X[np.argmin(np.abs(f_x - 3))], 'k--', label='3rd harmonic')
axs[0, 1].set_xlim(0, 50)
axs[0, 1].set_ylim(0, 1.2)
axs[0, 1].set_xlabel('F (Hz)')
axs[0, 1].set_ylabel('Magnitude')
axs[0, 1].legend()
axs[0, 1].grid(True)

# prawy dolny: zbliżenie na 3. harmoniczną
axs[1, 1].plot(f_x, X, 'r', label='signal')
axs[1, 1].plot(w, mag_H, 'b', label='filter')
axs[1, 1].plot(f_y, Y, 'k--', label='filtered')
axs[1, 1].set_xlim(1, 5)
axs[1, 1].set_xlabel('F (Hz)')
axs[1, 1].set_ylabel('Magnitude')
axs[1, 1].legend()
axs[1, 1].grid(True)

plt.suptitle('8.1 Filtering desired frequency component')
plt.tight_layout()
plt.show()