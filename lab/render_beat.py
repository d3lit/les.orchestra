"""
Генератор ударных и финального микса рэп-бита на тему Рамо "Дикари" (Les Sauvages).
"""
import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt
from pathlib import Path

FS = 48000
BPM = 140
BEAT_DUR = 60.0 / BPM       # 0.42857 s
BAR_DUR = BEAT_DUR * 4.0    # 1.71428 s
SIXTEENTH = BEAT_DUR / 4.0  # 0.10714 s

def create_kick(fs=FS, dur=0.45, f_start=170.0, f_end=48.0, click_level=0.4):
    """Синтезирует плотный хип-хоп кик с транзиентным щелчком."""
    n_samples = int(dur * fs)
    t = np.linspace(0, dur, n_samples, endpoint=False)
    
    # Экспоненциальный спад частоты (pitch drop)
    tau_p = 0.035
    freq_sweep = f_end + (f_start - f_end) * np.exp(-t / tau_p)
    phase = 2 * np.pi * np.cumsum(freq_sweep) / fs
    
    # Тело бочки
    body = np.sin(phase) * np.exp(-t / 0.14)
    
    # Клик / транзиент
    click_t = t[:int(0.008 * fs)]
    click = np.sin(2 * np.pi * 1200 * click_t) * np.exp(-click_t / 0.002) * click_level
    
    out = body.copy()
    out[:len(click)] += click
    
    # Сатурация для гармоник
    out = np.tanh(out * 1.5) * 0.85
    return out

def create_snare(fs=FS, dur=0.30):
    """Синтезирует хлёсткий снейр/клэп."""
    n_samples = int(dur * fs)
    t = np.linspace(0, dur, n_samples, endpoint=False)
    
    # Тональное тело (барабан)
    tone = (np.sin(2 * np.pi * 190 * t) * 0.6 + np.sin(2 * np.pi * 330 * t) * 0.4) * np.exp(-t / 0.065)
    
    # Подструнник (шум через полосовой фильтр)
    noise = np.random.uniform(-1.0, 1.0, n_samples)
    sos = butter(4, [1800, 9000], btype='bandpass', fs=fs, output='sos')
    snare_wires = sosfilt(sos, noise) * np.exp(-t / 0.11)
    
    # Транзиентный хлопок
    click_len = int(0.005 * fs)
    click = np.random.uniform(-1.0, 1.0, click_len) * np.exp(-t[:click_len] / 0.001) * 0.8
    
    out = tone * 0.45 + snare_wires * 0.55
    out[:click_len] += click * 0.35
    out = np.tanh(out * 1.6) * 0.80
    return out

def create_hihat(fs=FS, dur=0.045, is_open=False):
    """Синтезирует четкий трэп-хэт."""
    actual_dur = 0.28 if is_open else dur
    n_samples = int(actual_dur * fs)
    t = np.linspace(0, actual_dur, n_samples, endpoint=False)
    
    # Мультиплекс металлических гармоник + шум
    freqs = [3140, 4820, 7120, 9300, 11450]
    metal = np.zeros(n_samples)
    for f in freqs:
        metal += np.sin(2 * np.pi * f * t) * 0.15
    noise = np.random.uniform(-1.0, 1.0, n_samples) * 0.7
    raw = metal + noise
    
    sos = butter(3, [5000, 18000], btype='bandpass', fs=fs, output='sos')
    filtered = sosfilt(sos, raw)
    decay = 0.09 if is_open else 0.018
    env = np.exp(-t / decay)
    out = filtered * env * 0.65
    return out

def generate_beat_track(total_length_samples):
    """
    Генерирует партию ударных на 16 тактов:
    - Такты 1-4: Разгон/вступление (кик, снейр, базовые хэты).
    - Такты 5-8: Дроп! Плотный грув, роллы хэтов 1/16 и 1/32, синкопы.
    - Такты 9-12: Модуляция, открытые хэты, триольный грув.
    - Такты 13-16: Максимальный напор, кульминация с роллами.
    """
    # Стерео дорожка ударных
    drums_stereo = np.zeros((total_length_samples, 2), dtype=np.float32)
    
    kick = create_kick()
    snare = create_snare()
    hat_closed = create_hihat(is_open=False)
    hat_open = create_hihat(is_open=True)
    
    def place_sound(snd, pos_s, pan=0.0, vol=1.0):
        # pan: -1 (L) to +1 (R)
        pos = int(pos_s * FS)
        if pos < 0 or pos >= total_length_samples:
            return
        end = min(pos + len(snd), total_length_samples)
        part = snd[:end - pos] * vol
        
        # Constant power panning
        angle = (pan + 1.0) * (np.pi / 4.0)
        gain_l = np.cos(angle)
        gain_r = np.sin(angle)
        
        drums_stereo[pos:end, 0] += (part * gain_l).astype(np.float32)
        drums_stereo[pos:end, 1] += (part * gain_r).astype(np.float32)

    for bar in range(16):
        bar_start = bar * BAR_DUR
        
        # --- СНЕЙР: на каждый 3-й бит такта (half-time trap snare)
        place_sound(snare, bar_start + 2 * BEAT_DUR, pan=0.0, vol=1.0)
        
        # В плотных тактах (5-8, 13-16) добавляем призрачный снейр (ghost note) на 4-and
        if bar in [5, 7, 13, 15]:
            place_sound(snare, bar_start + 3.75 * BEAT_DUR, pan=-0.15, vol=0.45)
        if bar in [6, 14]:
            place_sound(snare, bar_start + 3.5 * BEAT_DUR, pan=0.15, vol=0.55)
            
        # --- КИК: хип-хоп ритм синхронизирован с басом
        # Удар на 1
        place_sound(kick, bar_start + 0.0, pan=0.0, vol=1.1)
        
        if bar < 4:
            # Спокойное вступление: кик на 1 и на 2.5 (3-and в half-time)
            place_sound(kick, bar_start + 1.5 * BEAT_DUR, pan=0.0, vol=0.95)
            place_sound(kick, bar_start + 2.75 * BEAT_DUR, pan=0.0, vol=0.85)
        elif 4 <= bar < 8:
            # Трэп дроп: мощные кики
            place_sound(kick, bar_start + 1.5 * BEAT_DUR, pan=0.0, vol=1.0)
            place_sound(kick, bar_start + 2.5 * BEAT_DUR, pan=0.0, vol=1.05)
            place_sound(kick, bar_start + 3.5 * BEAT_DUR, pan=0.0, vol=1.0)
            if bar % 2 == 1:
                place_sound(kick, bar_start + 3.75 * BEAT_DUR, pan=0.0, vol=0.9)
        elif 8 <= bar < 12:
            # Модуляция: фанковый хип-хоп паттерн
            place_sound(kick, bar_start + 1.0 * BEAT_DUR, pan=0.0, vol=0.95)
            place_sound(kick, bar_start + 2.5 * BEAT_DUR, pan=0.0, vol=1.0)
            place_sound(kick, bar_start + 3.25 * BEAT_DUR, pan=0.0, vol=0.95)
        else:
            # Финал: плотная качающая бочка
            place_sound(kick, bar_start + 1.25 * BEAT_DUR, pan=0.0, vol=1.0)
            place_sound(kick, bar_start + 1.75 * BEAT_DUR, pan=0.0, vol=0.9)
            place_sound(kick, bar_start + 2.5 * BEAT_DUR, pan=0.0, vol=1.1)
            place_sound(kick, bar_start + 3.25 * BEAT_DUR, pan=0.0, vol=1.0)
            place_sound(kick, bar_start + 3.75 * BEAT_DUR, pan=0.0, vol=0.95)

        # --- ХЭТЫ (HI-HATS):
        # Базовая сетка 1/8 (каждые 0.5 бита = 8 хэтов на такт)
        for eighth in range(8):
            t_hat = bar_start + eighth * 0.5 * BEAT_DUR
            pan_hat = -0.25 if eighth % 2 == 0 else 0.25
            vol_hat = 0.70 if eighth % 2 == 0 else 0.50
            
            # Роллы (rolls) в дропе и кульминации
            is_roll = False
            if bar >= 4:
                # В конце каждого 2-го такта ролл 1/16 или 1/32
                if eighth in [6, 7] and bar in [5, 7, 11, 13, 14, 15]:
                    is_roll = True
                    # 1/16 roll: 2 удара вместо одного 1/8
                    for r in range(2):
                        place_sound(hat_closed, t_hat + r * 0.25 * BEAT_DUR, pan=pan_hat * 1.5, vol=0.60 + r * 0.1)
                elif eighth == 7 and bar in [7, 15]:
                    # 1/32 roll: 4 быстрых удара перед квадратом
                    for r in range(4):
                        place_sound(hat_closed, t_hat + r * 0.125 * BEAT_DUR, pan=-0.4 + r * 0.25, vol=0.55 + r * 0.1)
            
            if not is_roll:
                place_sound(hat_closed, t_hat, pan=pan_hat, vol=vol_hat)
                
            # Открытый хэт на синкопе
            if eighth in [2, 6] and (bar >= 4 and bar % 2 == 1):
                place_sound(hat_open, t_hat, pan=0.35, vol=0.55)

    return drums_stereo

def soft_limiter(stereo_signal, threshold=0.92):
    """Мягкий лимитер / сатуратор для предотвращения клиппинга и накачки плотности."""
    return np.tanh(stereo_signal / threshold) * threshold

def build_full_mix():
    out_dir = Path("renders")
    cello_path = out_dir / "rameau_cello_lead.wav"
    bass_path = out_dir / "rameau_contrabass_bass.wav"
    arco_path = out_dir / "rameau_contrabass_arco.wav"
    
    cello, fs = sf.read(str(cello_path))
    bass_pizz, _ = sf.read(str(bass_path))
    bass_arco, _ = sf.read(str(arco_path))
    
    max_len = max(len(cello), len(bass_pizz), len(bass_arco))
    
    # Выравниваем длину
    def pad(sig, l):
        if len(sig) < l:
            return np.pad(sig, (0, l - len(sig)))
        return sig[:l]
    
    cello = pad(cello, max_len)
    bass_pizz = pad(bass_pizz, max_len)
    bass_arco = pad(bass_arco, max_len)
    
    # Генерируем барабанную дорожку
    drums = generate_beat_track(max_len)
    drums_clamped = soft_limiter(drums, threshold=0.92)
    sf.write(str(out_dir / "rameau_drums.wav"), drums_clamped, FS)
    print("Saved rameau_drums.wav")
    
    # Создаем стерео микс:
    # 1. Cello Lead: панорама чуть вправо (+0.18), легкое расширение
    # 2. Contrabass Bass:
    #    - Pizzicato дает четкую атаку и панч (центр / чуть влево -0.10)
    #    - Arco добавляет густой бархатный сустейн (30% подмеса)
    # 3. Drums: стерео кик/снейр/хэты
    
    full_mix = np.zeros((max_len, 2), dtype=np.float32)
    
    # Cello: нормализуем и панорамируем
    cello_norm = cello / (np.max(np.abs(cello)) + 1e-9) * 0.70
    full_mix[:, 0] += (cello_norm * 0.65).astype(np.float32) # Left
    full_mix[:, 1] += (cello_norm * 0.85).astype(np.float32) # Right
    
    # Bass (Pizz + subtle Arco layer)
    bass_combined = bass_pizz * 0.85 + bass_arco * 0.35
    bass_norm = bass_combined / (np.max(np.abs(bass_combined)) + 1e-9) * 0.80
    full_mix[:, 0] += (bass_norm * 0.95).astype(np.float32)
    full_mix[:, 1] += (bass_norm * 0.90).astype(np.float32)
    
    # Drums
    full_mix += drums * 0.90
    
    # Финальный мастер-мастеринг:
    # Мягкий ламповый лимитер, пик -0.5 dB
    master = soft_limiter(full_mix, threshold=0.88)
    peak = np.max(np.abs(master))
    if peak > 0:
        target_peak = 10.0 ** (-0.5 / 20.0) # ~0.944
        master = master * (target_peak / peak)
        
    master_path = out_dir / "rameau_rap_beat_full.wav"
    sf.write(str(master_path), master, FS)
    print(f"Saved {master_path}: peak={np.max(np.abs(master)):.4f}, duration={len(master)/FS:.2f}s")

if __name__ == "__main__":
    build_full_mix()
