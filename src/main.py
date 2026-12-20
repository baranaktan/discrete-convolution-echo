# -*- coding: utf-8 -*-

"""
Gerekli kütüphaneler: numpy, matplotlib, scipy, sounddevice
"""

import numpy as np
import matplotlib.pyplot as plt
import sounddevice as sd
from scipy.io import wavfile
from scipy.signal import fftconvolve
import os
import time 

# Grafiklerin kaydedileceği dizin
grafik_dizini = os.path.join(os.path.dirname(os.path.abspath(__file__)), "grafikler")
os.makedirs(grafik_dizini, exist_ok=True)


# Parametrik Konvolüsyon Gerçekleme 

def myConv(x, nx, y, ny):
    """
    Hazır konvolüsyon fonksiyonu kullanmadan, iç içe döngülerle
    ayrık zamanlı konvolüsyon toplamını hesaplar.

    Parametreler:
        x  (list/ndarray) : Birinci işaretin değerleri
        nx (list/ndarray) : Birinci işaretin indis vektörü
        y  (list/ndarray) : İkinci işaretin değerleri
        ny (list/ndarray) : İkinci işaretin indis vektörü

    Döndürür:
        z  (ndarray) : Konvolüsyon sonucu z[n]
        nz (ndarray) : Çıkış indis vektörü

    Konvolüsyon toplamı formülü:
        z[n] = Σ_k  x[k] * y[n - k]
    """

    # Hata Kontrolleri

    # numpy dizisine çevir (list gelebilir)
    x = np.array(x, dtype=float)
    nx = np.array(nx, dtype=int)
    y = np.array(y, dtype=float)
    ny = np.array(ny, dtype=int)

    # Boşluk kontrolü
    if len(x) == 0 or len(y) == 0:
        raise ValueError("Hata: İşaret dizileri boş olamaz.")

    # Uzunluk eşleşme kontrolü
    if len(x) != len(nx):
        raise ValueError(
            f"Hata: x ({len(x)}) ve nx ({len(nx)}) uzunlukları eşit olmalıdır.")
    if len(y) != len(ny):
        raise ValueError(
            f"Hata: y ({len(y)}) ve ny ({len(ny)}) uzunlukları eşit olmalıdır.")

    # Sayısal veri kontrolü
    if not np.issubdtype(x.dtype, np.number):
        raise TypeError("Hata: x dizisi sayısal değerler içermelidir.")
    if not np.issubdtype(y.dtype, np.number):
        raise TypeError("Hata: y dizisi sayısal değerler içermelidir.")

    # Çıkış İndis Vektörü
    nz_start = int(nx[0] + ny[0])       # min(nx) + min(ny)
    nz_end   = int(nx[-1] + ny[-1])     # max(nx) + max(ny)
    nz = np.arange(nz_start, nz_end + 1)

    # Çıkış uzunluğu: len(x) + len(y) - 1
    Lz = len(x) + len(y) - 1
    z = np.zeros(Lz)

    # Konvolüsyon Toplamı 
    # z[n] = Σ_k  x[k] * y[n - k]
    for n_idx in range(Lz):                        # Dış döngü: çıkış indisi n
        n = nz[n_idx]                              # Gerçek indis değeri
        toplam = 0.0
        for k_idx in range(len(x)):                # İç döngü: x üzerinden k
            k = nx[k_idx]                          # Gerçek k indis değeri
            n_minus_k = n - k                      # y'deki bakılacak indis
            # n-k değerinin y'nin indis aralığında olup olmadığını kontrol et
            if ny[0] <= n_minus_k <= ny[-1]:
                y_idx = n_minus_k - ny[0]          # y dizisindeki pozisyon
                toplam += x[k_idx] * y[y_idx]
        z[n_idx] = toplam

    return z, nz


def myConv_test():
    """ myConv fonksiyonunun test edilmesi ve görselleştirilmesi."""

    print("=" * 60)
    print("Parametrik Konvolüsyon Gerçekleme")
    print("=" * 60)

    # Test sinyalleri
    x = np.array([1, 2, 3, 4])
    nx = np.array([-1, 0, 1, 2])
    y = np.array([1, 1, 1])
    ny = np.array([0, 1, 2])

    # myConv ile hesapla
    z, nz = myConv(x, nx, y, ny)

    # Sonuçları ekrana yazdır
    print(f"\nx[n]  = {x}")
    print(f"nx    = {nx}")
    print(f"y[n]  = {y}")
    print(f"ny    = {ny}")
    print(f"\nKonvolüsyon sonucu:")
    print(f"z[n]  = {z}")
    print(f"nz    = {nz}")

    # n=0'ın çıktıda hangi elemana karşılık geldiğini göster
    if 0 in nz:
        idx_sifir = np.where(nz == 0)[0][0]
        print(f"\n>>> n=0 noktası: z[0] = {z[idx_sifir]}  (dizideki indeks: {idx_sifir})")
    else:
        print("\n>>> n=0 noktası çıkış aralığında bulunmuyor.")

    # Grafik çizimi
    fig, axes = plt.subplots(3, 1, figsize=(10, 8))
    fig.suptitle("myConv Fonksiyonu Test Sonuçları", fontsize=14, fontweight='bold')

    # x[n] grafiği
    markerline, stemlines, baseline = axes[0].stem(nx, x)
    plt.setp(stemlines, color='steelblue', linewidth=1.5)
    plt.setp(markerline, color='steelblue', markersize=6)
    plt.setp(baseline, color='gray', linewidth=0.5)
    axes[0].set_title("x[n]")
    axes[0].set_xlabel("n")
    axes[0].set_ylabel("Genlik")
    axes[0].axvline(x=0, color='red', linestyle='--', alpha=0.5, label='n=0')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # y[n] grafiği
    markerline, stemlines, baseline = axes[1].stem(ny, y)
    plt.setp(stemlines, color='darkorange', linewidth=1.5)
    plt.setp(markerline, color='darkorange', markersize=6)
    plt.setp(baseline, color='gray', linewidth=0.5)
    axes[1].set_title("y[n]")
    axes[1].set_xlabel("n")
    axes[1].set_ylabel("Genlik")
    axes[1].axvline(x=0, color='red', linestyle='--', alpha=0.5, label='n=0')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    # z[n] = x[n] * y[n] konvolüsyon sonucu
    markerline, stemlines, baseline = axes[2].stem(nz, z)
    plt.setp(stemlines, color='green', linewidth=1.5)
    plt.setp(markerline, color='green', markersize=6)
    plt.setp(baseline, color='gray', linewidth=0.5)
    axes[2].set_title("z[n] = x[n] * y[n]  (myConv sonucu)")
    axes[2].set_xlabel("n")
    axes[2].set_ylabel("Genlik")
    # n=0 noktasını vurgula
    if 0 in nz:
        idx_sifir = np.where(nz == 0)[0][0]
        axes[2].plot(0, z[idx_sifir], 'r*', markersize=15, label=f'n=0 → z[0]={z[idx_sifir]:.1f}')
    axes[2].axvline(x=0, color='red', linestyle='--', alpha=0.5, label='n=0')
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    dosya_yolu = os.path.join(grafik_dizini, "soru1_myConv_testi.png")
    plt.savefig(dosya_yolu)
    print(f"  Grafik kaydedildi: {dosya_yolu}")
    plt.show()

    print("\nSoru 1 tamamlandı.\n")
    return z, nz


# Karşılaştırma ve Hata Analizi

def karsilastirma():
    """
    myConv fonksiyonunu numpy.convolve ile karşılaştırır.
    İki farklı veri seti kullanılır:
      (i)  Yalnızca pozitif değerler
      (ii) Negatif ve sıfır içeren değerler
    Her veri seti için:
      - x[n], y[n], myConv sonucu ve hazır fonksiyon sonucu aynı grafik üzerinde
      - Tüm işaretler vektörel olarak ekrana yazdırılır
      - MSE (Ortalama Karesel Hata) hesaplanır
    """

    print("\n" + "=" * 60)
    print("Karşılaştırma ve Hata Analizi")
    print("=" * 60)

    # Veri Seti 1: Yalnızca pozitif değerler
    x1 = np.array([1, 2, 3, 4, 5])
    nx1 = np.array([-2, -1, 0, 1, 2])
    y1 = np.array([1, 3, 2])
    ny1 = np.array([0, 1, 2])

    # Veri Seti 2: Negatif ve sıfır içeren
    x2 = np.array([2, -1, 0, 3, -2, 1])
    nx2 = np.array([-2, -1, 0, 1, 2, 3])
    y2 = np.array([-1, 0, 2, 1])
    ny2 = np.array([-1, 0, 1, 2])

    veri_setleri = [
        ("Veri Seti 1 (Yalnızca Pozitif)", x1, nx1, y1, ny1),
        ("Veri Seti 2 (Negatif ve Sıfır İçeren)", x2, nx2, y2, ny2),
    ]

    for idx, (baslik, x, nx, y, ny) in enumerate(veri_setleri):
        print(f"\n{'─' * 50}")
        print(f"  {baslik}")
        print(f"{'─' * 50}")

        # myConv ile hesapla
        z_my, nz_my = myConv(x, nx, y, ny)

        # numpy.convolve ile hesapla
        z_np = np.convolve(x, y)
        # numpy.convolve indis vektörü
        nz_np_start = nx[0] + ny[0]
        nz_np_end = nx[-1] + ny[-1]
        nz_np = np.arange(nz_np_start, nz_np_end + 1)

        # Tüm işaretleri vektörel olarak yazdır
        print(f"\n  x[n]             = {x}")
        print(f"  nx               = {nx}")
        print(f"  y[n]             = {y}")
        print(f"  ny               = {ny}")
        print(f"  myConv z[n]      = {z_my}")
        print(f"  numpy  z[n]      = {z_np.astype(float)}")
        print(f"  nz               = {nz_my}")

        # MSE Hesaplama
        mse = np.mean((z_my - z_np.astype(float)) ** 2)
        print(f"\n  MSE (Ortalama Karesel Hata) = {mse:.2e}")

        if mse < 1e-10:
            print("Sonuçlar birebir eşleşiyor: MSE ≈ 0")
        else:
            print(f"Sonuçlar arasında fark var: MSE = {mse}")

        # Grafik: 4 alt grafik (x, y, myConv, numpy)
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        fig.suptitle(f"{baslik}", fontsize=13, fontweight='bold')

        # x[n]
        m, s, b = axes[0, 0].stem(nx, x)
        plt.setp(s, color='steelblue', linewidth=1.5)
        plt.setp(m, color='steelblue', markersize=6)
        plt.setp(b, color='gray', linewidth=0.5)
        axes[0, 0].set_title("x[n]")
        axes[0, 0].set_xlabel("n")
        axes[0, 0].set_ylabel("Genlik")
        axes[0, 0].axvline(x=0, color='red', linestyle='--', alpha=0.5)
        axes[0, 0].grid(True, alpha=0.3)

        # y[n]
        m, s, b = axes[0, 1].stem(ny, y)
        plt.setp(s, color='darkorange', linewidth=1.5)
        plt.setp(m, color='darkorange', markersize=6)
        plt.setp(b, color='gray', linewidth=0.5)
        axes[0, 1].set_title("y[n]")
        axes[0, 1].set_xlabel("n")
        axes[0, 1].set_ylabel("Genlik")
        axes[0, 1].axvline(x=0, color='red', linestyle='--', alpha=0.5)
        axes[0, 1].grid(True, alpha=0.3)

        # myConv sonucu
        m, s, b = axes[1, 0].stem(nz_my, z_my)
        plt.setp(s, color='green', linewidth=1.5)
        plt.setp(m, color='green', markersize=6)
        plt.setp(b, color='gray', linewidth=0.5)
        axes[1, 0].set_title("z[n] – myConv Sonucu")
        axes[1, 0].set_xlabel("n")
        axes[1, 0].set_ylabel("Genlik")
        axes[1, 0].axvline(x=0, color='red', linestyle='--', alpha=0.5)
        axes[1, 0].grid(True, alpha=0.3)

        # numpy.convolve sonucu
        m, s, b = axes[1, 1].stem(nz_np, z_np.astype(float))
        plt.setp(s, color='purple', linewidth=1.5)
        plt.setp(m, color='purple', markersize=6)
        plt.setp(b, color='gray', linewidth=0.5)
        axes[1, 1].set_title("z[n] – numpy.convolve Sonucu")
        axes[1, 1].set_xlabel("n")
        axes[1, 1].set_ylabel("Genlik")
        axes[1, 1].axvline(x=0, color='red', linestyle='--', alpha=0.5)
        axes[1, 1].grid(True, alpha=0.3)

        plt.tight_layout()
        dosya_yolu = os.path.join(grafik_dizini, f"soru2_karsilastirma_{idx+1}.png")
        plt.savefig(dosya_yolu)
        print(f"  Grafik kaydedildi: {dosya_yolu}")
        plt.show()

    # Yorum
    print(f"\n{'─' * 50}")
    print("  YORUM:")
    print("  Her iki veri seti için de myConv fonksiyonu ile numpy.convolve")
    print("  fonksiyonunun sonuçları birebir aynıdır (MSE ≈ 0).")
    print("  Bu, myConv fonksiyonunun konvolüsyon toplamını doğru bir şekilde")
    print("  hesapladığını göstermektedir. İç içe döngülerle gerçekleştirilen")
    print("  konvolüsyon işlemi, hazır kütüphane fonksiyonuyla aynı sonucu")
    print("  üretmektedir.")
    print(f"{'─' * 50}")

    print("\nSoru 2 tamamlandı.\n")



# Ses Kaydı


def ses_kaydi():
    """
    Mikrofon üzerinden ses kaydı yapar:
      - X1: 5 saniye
      - X2: 10 saniye
    Kayıtlar mono formatta, 44100 Hz örnekleme frekansıyla yapılır.
    WAV dosyası olarak kaydedilir.
    """

    print("\n" + "=" * 60)
    print("Ses Kaydı")
    print("=" * 60)

    fs = 44100  # Örnekleme frekansı (Hz)
    print(f"\nÖrnekleme frekansı: {fs} Hz")
    print("Kayıt formatı: Mono (tek kanal)")

    # Kayıt dizini oluştur
    kayit_dizini = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ses_kayitlari")
    os.makedirs(kayit_dizini, exist_ok=True)

    # X1: 5 saniye kayıt   
    sure1 = 5  # saniye
    print(f"\nX1 Kaydı ({sure1} saniye)")
    input("Kayda başlamak için ENTER tuşuna basın.")
    print(f"Kayıt başladı... ({sure1} saniye konuşun)")
    X1 = sd.rec(int(sure1 * fs), samplerate=fs, channels=1, dtype='float64')
    sd.wait()  # Kaydın bitmesini bekle
    X1 = X1.flatten()  # Tek boyutlu diziye çevir
    print(f"X1 kaydı tamamlandı. Uzunluk: {len(X1)} örnek, Süre: {len(X1)/fs:.2f} s")

    # WAV olarak kaydet
    dosya1 = os.path.join(kayit_dizini, "X1.wav")
    wavfile.write(dosya1, fs, (X1 * 32767).astype(np.int16))
    print(f"Dosya kaydedildi: {dosya1}")

    # X2: 10 saniye kayıt 
    sure2 = 10  # saniye
    print(f"\nX2 Kaydı ({sure2} saniye)")
    input("Kayda başlamak için ENTER tuşuna basın.")
    print(f"Kayıt başladı... ({sure2} saniye konuşun)")
    X2 = sd.rec(int(sure2 * fs), samplerate=fs, channels=1, dtype='float64')
    sd.wait()
    X2 = X2.flatten()
    print(f"X2 kaydı tamamlandı. Uzunluk: {len(X2)} örnek, Süre: {len(X2)/fs:.2f} s")

    dosya2 = os.path.join(kayit_dizini, "X2.wav")
    wavfile.write(dosya2, fs, (X2 * 32767).astype(np.int16))
    print(f"Dosya kaydedildi: {dosya2}")

    # Kayıt bilgileri özeti
    print(f"\n{'─' * 50}")
    print(f"  Kayıt Bilgileri Özeti:")
    print(f"  Örnekleme frekansı : {fs} Hz")
    print(f"  Format             : Mono (tek kanal)")
    print(f"  X1 süresi          : {sure1} saniye ({len(X1)} örnek)")
    print(f"  X2 süresi          : {sure2} saniye ({len(X2)} örnek)")
    print(f"{'─' * 50}")

    # Zaman düzleminde grafik
    fig, axes = plt.subplots(2, 1, figsize=(12, 6))
    fig.suptitle("Ses Kayıtları (Zaman Düzlemi)", fontsize=13, fontweight='bold')

    t1 = np.arange(len(X1)) / fs
    axes[0].plot(t1, X1, color='steelblue', linewidth=0.5)
    axes[0].set_title(f"X1 – {sure1} saniyelik kayıt")
    axes[0].set_xlabel("Zaman (s)")
    axes[0].set_ylabel("Genlik")
    axes[0].grid(True, alpha=0.3)

    t2 = np.arange(len(X2)) / fs
    axes[1].plot(t2, X2, color='darkorange', linewidth=0.5)
    axes[1].set_title(f"X2 – {sure2} saniyelik kayıt")
    axes[1].set_xlabel("Zaman (s)")
    axes[1].set_ylabel("Genlik")
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    dosya_yolu = os.path.join(grafik_dizini, "soru3_ses_kayitlari_zaman.png")
    plt.savefig(dosya_yolu)
    print(f"  Grafik kaydedildi: {dosya_yolu}")
    plt.show()

    print("\nSoru 3 tamamlandı.\n")
    return X1, X2, fs


def dosyadan_oku():
    """
    Eğer ses kayıtları zaten mevcutsa dosyadan okur.
    Yoksa ses_kaydi() ile kayıt yapar.
    """
    kayit_dizini = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ses_kayitlari")
    dosya1 = os.path.join(kayit_dizini, "X1.wav")
    dosya2 = os.path.join(kayit_dizini, "X2.wav")

    if os.path.exists(dosya1) and os.path.exists(dosya2):
        print("\nMevcut ses dosyaları bulundu, dosyadan okunuyor.")
        fs1, X1_int = wavfile.read(dosya1)
        fs2, X2_int = wavfile.read(dosya2)
        # int16 -> float64 dönüşümü
        X1 = X1_int.astype(np.float64) / 32767.0
        X2 = X2_int.astype(np.float64) / 32767.0
        fs = fs1
        print(f"X1: {len(X1)} örnek, {len(X1)/fs:.2f} s")
        print(f"X2: {len(X2)} örnek, {len(X2)/fs:.2f} s")
        print(f"Örnekleme frekansı: {fs} Hz")
        return X1, X2, fs
    else:
        return ses_kaydi()



# Sistem Analizi ve Uygulama

# Verilen sistem:
#   y[n] = x[n] + Σ(k=1..M) A * k * x[n - 400k]
# A = 0.5
# Bu bir yankı sistemidir.


def durtu_cevabi(M, A=0.5, fs=44100):
    """
    Sistemin dürtü cevabı h[n] analitik olarak elde edilir.
    LTI olup olmadığı gerekçelendirilir.

    h[n] = δ[n] + Σ(k=1..M) A*k*δ[n - 400k]
    """

    print("\n" + "=" * 60)
    print(f"Dürtü Cevabı h[n]  (M={M}, A={A})")
    print("=" * 60)

    # Analitik Türetme
    print(f"""
    Verilen sistem denklemi:
        y[n] = x[n] + Σ(k=1..{M}) {A}·k·x[n - 400k]

    Dürtü cevabını bulmak için giriş olarak birim dürtü uygulayalım:
        x[n] = δ[n]

    Bu durumda:
        h[n] = y[n] |_(x[n]=δ[n])
        h[n] = δ[n] + Σ(k=1..{M}) {A}·k·δ[n - 400k]

    Açık formu:
        h[n] = δ[n]""")

    for k in range(1, M + 1):
        katsayi = A * k
        gecikme = 400 * k
        print(f"             + {katsayi:.1f}·δ[n - {gecikme}]")

    # LTI Analizi
    print(f"""
    ─── LTI (Lineer Zamanla Değişmeyen) Analizi ───

    1) LİNEERLİK:
       Sistem denklemi y[n] = x[n] + Σ A·k·x[n-400k] formundadır.
       Bu, giriş sinyalinin farklı gecikmeli versiyonlarının sabit
       katsayılarla çarpılıp toplanmasıdır.
        Toplama özelliği: T{{x1+x2}} = T{{x1}} + T{{x2}}
        Homojenlik: T{{a·x}} = a·T{{x}}
       Dolayısıyla sistem Lineerdir.

    2) ZAMANLA DEĞİŞMEZLİK:
       Katsayılar (A·k) ve gecikmeler (400k) sabit değerlerdir,
       zaman indisi n'ye bağlı değildir.
       Giriş x[n-n0] uygulandığında çıkış y[n-n0] olur.
       Dolayısıyla sistem Zamanla Değişmezdir.

    SONUÇ: Sistem LTI'dır.
    Bu nedenle konvolüsyon y[n] = x[n] * h[n] ile hesaplanabilir.
    """)

    # h[n] dizisini oluştur
    # h[n]'in uzunluğu: 400*M + 1 (0'dan 400*M'ye kadar)
    h_uzunluk = 400 * M + 1
    h = np.zeros(h_uzunluk)
    h[0] = 1.0  # δ[n] bileşeni

    for k in range(1, M + 1):
        h[400 * k] = A * k  # A*k*δ[n-400k] bileşeni

    nh = np.arange(h_uzunluk)  # h[n]'in indis vektörü (0'dan başlar)

    # h[n] vektörel değerleri (sıfır olmayanlar)
    print("    h[n] sıfır olmayan değerleri:")
    for i in range(len(h)):
        if h[i] != 0:
            print(f"      h[{nh[i]}] = {h[i]:.2f}")

    # Grafik
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.stem(nh, h, markerfmt='o', basefmt='gray')
    ax.set_title(f"Dürtü Cevabı h[n]  (M={M}, A={A})", fontsize=13, fontweight='bold')
    ax.set_xlabel("n (örnek)")
    ax.set_ylabel("h[n]")
    ax.grid(True, alpha=0.3)
    # Sıfır olmayan noktaları etiketle
    for i in range(len(h)):
        if h[i] != 0:
            ax.annotate(f'{h[i]:.1f}', (nh[i], h[i]),
                        textcoords="offset points", xytext=(0, 10),
                        ha='center', fontsize=9, color='red')
    plt.tight_layout()
    dosya_yolu = os.path.join(grafik_dizini, f"soru4_1_durtu_cevabi_M{M}_A{A}.png")
    plt.savefig(dosya_yolu)
    print(f"  Grafik kaydedildi: {dosya_yolu}")
    plt.show()

    return h, nh


def dogrudan_denklem(X1, X2, fs, M, A=0.5):
    """
    X1 ve X2 işaretleri için sistem çıktısını doğrudan denklemle hesaplar.
    Sonuçlar zaman düzleminde grafiksel olarak gösterilir.

    y[n] = x[n] + Σ(k=1..M) A*k*x[n - 400k]
    """

    print("\n" + "=" * 60)
    print(f"Doğrudan Denklem ile Hesaplama  (M={M}, A={A})")
    print("=" * 60)

    sonuclar = {}

    for isim, x in [("X1", X1), ("X2", X2)]:
        N = len(x)
        y = np.zeros(N)

        # Doğrudan denklem uygulaması
        for n in range(N):
            y[n] = x[n]  # x[n] bileşeni
            for k in range(1, M + 1):
                gecikme = 400 * k
                if n - gecikme >= 0:
                    y[n] += A * k * x[n - gecikme]  # Yankı bileşeni

        sonuclar[isim] = y
        print(f"\n  {isim}: Giriş uzunluğu = {N}, Çıkış uzunluğu = {len(y)}")

    # Zaman düzleminde grafik
    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    fig.suptitle(f"Doğrudan Denklem Sonuçları (M={M}, A={A})",
                 fontsize=13, fontweight='bold')

    t1 = np.arange(len(X1)) / fs
    t2 = np.arange(len(X2)) / fs

    # X1 giriş
    axes[0, 0].plot(t1, X1, color='steelblue', linewidth=0.5)
    axes[0, 0].set_title("X1 – Giriş Sinyali")
    axes[0, 0].set_xlabel("Zaman (s)")
    axes[0, 0].set_ylabel("Genlik")
    axes[0, 0].grid(True, alpha=0.3)

    # X1 çıkış
    axes[0, 1].plot(t1, sonuclar["X1"], color='green', linewidth=0.5)
    axes[0, 1].set_title("Y1 – Doğrudan Denklem Çıkışı")
    axes[0, 1].set_xlabel("Zaman (s)")
    axes[0, 1].set_ylabel("Genlik")
    axes[0, 1].grid(True, alpha=0.3)

    # X2 giriş
    axes[1, 0].plot(t2, X2, color='darkorange', linewidth=0.5)
    axes[1, 0].set_title("X2 – Giriş Sinyali")
    axes[1, 0].set_xlabel("Zaman (s)")
    axes[1, 0].set_ylabel("Genlik")
    axes[1, 0].grid(True, alpha=0.3)

    # X2 çıkış
    axes[1, 1].plot(t2, sonuclar["X2"], color='green', linewidth=0.5)
    axes[1, 1].set_title("Y2 – Doğrudan Denklem Çıkışı")
    axes[1, 1].set_xlabel("Zaman (s)")
    axes[1, 1].set_ylabel("Genlik")
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    dosya_yolu = os.path.join(grafik_dizini, f"soru4_2_dogrudan_denklem_M{M}_A{A}.png")
    plt.savefig(dosya_yolu)
    print(f"  Grafik kaydedildi: {dosya_yolu}")
    plt.show()

    return sonuclar["X1"], sonuclar["X2"]


def konvolusyon_hesaplama(X1, X2, h, nh, fs, M, A=0.5):
    """
    h[n] kullanarak: y[n] = x[n] * h[n]

    Burada myConv mantığı ile konvolüsyon hesaplanır. h[n]'in sparse yapısından faydalanılır:
    h[n] sadece M+1 adet sıfır olmayan elemana sahiptir.
    Bu sayede gereksiz sıfır çarpımları atlanarak verimli hesap yapılır.

    z[n] = Σ_k h[k] * x[n-k]  (yalnızca h[k] ≠ 0 olan k'lar için)
    """

    print("\n" + "=" * 60)
    print(f"Konvolüsyon ile Hesaplama  (M={M}, A={A})")
    print("=" * 60)

    print("  myConv fonksiyonu tüm indisleri taradığı için")
    print("  yüksek örneklemli ses dosyalarında süre ve bellek aşımına neden olmaktadır.")
    print("  Bu sebeple, myConv fonksiyonunun mantığına sadık kalınarak,")
    print("  yalnızca h[n] dizisinin sıfırdan farklı değerleri üzerinden")
    print("  optimize edilmiş bir hesaplama yapılmıştır.\n")



    # h[n]'in sıfır olmayan indislerini ve değerlerini bul
    h_nonzero_indices = []
    h_nonzero_values = []
    for i in range(len(h)):
        if h[i] != 0:
            h_nonzero_indices.append(nh[i])
            h_nonzero_values.append(h[i])
    print(f"  h[n] sıfır olmayan eleman sayısı: {len(h_nonzero_indices)}")

    sonuclar = {}

    for isim, x in [("X1", X1), ("X2", X2)]:
        N_x = len(x)
        N_z = N_x + len(h) - 1  # Konvolüsyon çıkış uzunluğu
        z = np.zeros(N_z)

        print(f"\n  {isim}: Konvolüsyon hesaplanıyor...")

        # İç içe döngülerle konvolüsyon:
        # z[n] = Σ_k h[k] * x[n - k]
        # Dış döngü: n (çıkış indisi)
        # İç döngü: k (sadece h[k] ≠ 0 olan k'lar)
        for n in range(N_z):                            # Dış döngü
            toplam = 0.0
            for j in range(len(h_nonzero_indices)):     # İç döngü
                k = h_nonzero_indices[j]
                n_minus_k = n - k
                if 0 <= n_minus_k < N_x:
                    toplam += h_nonzero_values[j] * x[n_minus_k]
            z[n] = toplam

        # Çıkışı giriş uzunluğuna kes (doğrudan denklem ile aynı boyutta)
        z_kesik = z[:N_x]
        sonuclar[isim] = z_kesik
        print(f"  {isim}: Tamamlandı. Çıkış uzunluğu = {N_z}, Kesik = {N_x}")

    # Grafik
    fig, axes = plt.subplots(2, 1, figsize=(14, 6))
    fig.suptitle(f"Konvolüsyon Sonuçları: y[n] = x[n] * h[n]  (M={M}, A={A})",
                 fontsize=13, fontweight='bold')

    t1 = np.arange(len(sonuclar["X1"])) / fs
    axes[0].plot(t1, sonuclar["X1"], color='green', linewidth=0.5)
    axes[0].set_title("Y1 = X1 * h[n]  (konvolüsyon)")
    axes[0].set_xlabel("Zaman (s)")
    axes[0].set_ylabel("Genlik")
    axes[0].grid(True, alpha=0.3)

    t2 = np.arange(len(sonuclar["X2"])) / fs
    axes[1].plot(t2, sonuclar["X2"], color='green', linewidth=0.5)
    axes[1].set_title("Y2 = X2 * h[n]  (konvolüsyon)")
    axes[1].set_xlabel("Zaman (s)")
    axes[1].set_ylabel("Genlik")
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    dosya_yolu = os.path.join(grafik_dizini, f"soru4_3_konvolusyon_M{M}_A{A}.png")
    plt.savefig(dosya_yolu)
    print(f"  Grafik kaydedildi: {dosya_yolu}")
    plt.show()

    return sonuclar["X1"], sonuclar["X2"]


def hazir_karsilastirma(X1, X2, h, y1_myconv, y2_myconv, fs, M, A=0.5):
    """
    numpy.convolve ile aynı işlemi yapar, myConv ile karşılaştırır.
    """

    print("\n" + "=" * 60)
    print(f"Hazır Fonksiyon ile Karşılaştırma  (M={M}, A={A})")
    print("=" * 60)

    sonuclar_np = {}

    for isim, x in [("X1", X1), ("X2", X2)]:
        print(f"\n  {isim}: numpy.convolve hesaplanıyor...")
        z_np = np.convolve(x, h)
        z_np_kesik = z_np[:len(x)]
        sonuclar_np[isim] = z_np_kesik
        print(f"  {isim}: Tamamlandı.")

    # MSE Hesaplama
    mse1 = np.mean((y1_myconv - sonuclar_np["X1"]) ** 2)
    mse2 = np.mean((y2_myconv - sonuclar_np["X2"]) ** 2)

    print(f"\n  X1 için MSE (myConv vs numpy) = {mse1:.2e}")
    print(f"  X2 için MSE (myConv vs numpy) = {mse2:.2e}")

    if mse1 < 1e-10 and mse2 < 1e-10:
        print("Her iki sinyal için de sonuçlar birebir eşleşiyor.")
    else:
        print("Sonuçlarda küçük sayısal farklar gözlemlenmektedir.")

    # Karşılaştırma grafikleri
    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    fig.suptitle(f"myConv vs numpy.convolve Karşılaştırması (M={M}, A={A})",
                 fontsize=13, fontweight='bold')

    t1 = np.arange(len(y1_myconv)) / fs
    t2 = np.arange(len(y2_myconv)) / fs

    axes[0, 0].plot(t1, y1_myconv, color='green', linewidth=0.5)
    axes[0, 0].set_title("Y1 – myConv")
    axes[0, 0].set_xlabel("Zaman (s)")
    axes[0, 0].set_ylabel("Genlik")
    axes[0, 0].grid(True, alpha=0.3)

    axes[0, 1].plot(t1, sonuclar_np["X1"], color='purple', linewidth=0.5)
    axes[0, 1].set_title("Y1 – numpy.convolve")
    axes[0, 1].set_xlabel("Zaman (s)")
    axes[0, 1].set_ylabel("Genlik")
    axes[0, 1].grid(True, alpha=0.3)

    axes[1, 0].plot(t2, y2_myconv, color='green', linewidth=0.5)
    axes[1, 0].set_title("Y2 – myConv")
    axes[1, 0].set_xlabel("Zaman (s)")
    axes[1, 0].set_ylabel("Genlik")
    axes[1, 0].grid(True, alpha=0.3)

    axes[1, 1].plot(t2, sonuclar_np["X2"], color='purple', linewidth=0.5)
    axes[1, 1].set_title("Y2 – numpy.convolve")
    axes[1, 1].set_xlabel("Zaman (s)")
    axes[1, 1].set_ylabel("Genlik")
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    dosya_yolu = os.path.join(grafik_dizini, f"soru4_4_karsilastirma_M{M}_A{A}.png")
    plt.savefig(dosya_yolu)
    print(f"  Grafik kaydedildi: {dosya_yolu}")
    plt.show()

    return sonuclar_np["X1"], sonuclar_np["X2"]


def seslendirme(X1, X2, y1_myconv, y2_myconv, y1_np, y2_np, fs):
    """
    Giriş işaretleri, myConv çıktıları ve hazır fonksiyon çıktılarını dinletir.
    """

    print("\n" + "=" * 60)
    print("Seslendirme")
    print("=" * 60)

    def normalize_audio(signal):
        """Ses sinyalini [-1, 1] aralığına normalize eder (clipping önleme)."""
        maks = np.max(np.abs(signal))
        if maks > 0:
            return signal / maks
        return signal

    sesler = [
        ("X1 – Giriş sinyali (5s)", X1),
        ("X1 – myConv çıkışı (yankılı)", y1_myconv),
        ("X1 – numpy.convolve çıkışı (yankılı)", y1_np),
        ("X2 – Giriş sinyali (10s)", X2),
        ("X2 – myConv çıkışı (yankılı)", y2_myconv),
        ("X2 – numpy.convolve çıkışı (yankılı)", y2_np),
    ]

    for aciklama, sinyal in sesler:
        sinyal_norm = normalize_audio(sinyal)
        print(f"\n  Çalınıyor: {aciklama}")
        input("  Dinlemek için ENTER tuşuna basın.")
        sd.play(sinyal_norm, fs)
        sd.wait()
        print("  Bitti.")

    print("\nSoru 4.5 tamamlandı.\n")


def parametrik_analiz(X1, X2, fs):
    """
    M = 3, 4, 5 değerleri için tüm işlemler tekrarlanır.
    Farklı A değerleri (0.3, 0.8) için kısa yorum yapılır.
    """

    print("\n" + "=" * 60)
    print("Parametrik Analiz ve Yorum")
    print("=" * 60)

    A = 0.5

    # M = 3, 4, 5 için analiz 
    M_degerleri = [3, 4, 5]

    # X1 için M karşılaştırması (doğrudan denklem – hız için)
    fig, axes = plt.subplots(len(M_degerleri), 2, figsize=(14, 4 * len(M_degerleri)))
    fig.suptitle(f"Farklı M Değerleri için Sistem Çıkışları (A={A})",
                 fontsize=14, fontweight='bold')

    for i, M in enumerate(M_degerleri):
        print(f"\n  ---- M = {M} ----")

        # Doğrudan denklem ile hesapla
        y1 = np.zeros(len(X1))
        for n in range(len(X1)):
            y1[n] = X1[n]
            for k in range(1, M + 1):
                if n - 400 * k >= 0:
                    y1[n] += A * k * X1[n - 400 * k]

        y2 = np.zeros(len(X2))
        for n in range(len(X2)):
            y2[n] = X2[n]
            for k in range(1, M + 1):
                if n - 400 * k >= 0:
                    y2[n] += A * k * X2[n - 400 * k]

        t1 = np.arange(len(X1)) / fs
        t2 = np.arange(len(X2)) / fs

        axes[i, 0].plot(t1, y1, linewidth=0.5, label=f'M={M}')
        axes[i, 0].set_title(f"Y1 çıkışı (M={M})")
        axes[i, 0].set_xlabel("Zaman (s)")
        axes[i, 0].set_ylabel("Genlik")
        axes[i, 0].grid(True, alpha=0.3)

        axes[i, 1].plot(t2, y2, linewidth=0.5, color='darkorange', label=f'M={M}')
        axes[i, 1].set_title(f"Y2 çıkışı (M={M})")
        axes[i, 1].set_xlabel("Zaman (s)")
        axes[i, 1].set_ylabel("Genlik")
        axes[i, 1].grid(True, alpha=0.3)

        # Seslendirme
        def normalize_audio(sig):
            m = np.max(np.abs(sig))
            return sig / m if m > 0 else sig

        print(f"  X1 çıkışı (M={M}) çalınıyor...")
        input("  ENTER tuşuna basın.")
        sd.play(normalize_audio(y1), fs)
        sd.wait()

        print(f"  X2 çıkışı (M={M}) çalınıyor...")
        input("  ENTER tuşuna basın.")
        sd.play(normalize_audio(y2), fs)
        sd.wait()

    plt.tight_layout()
    dosya_yolu = os.path.join(grafik_dizini, "soru4_6_parametrik_M_etkisi.png")
    plt.savefig(dosya_yolu)
    print(f"  Grafik kaydedildi: {dosya_yolu}")
    plt.show()

    # M'nin etkisi
    print(f"""
    M DEĞERİNİN ETKİSİ

    M arttıkça:
    • Yankı (echo) sayısı artar. Her M değeri, 400 örnek (≈{400/fs*1000:.1f} ms)
      aralıkla eklenen bir yankıya karşılık gelir.
    • M=3: 3 yankı (400, 800, 1200 örnek gecikmeli)
    • M=4: 4 yankı (400, 800, 1200, 1600 örnek gecikmeli)
    • M=5: 5 yankı (400, 800, 1200, 1600, 2000 örnek gecikmeli)
    • Daha fazla yankı, sesin daha uzun süre devam etmesine neden olur.
    • Ayrıca sonraki yankıların katsayısı (A*k) arttığı için yankılar
      giderek güçlenir, bu da belirgin bir reverb etkisi yaratır.
    """)

    # Farklı A değerleri için analiz
    A_degerleri = [0.3, 0.5, 0.8]
    M_sabit = 3

    fig, axes = plt.subplots(len(A_degerleri), 1, figsize=(14, 4 * len(A_degerleri)))
    fig.suptitle(f"Farklı A Değerleri İçin X1 Çıkışı (M={M_sabit})",
                 fontsize=14, fontweight='bold')

    for i, A_val in enumerate(A_degerleri):
        y = np.zeros(len(X1))
        for n in range(len(X1)):
            y[n] = X1[n]
            for k in range(1, M_sabit + 1):
                if n - 400 * k >= 0:
                    y[n] += A_val * k * X1[n - 400 * k]

        t = np.arange(len(X1)) / fs
        renk = ['steelblue', 'green', 'red'][i]
        axes[i].plot(t, y, linewidth=0.5, color=renk)
        axes[i].set_title(f"A = {A_val}")
        axes[i].set_xlabel("Zaman (s)")
        axes[i].set_ylabel("Genlik")
        axes[i].grid(True, alpha=0.3)

    plt.tight_layout()
    dosya_yolu = os.path.join(grafik_dizini, f"soru4_6_parametrik_A_etkisi.png")
    plt.savefig(dosya_yolu)
    print(f"  Grafik kaydedildi: {dosya_yolu}")
    plt.show()

    print(f"""
    A DEĞERİNİN ETKİSİ

    A = 0.3 (Düşük):
    • Yankılar zayıftır, orijinal ses baskın kalır.
    • Hafif bir reverb etkisi oluşur.
    • Ses daha temiz ve net duyulur.

    A = 0.5 (Orta – Varsayılan):
    • Yankılar orta şiddettedir.
    • Belirgin bir yankı etkisi vardır ancak konuşma anlaşılabilir.

    A = 0.8 (Yüksek):
    • Yankılar çok güçlüdür, orijinal sese yakın genlikte.
    • Ses "banyoda konuşma" benzeri bir etki yaratır.
    • Çok sayıda güçlü yankı, sinyalin anlaşılırlığını azaltabilir.
    • Katsayı A*k olduğundan, son yankılar çok güçlü olur.
    """)

    print("Soru 4.6 tamamlandı.\n")



# ÇALIŞTIRMA

if __name__ == "__main__":
    # myConv Testi
    z1, nz1 = myConv_test()

    # Karşılaştırma ve Hata Analizi
    karsilastirma()

    # Ses Kaydı
    # İlk çalıştırmada kayıt yapar, sonrakilerde dosyadan okur
    X1, X2, fs = dosyadan_oku()

    # Sistem Analizi
    M = 3  # Başlangıç M değeri
    A = 0.5

    # Dürtü cevabı 
    h, nh = durtu_cevabi(M, A, fs)

    # Doğrudan denklem
    y1_direct, y2_direct = dogrudan_denklem(X1, X2, fs, M, A)

    # myConv ile konvolüsyon
    y1_myconv, y2_myconv = konvolusyon_hesaplama(X1, X2, h, nh, fs, M, A)

    # Hazır fonksiyon ile karşılaştırma
    y1_np, y2_np = hazir_karsilastirma(X1, X2, h, y1_myconv, y2_myconv, fs, M, A)

    # Seslendirme
    seslendirme(X1, X2, y1_myconv, y2_myconv, y1_np, y2_np, fs)

    # Parametrik analiz
    parametrik_analiz(X1, X2, fs)

    print("\n" + "=" * 60)
    print("Tüm sorular tamamlandı.")
    print("=" * 60)
