# HearForMe

İşitme engelli bireyler için çevresel ses asistanı. Siren, korna, cam kırılması, bebek ağlaması ve alarm gibi sesleri derin öğrenme ile tanır, önem derecesine göre görsel bildirime dönüştürür.

![HearForMe demosu: siren sesi kritik bildirim olarak gösteriliyor](docs/gorseller/demo_kritik.png)

**Geliştirenler:** Remle Kanal ([@remleknl](https://github.com/remleknl)) ve Ceren Sinmeç

## Sonuçlar

Modeller [ESC-50](https://github.com/karolpiczak/ESC-50) veri setiyle eğitildi (50 sınıf, 2.000 kayıt). Eğitimde fold 1-3, doğrulamada fold 4, testte fold 5 kullanıldı.

| Model | Test doğruluğu | Makro F1 | Gerçek kayıtlarda doğruluk* | CPU tahmin süresi |
|---|---|---|---|---|
| Baseline CNN | %70,3 | 0,684 | %50,0 | 47 ms |
| CNN + gain augmentation | %72,5 | 0,701 | %50,0 | 48 ms |
| AST | %93,3 | 0,932 | %93,8 | 2870 ms |
| **BEATs (seçilen)** | **%96,5** | **0,965** | **%100** | 642 ms |

Değerler Colab'da ölçüldü.

\* Telefonla alınan 16 etiketli kayıt. Örnek sayısı az olduğu için ön değerlendirme niteliğindedir.

Ayrıntılar için [teknik rapora](docs/Rapor.pdf) bakın.

## Bildirim öncelikleri

| Seviye | Örnek sesler |
|---|---|
| P1 Kritik | Siren, korna, cam kırılması, bebek ağlaması, alarm |
| P2 Dikkat | Kapı tıklaması, köpek havlaması, tren, motor |
| P3 Bilgi | Diğer 35 ses |

Güven skoru düşük kritik sesler gizlenmez, "olası kritik ses" olarak gösterilir.

| Dikkat bildirimi | Güveni düşük kritik ses |
|---|---|
| ![Köpek havlaması için dikkat bildirimi](docs/gorseller/demo_dikkat.png) | ![Siren için olası kritik ses uyarısı](docs/gorseller/demo_olasi.png) |

Ekran görüntüleri BEATs modeliyle, ESC-50 test kayıtları kullanılarak alındı.

## Demoyu çalıştırma

Python 3.11 gerekir. macOS'ta (Apple Silicon) denendi.

```bash
git clone https://github.com/remleknl/HearForMe.git
cd HearForMe
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python HearForMe/app/app.py
```

Ardından http://127.0.0.1:7860 adresini açın.

**Demo varsayılan olarak Baseline CNN ile çalışır.** Eğitilmiş BEATs ağırlıkları (yaklaşık 345 MB) GitHub'ın dosya sınırını aştığı için repoda yoktur. `beats_partial_finetuned.pt` dosyası `HearForMe/models/` klasörüne konursa demo BEATs'i kullanır.

## Klasörler

| Yol | İçerik |
|---|---|
| `docs/Rapor.pdf` | Teknik rapor: yöntem, sonuçlar ve sınırlılıklar |
| `notebooks/HearForMe.ipynb` | Tüm çalışma: veri hazırlama, CNN, AST, BEATs, karşılaştırma, demo |
| `HearForMe_local.ipynb` | CNN bölümünün Mac'te çalışan sürümü |
| `HearForMe/app/` | Gradio demosu |
| `HearForMe/src/` | Veri, model, eğitim ve değerlendirme modülleri |
| `HearForMe/models/` | Eğitilmiş CNN ağırlıkları |
| `HearForMe/results/` | CNN sonuçları ve grafikler |

## Uyarı

Bu bir araştırma prototipidir. Acil durum ve güvenlik sistemlerinin yerine kullanılmamalıdır.

## Kaynaklar

- ESC-50: K. J. Piczak, "ESC: Dataset for Environmental Sound Classification", 2015 (CC BY-NC)
- AST: Gong vd., "AST: Audio Spectrogram Transformer", 2021
- BEATs: Chen vd., "BEATs: Audio Pre-Training with Acoustic Tokenizers", 2022. `HearForMe/src/beats/` içindeki kod [microsoft/unilm](https://github.com/microsoft/unilm/tree/master/beats) deposundan alınmıştır (MIT).
