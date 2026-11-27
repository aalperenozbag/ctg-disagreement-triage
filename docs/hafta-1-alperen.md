# Fırat CTG · Alperen’in ilk haftası

İlk hafta hedefim, ikinci görüş için hangi segmentlerin önce inceleneceğine ilişkin çalışmaları taramak ve ekipte herkesin aynı Excel dosyasını Python 3.11 ile okuyabilmesini sağlamak. Proje boyunca grup bazlı bölme, K0–K3/M1 model karşılaştırmaları, test tahminlerinin kaydı ve ikinci inceleme bütçesi bende. Makaleye modelleme ve değerlendirme bölümünü, sunuma model karşılaştırmasını ve bütçe eğrisini hazırlayacağım. Kaynak: *Fırat CTG Beş Haftalık Çalışma Planı*, s. 2–5.

## Beş günlük plan

| Gün | Yapılacak iş | Günün çıktısı |
| --- | --- | --- |
| 1 | GitHub deposunun görünürlüğünü, klasör yapısını ve veri dosyasını kontrol et. | Özel depo doğrulaması ve yerel veri kopyası |
| 2 | Python 3.11 ortamını oluştur, sabit paketleri kur ve Excel kontrolünü çalıştır. | README’de kurulum komutları ve doğrulama çıktısı |
| 3 | İkinci görüş, uzman görüş ayrılığı tahmini ve sınırlı kapasitede inceleme çalışmalarını tara. | Mine’nin ortak matrisine aktarılacak [literatür satırları](literatur-ikinci-gorus.md) |
| 4 | Ceyda’nın yükleyicisi ve veri sözlüğü hazır olduğunda ekiple aynı dosyayı ayrı ortamlarda açıp sonuçları karşılaştır. | Mine, Ceyda ve Alperen’in ortam doğrulaması |
| 5 | Mine ile ortak matrisi ve yenilik notunu gözden geçir. İlerleme özetine yerel doğrulama sonucunu ve varsa açık maddeleri ekle. | Haftalık GitHub güncellemesi, tarihli çalışma kaydı ve bir sayfalık ortak özet |

Gün sırası çalışma önerisidir. PDF haftayı göreli olarak tanımladığı için günlere takvim tarihi atanmadı. Ortak literatür matrisini ve yenilik notunu Mine birleştirir. Ceyda Excel yükleyicisini ve 11 sütunluk veri sözlüğünü hazırlar. Aşağıdaki komut, ekipte kurulumun aynı veri üzerinde çalıştığını kontrol eder.

## Ekipte tekrar çalıştırma

Paylaşılan `CTG_dataset_Zenodo_revised.xlsx` dosyasını `data/raw/firat_ctg.xlsx` adıyla yerleştir. Windows’ta depo kökünden çalıştır.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe src/check_dataset.py
```

Beklenen çıktı 11 sütun, 3.701 segment, 1.357 kaynak kayıt grubu ve her segmentte FHR, UA ve AFM için ayrı ayrı 1.024 örnektir. `source_record_group` kaynak kaydı tanımlar. Hasta düzeyinde bağımsızlık bu dosyadan doğrulanamaz.

## 27 Kasım 2026 çalışma kaydı

- Mevcut GitHub deposunun görünürlüğü `private` olarak doğrulandı. Güncellemeler yerel çalışma kopyasında hazırlandı.
- Yerel ortam Python 3.11.9 ile kuruldu. `pip check` başarılı. Excel kontrolü 3.701 segment, 1.357 grup, 11 sütun ve her kanalda 1.024 örnek verdi. Hazır benchmark dağılımı 2.368 eğitim, 592 doğrulama ve 741 test segmenti.
- Yerel Excel kopyasının SHA-256 özeti `490ae0246f40ffb023672484964f396f0377490234feda7edee77ce1e0531837`. Kaynak ve kopya eşleşiyor.
- Veri paketi README’si sürüme özel DOI olarak `10.5281/zenodo.22050449` veriyor. Proje README’sinde `10.5281/zenodo.22894097` yer alıyor. İki kayıt da çevrimiçi açılamadığı için atıf sürümünü Ceyda ile doğrulamak gerekiyor.
- Hafta sonu ekip kontrolünde her üye Python sürümü ve veri kontrolünün kısa çıktısını paylaşır. Ortak literatür matrisi, yenilik notu, yükleyici ve veri sözlüğü ekip teslimidir.
