# Film Diary Recommendation

Film Diary'nin bireysel film önerisi deneyleri ve Python öneri servisi.
MovieLens 1M üzerinde puan tahmininden ilk 10 öneriye kadar gelişim süreci korunur.
Başarısız referanslar ve daha uzun eğitimde gerileyen kontrol noktaları da karşılaştırmada yer alır.

## Deneyleri sırayla çalıştırma

| Notebook | İçerik | Dayanak |
|---|---|---|
| `01_bireysel_oneri.ipynb` | Veri kontrolleri, ayrım, ortalama referansları, ortak sapmalar, ilk MF8 | Genel Rapor 1 |
| `02_siralama_ve_referans.ipynb` | Kullanıcı incelemesi, sıralama, ham ortalama sorunu, m=20 yumuşatma | Genel Rapor 2 |
| `03_boyut_deneyleri.ipynb` | 4/8/16 boyut, Recall ile kontrol noktası seçimi | Genel Rapor 3 |
| `04_test_ve_oneri.ipynb` | Dosyadan model yükleme, doğrulama kontrolü, test, öneri üretimi | Tamamlanan test değerlendirmesi |

Her notebook kendi verisini ve gerekli durumunu hazırlar; önceki notebook'un açık Python oturumuna ihtiyaç duymaz.
02, yeniden eğitilmiş ilk MF8 modelinin dosya yolunu; 04 ise seçilmiş modelin dosyalarını gerektirir.
Notebook'lar öğrenme ve deney akışını, `src/film_diary_recommendation/` ortak hesaplamaların tamamını içerir.

### VS Code kurulumu

Microsoft Python ve Jupyter eklentilerini kur. Proje ana klasörünü VS Code'da aç.
PowerShell terminalinde:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Notebook'un **Select Kernel → Python Environments** menüsünden bu projenin `.venv` ortamını seç.
Notebook'ları proje ana klasöründen çalıştır. `requirements.txt` içindeki NumPy/pandas sürümleri
önceki deney ortamında bildirilmiş sürümlerdir. Yeni bir ortamda çözümlenen bütün bağımlılıkları
kaydetmek için:

```powershell
.\.venv\Scripts\python.exe tools/freeze_environment.py
```

Bu komut `environment-lock.txt` oluşturur. Bu dosya yerel ortamdan üretilir; önceden uydurulmuş
bir bağımlılık kilidi değildir. Aynı seed; veri sırası, paketler ve çalışma ortamı değiştiğinde
bit düzeyinde aynı parametreleri tek başına garanti etmez.

### Veri dosyaları

[GroupLens MovieLens 1M](https://grouplens.org/datasets/movielens/1m/) arşivini indirip
`ratings.dat`, `movies.dat`, `users.dat` dosyalarını `data/ml-1m/` içine yerleştir.
Veri setinin kendi README ve kullanım koşullarını koru. Ham veriler bu repository'ye eklenmez.

- `ratings.dat`: kullanıcı ID, film ID, puan, Unix zaman damgası; ayraç `::`.
- `movies.dat`: film ID, film adı, türler; `latin-1` kodlaması.
- `users.dat`: ek kullanıcı bilgileri; mevcut modellerin girdisi değildir.

Beklenen veri özeti: 1.000.209 puan, 6.040 kullanıcı, 3.706 puanlanmış film, 3.883 katalog filmi.
Puanlanmamış kullanıcı-film çiftleri sıfır puana çevrilmez.

### Eğitimi etkinleştirme

Eğitim hücreleri varsayılan olarak kapalıdır. Bu durum açıkça yazdırılır; arşiv sonuçları yeni
eğitim çıktısı olarak sunulmaz.

1. 01'de veri ve referansları incele. Eğitim için `EGITIMI_CALISTIR=True` yapıp ayar hücresinden itibaren çalıştır.
2. Eğitimin sonunda yazdırılan `models/runs/.../ilk_mf8` yolunu 02'de `MODEL_KLASORU` alanına yaz.
3. 02'de aynı MF8 modelinin sıralamasını güçlü referansla karşılaştır.
4. 03'te `EGITIMI_CALISTIR=True` yap. 4/8/16 modelleri bağımsız olarak 50 dönem eğitilir.
5. 03'ün yazdırdığı seçilmiş model yolunu 04'te kullan. Eski kayıtlı MF16/25 için varsayılan yol
   `models/mf_16_boyut_epoch_25` klasörüdür.
6. 04'te önce yükleme ve doğrulama kontrollerini çalıştır. Testin yeniden ölçümü için `TESTI_CALISTIR=True` yap.

Yeni eğitimler önceki modellerin üzerine yazılmaz. Model dosyaları `models/runs/`, yeni ölçümler
`results/runs/` altında çalışma başına ayrı klasöre yazılır. Sonuç CSV/JSON dosyalarını inceleyip
Git'e ekleyebilirsin; model dosyaları `.gitignore` ile dışarıda tutulur.

## Deney protokolü

- Her kullanıcı kendi içinde seed 42 ile rastgele ayrılır: `int(n*0.70)` eğitim,
  `int(n*0.15)` doğrulama, kalan test. Bu zamansal bir ayrım değildir.
- Eğitim 697.378, doğrulama 147.221, test 155.610 kayıttır. Orijinal satır sırası/indeksleri korunur.
- Ortalamalar, ID eşlemeleri ve model parametreleri yalnızca eğitimden öğrenilir.
- MF tahmini `genel ortalama + kullanıcı sapması + film sapması + P[u] @ Q[i]` şeklindedir.
- P ve Q std=0.05 ile başlar. Öğrenme oranı 0.01, kayıt başına düzenlileştirme 0.05'tir.
- Tahminler 1–5 aralığına kırpılmaz. Vektör boyutları tür adları değildir.
- İlk MF8 doğrulama MAE'si ile seçilir; 21. dönemden itibaren sabır 5 uygulanır.
  Önceki deneyde erken durdurma tetiklenmedi; 50 sınırında 48. dönem seçildi.
- Boyut karşılaştırmasında her 5 dönemde ölçüm yapılır. En yüksek Recall@10, eşitlikte düşük
  doğrulama MAE seçilir; bu karşılaştırmada erken durdurma yoktur.
- Eğitim kareli hata ve düzenlileştirmeyi kullanır. Recall, eğitim kaybı değil model seçimi ölçütüdür.
- Sıralama adayları eğitimdeki filmlerdir; kullanıcının eğitim geçmişi çıkarılır.
  Bütün adaylar kullanılır, negatif örnekleme yapılmaz. Eşit tahminde küçük film ID'si önce gelir.
- Beğeni gerçek puan ≥4, öneri sayısı 10'dur. Beğenisi olmayan kullanıcılar dışarıda kalır.
  Adaylarda olmayan beğeniler Recall paydasında tutulur. Kullanıcı ölçümleri eşit ağırlıkla ortalanır.
- Test sonucu biliniyor. Teste bakıp yeni ayar seçmek yerine yeni geliştirmeler eğitim/doğrulamada yapılmalıdır.

## Önceki deney kayıtları

`results/historical/` önceki rapor/notebook/iletişim kayıtlarından aktarılmış sonuçlardır.
Bu repository kurulurken bütün uzun eğitimler yeniden yapılmış gibi sunulmaz.
Kaynaklar ve sayısal hassasiyet `kaynaklar.json` içindedir. Orijinal dönem raporları `reports/` altındadır.

### Puan referansları ve ilk model — doğrulama

| Yöntem | MAE | RMSE |
|---|---:|---:|
| Genel ortalama | 0.9365 | 1.1200 |
| Kullanıcı ortalaması | 0.8312 | 1.0378 |
| Film ortalaması | 0.7842 | 0.9822 |
| Kullanıcı + film sapmaları | 0.7206 | 0.9113 |
| MF8 / MAE seçimi / dönem 48 | 0.6768 | 0.8621 |

### Sıralama referansları — doğrulama, 5.969 kullanıcı

| Yöntem | Precision@10 | Recall@10 | Hit Rate@10 |
|---|---:|---:|---:|
| Ham film ortalaması | 0.000017 | 0.000056 | 0.0002 |
| MF8 / dönem 48 | 0.037460 | 0.032543 | 0.2706 |
| Yumuşatılmış film ortalaması m=20 | 0.044949 | 0.037090 | 0.3131 |

Ham ortalama, ilk sıraları 1–3 puanla ortalama 5 alan filmlerle doldurdu.
Yumuşatılmış referans ilk kişisel modeli geçti. Bu başarısız karşılaştırma korunur.

### Boyut karşılaştırması — seçilmiş doğrulama kontrol noktaları

| Boyut | Dönem | MAE | Recall@10 | Hit Rate@10 |
|---|---:|---:|---:|---:|
| 4 | 30 | 0.684841 | 0.033538 | 0.276428 |
| 8 | 30 | 0.679878 | 0.036190 | 0.299045 |
| 16 | 25 | 0.678985 | 0.038558 | 0.317139 |

Dört ve sekiz boyutta 50. döneme kadar MAE azalırken Recall gerileyebildi.
MF16'da en düşük kontrol edilen MAE 35. dönemde, en yüksek Recall 25. dönemdeydi.
`results/historical/` içindeki geçmişler seçilmeyen kontrol noktalarını da içerir.

### Tamamlanan test — 6.005 sıralama kullanıcısı

| Yöntem | MAE | RMSE | Precision@10 | Recall@10 | Hit Rate@10 |
|---|---:|---:|---:|---:|---:|
| Yumuşatılmış film ortalaması m=20 | 0.783214 | 0.979108 | 0.048010 | 0.035623 | 0.332556 |
| MF16 / dönem 25 | 0.675711 | 0.857975 | 0.050075 | 0.036387 | 0.332057 |

MF16 puan hatasında belirgin, Precision/Recall'da küçük avantaj sağladı.
Hit Rate'te referans çok az öndeydi. Bütün ölçütlerde üstünlük veya istatistiksel anlamlılık iddia edilmez.
35 beğenisiz kullanıcı sıralamadan çıkarıldı; adaylarda olmayan 7 beğeni Recall paydasında kaldı.
Puanlanmamış öneriler kesin olumsuz değildir; bunlar gerçek kullanıcı memnuniyeti yüzdeleri değildir.

## Yerel öneri mikroservisi

Notebook ve HTTP servisi aynı `recommend()` fonksiyonunu kullanır. Servis, kaydedilmiş modeli
başlangıçta yükler; istekte eğitim yapmaz. Varsayılan model klasöründe `parametreler.npz`
ve `deney_bilgileri.json` bulunmalıdır.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-service.txt
.\.venv\Scripts\python.exe -m pip install -e . --no-deps
.\.venv\Scripts\python.exe -m uvicorn film_diary_recommendation.service:app --host 127.0.0.1 --port 8000
```

- `GET http://127.0.0.1:8000/health`: modelin yüklendiğini ve seçilmiş dönemi gösterir.
- `GET http://127.0.0.1:8000/recommendations/1?limit=10`: MovieLens kullanıcı 1 için öneriler.
- `http://127.0.0.1:8000/docs`: API belgeleri. Notebook kullanımı VS Code içinde kalır.

Farklı model klasörü için başlatmadan önce PowerShell'de:

```powershell
$env:FILM_DIARY_MODEL_DIR = "C:\tam\model\klasoru"
```

Bu servis MovieLens kullanıcı ID'leriyle çalışır ve eğitimdeki puanlanmış filmleri dışarıda tutar.
Film Diary hesaplarıyla ID eşleştirme, canlı geçmiş, yeni kullanıcı akışı ve Spring Boot entegrasyonu
henüz eklenmemiştir. İçerik bilgisi, dizi verisi, grup önerisi, ConfGR ve GA-FDD de mevcut uygulamanın parçası değildir.

## Doğrulama ve Git akışı

Paketin yerel kurulumu sonrası küçük yapay verilerle kontroller:

```powershell
.\.venv\Scripts\python.exe -m pip install -e . --no-deps
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Servis testleri için ayrıca `fastapi` ve `httpx` gerekir:

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[service,test]"
```

Testler veri sızıntısını, yedek tahmini, eşit puan sırasını, beğeni paydasını, model saklamayı,
dört notebook'un küçük veride bağımsız yürütülmesini ve HTTP davranışını kontrol eder.
Testlerde üretilen yapay veriler raporlanmış MovieLens deney sonuçlarının yerine geçmez.

Tamamlanan bir aşamadan sonra:

```powershell
git status
git add 01_bireysel_oneri.ipynb
git commit -m "feat: reproduce MovieLens data validation"
git push
```

Commit kapsamına o adımda gerçekten değişen dosyaları ekle. Raporlar dönemlere ayrılır;
kurulum ve oturum sorunları deney bulgularına eklenmez. Servis iskeleti eklenmesi,
mevcut raporların deney kapsamını geriye dönük değiştirmez.
