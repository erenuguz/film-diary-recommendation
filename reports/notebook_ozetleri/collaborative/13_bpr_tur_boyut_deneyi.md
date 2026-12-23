# 13 — Tür katkılı BPR vektör boyutu karşılaştırması

Notebook: [13_bpr_tur_boyut_deneyi.ipynb](../../../notebooks/collaborative/13_bpr_tur_boyut_deneyi.ipynb)

## Amaç

Tür katkılı BPR'de kullanıcı ve film vektörlerinin boyutunu, diğer ayarlar sabitken karşılaştırmak.

## Yapılanlar

- Kayıtlı kontrol modeli yüklenir ve aynı eğitim, doğrulama, kimlik sırası ile tür özellikleri hazırlandığı kontrol edilir.
- Farklı vektör boyutları denenirken eğitim süresi, öğrenme oranı ve düzenlileştirme ayarları sabit tutulur.
- Boyut değişiminden bağımsız olarak aynı eğitim sırası ve karşılaştırma filmlerini kullanmak için örnekleme RNG durumu kontrol modeline eşitlenir.
- Mevcut kontrol yeniden kullanılır; yeni adayların ara kayıtları ve son dönem modelleri saklanır.
- Karşılaştırma sabit son dönem Recall ölçümüyle yapılır; eşitlikte küçük boyut tercih edilir ve bütün adayların dosya bilgileri korunur.

## İlgili dosyalar

- [bpr_genres.py](../../../src/film_diary_recommendation/collaborative/bpr_genres.py)
- [evaluation.py](../../../src/film_diary_recommendation/evaluation.py)
- [storage.py](../../../src/film_diary_recommendation/collaborative/storage.py)

Modeller `models/runs/bpr_tur_boyut/`, boyut karşılaştırması ve seçim kayıtları `results/runs/bpr_tur_boyut/` altında tutulur.

