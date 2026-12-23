# 14 — Vektör boyutu katkısının seed kontrolü

Notebook: [14_bpr_tur_boyut_seed_deneyi.ipynb](../../../notebooks/collaborative/14_bpr_tur_boyut_seed_deneyi.ipynb)

## Amaç

Boyut karşılaştırmasında seçilen adayın katkısını farklı rastgele başlangıçlarda kontrol etmek.

## Yapılanlar

- Tamamlanmış boyut deneyinin seçimi ve önceki seed deneyinin kayıtları birlikte okunur.
- Kayıtlı kontrol modelleri ve mevcut aday modeli yeniden kullanılır; yalnızca eksik aday–seed modelleri eğitilir.
- Her seed için örnekleme başlangıcı kendi kontrol modeliyle eşitlenerek aynı dönem sayısında karşılaştırma yapılır.
- Model dosyaları, RNG durumları ve kullanıcı bazındaki ölçümler kaydedilir; tekrar kullanılan ölçümlerin kayıtlarla eşleşmesi kontrol edilir.
- Seed ortalamaları ve farkların değişkenliği özetlenir; model adayının ayarları ve dosya yolu ayrıca belgelenir.

## İlgili dosyalar

- [bpr_genres.py](../../../src/film_diary_recommendation/collaborative/bpr_genres.py)
- [evaluation.py](../../../src/film_diary_recommendation/evaluation.py)
- [storage.py](../../../src/film_diary_recommendation/collaborative/storage.py)

Yeni modeller `models/runs/bpr_tur_boyut_seed/`, karşılaştırma, özet ve aday model kayıtları `results/runs/bpr_tur_boyut_seed/` altında tutulur.

