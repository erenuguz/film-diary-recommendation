# 08 — MF hatalarından tür düzeltmesi öğrenme

Notebook: [08_tur_hata_duzeltme_deneyi.ipynb](../../../notebooks/collaborative/08_tur_hata_duzeltme_deneyi.ipynb)

## Amaç

Tür bilgisini doğrudan puan profili olarak kullanmak yerine MF modelinin eğitim hatalarını düzeltmek için kullanmayı denemek.

## Yapılanlar

- Kayıtlı MF modelinin eğitim tahminleri hesaplanır; gerçek puandan tahmin çıkarılarak yönlü artık hatalar oluşturulur.
- Her kullanıcı ve tür için artık hatalardan yumuşatılmış düzeltmeler öğrenilir.
- Bir filmin türlerine ait düzeltmelerin ortalaması, farklı ağırlıklarla MF tahminine eklenir.
- Düzeltmesiz MF kontrolüyle aday ağırlıklar aynı doğrulama sıralamasında karşılaştırılır; eğitim geçmişi grupları ayrıca incelenir.
- Düzeltme modeli ve film özellikleri kaydedilir; yükleme sonrasında parametre ve tahmin tutarlılığı kontrol edilir.

## İlgili dosyalar

- [content.py](../../../src/film_diary_recommendation/collaborative/genres.py)
- [model.py](../../../src/film_diary_recommendation/collaborative/model.py)
- [evaluation.py](../../../src/film_diary_recommendation/evaluation.py)
- [storage.py](../../../src/film_diary_recommendation/collaborative/storage.py)

Düzeltme modelleri `models/runs/tur_hata_duzeltme/`, ağırlık karşılaştırmaları ve seçim kayıtları `results/runs/tur_hata_duzeltme/` altında tutulur.

