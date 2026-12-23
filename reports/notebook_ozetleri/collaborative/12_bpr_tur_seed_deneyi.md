# 12 — Tür katkılı BPR için eşit süreli seed karşılaştırması

Notebook: [12_bpr_tur_seed_deneyi.ipynb](../../../notebooks/collaborative/12_bpr_tur_seed_deneyi.ipynb)

## Amaç

Tür katkısının farklı başlangıçlarda, normal BPR ile aynı eğitim süresi kullanıldığında nasıl davrandığını incelemek.

## Yapılanlar

- Tamamlanmış dönem deneyinden sabit eğitim süresi ve tür düzenlileştirmesi okunur; veri ayrımı yeniden doğrulanır.
- Normal BPR ile tür katkılı BPR aynı dönem sayısıyla karşılaştırılır ve bu deneyde dönem seçimi yeniden yapılmaz.
- Kayıtlı kontrol modeli yeniden kullanılır; diğer gerekli modeller farklı seed değerleriyle eğitilir.
- Yeni eğitimlerde ara model dosyaları ve rastgele sayı üretecinin durumu kaydedilir; son dönem ölçümleri kullanıcı bazında eşleştirilir.
- Başlangıç ortalamaları ve farkların değişkenliği özetlenir; kaydedilen modellerin kimlik sıraları ve doğrulama ölçümleri geri yüklenerek kontrol edilir.

## İlgili dosyalar

- [bpr.py](../../../src/film_diary_recommendation/collaborative/bpr.py)
- [bpr_genres.py](../../../src/film_diary_recommendation/collaborative/bpr_genres.py)
- [evaluation.py](../../../src/film_diary_recommendation/evaluation.py)
- [storage.py](../../../src/film_diary_recommendation/collaborative/storage.py)

Modeller `models/runs/bpr_tur_seed/`, karşılaştırmalar ve yükleme kontrolleri `results/runs/bpr_tur_seed/` altında saklanır.

