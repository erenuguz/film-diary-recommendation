# 07 — Tür karışımının rastgele başlangıç kontrolü

Notebook: [07_rastgele_baslangic_deneyi.ipynb](../../../notebooks/collaborative/07_rastgele_baslangic_deneyi.ipynb)

## Amaç

MF ve tür skorlarının birleştirilmesinin farklı rastgele başlangıçlarda nasıl davrandığını incelemek.

## Yapılanlar

- Veri ayrımı, eğitim süresi ve karışım ağırlığı sabit tutularak farklı seed değerleri karşılaştırılır.
- Mevcut kontrol modeli ve tür profili yüklenir; diğer başlangıçlar için yeni MF modelleri eğitilir.
- Her seed içinde MF ile tür karışımlı yöntem aynı kullanıcılar ve aday filmler üzerinde eşleştirilerek değerlendirilir.
- Başlangıçlar arasındaki ortalamalar, standart sapmalar ve Recall farkları hesaplanır.
- Eğitim geçmişleri, kullanıcı bazındaki ölçümler ve model yolları kaydedilerek karşılaştırmanın izlenebilirliği korunur.

## İlgili dosyalar

- [training.py](../../../src/film_diary_recommendation/collaborative/training.py)
- [content.py](../../../src/film_diary_recommendation/collaborative/genres.py)
- [evaluation.py](../../../src/film_diary_recommendation/evaluation.py)
- [storage.py](../../../src/film_diary_recommendation/collaborative/storage.py)

Yeni MF modelleri `models/runs/rastgele_baslangic/`, karşılaştırma kayıtları `results/runs/rastgele_baslangic/` altında saklanır.

