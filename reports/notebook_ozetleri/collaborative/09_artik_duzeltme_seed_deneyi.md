# 09 — Tür düzeltmesinin seed ve bootstrap kontrolü

Notebook: [09_artik_duzeltme_seed_deneyi.ipynb](../../../notebooks/collaborative/09_artik_duzeltme_seed_deneyi.ipynb)

## Amaç

MF artık hatalarından öğrenilen tür düzeltmesinin başlangıç değişkenliğini ve kullanıcı örneklemesine bağlı belirsizliğini incelemek.

## Yapılanlar

- Kayıtlı MF modelleri yüklenir; veri ayrımı ve kimlik sıralarının aynı olduğu doğrulanır.
- Her MF modelinin kendi eğitim hatalarından ayrı tür düzeltmesi öğrenilir; düzeltme ağırlığı yeniden seçilmez.
- Düzeltmesiz ve düzeltilmiş MF yöntemleri her seed için eşleştirilerek karşılaştırılır.
- Kullanıcı bazındaki farklar önce seed'ler üzerinde ortalanır, ardından kullanıcıları tekrar örnekleyen bootstrap analizi uygulanır.
- Model kayıtları ve yükleme kontrolleriyle birlikte ortalama, değişkenlik ve bootstrap kayıtları saklanır; analiz aynı doğrulama kümesi kapsamında ele alınır.

## İlgili dosyalar

- [content.py](../../../src/film_diary_recommendation/collaborative/genres.py)
- [evaluation.py](../../../src/film_diary_recommendation/evaluation.py)
- [storage.py](../../../src/film_diary_recommendation/collaborative/storage.py)

Düzeltme modelleri `models/runs/tur_hata_duzeltme_seed/`, karşılaştırma ve bootstrap kayıtları `results/runs/tur_hata_duzeltme_seed/` altında tutulur.

