# 10 — BPR ile doğrudan sıralama öğrenimi

Notebook: [10_bpr_deneyi.ipynb](../../../notebooks/collaborative/10_bpr_deneyi.ipynb)

## Amaç

Bireysel film önerisinde puan hatası yerine film çiftlerinin göreli sıralamasını öğrenen BPR yaklaşımını uygulamak.

## Yapılanlar

- Eğitimde beğenilmiş filmler pozitif örnek olarak alınır; karşılaştırma filmleri kullanıcının eğitimde puanlamadığı filmlerden seçilir.
- Kullanıcı–beğenilen film–puanlanmamış film üçlüleriyle kullanıcı ve film vektörleri ile film sapmaları güncellenir; puanlanmamış filmler kesin olumsuz geri bildirim olarak yorumlanmaz.
- Doğrulama Recall ölçümüyle kontrol noktaları karşılaştırılır ve yeni en iyi modeller eğitim sırasında kaydedilir.
- Yüklenen BPR modeli MF referansıyla karşılaştırılır; ayrı hücrelerde test değerlendirmesi ve örnek kullanıcıya öneri üretimi bulunur.
- BPR çıktısı puan tahmini olarak değil sıralama skoru olarak kullanılır; aktif modelin dosya bilgileri ayrıca kaydedilir.

## İlgili dosyalar

- [bpr.py](../../../src/film_diary_recommendation/collaborative/bpr.py)
- [evaluation.py](../../../src/film_diary_recommendation/evaluation.py)
- [recommend.py](../../../src/film_diary_recommendation/collaborative/recommend.py)
- [storage.py](../../../src/film_diary_recommendation/collaborative/storage.py)

Modeller `models/runs/bpr/`, ölçümler `results/runs/bpr/`, yerel aktif model işaretçisi `models/active_bpr.json` altında saklanır.

