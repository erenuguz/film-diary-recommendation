# 01 — Veri hazırlığı ve ilk bireysel puan modeli

Notebook: [01_bireysel_oneri.ipynb](../../../notebooks/collaborative/01_bireysel_oneri.ipynb)

## Amaç

MovieLens verisini tanımak ve bireysel film puanı tahmini için ilk model akışını kurmak.

## Yapılanlar

- Puan ve film tabloları okunarak eksikler, tekrarlar, puan aralığı ve film kimliklerinin katalog karşılıkları kontrol edilir.
- Kullanıcı ve film başına kayıt dağılımları incelenir; kullanıcı bazında eğitim, doğrulama ve test kümeleri oluşturulur.
- Genel, kullanıcı ve film ortalamaları ile kullanıcı–film sapmaları referans yöntemler olarak karşılaştırılır.
- Kimlik eşlemeleri ve vektör uyumu üzerinden ilk matris faktörizasyonu (MF) modeli hazırlanır; eğitim etkinleştirildiğinde doğrulama hatasına göre dönem seçilir.
- Önceki deneyden aktarılan arşiv kayıtları, yeni çalıştırmanın ölçümlerinden ayrı gösterilir.

## İlgili dosyalar

- [data.py](../../../src/film_diary_recommendation/data.py)
- [baselines.py](../../../src/film_diary_recommendation/collaborative/baselines.py)
- [model.py](../../../src/film_diary_recommendation/collaborative/model.py)
- [training.py](../../../src/film_diary_recommendation/collaborative/training.py)

Yeni model kayıtları `models/runs/`, ölçümler `results/runs/`, önceki deney kayıtları ise `results/historical/` altında tutulur.

