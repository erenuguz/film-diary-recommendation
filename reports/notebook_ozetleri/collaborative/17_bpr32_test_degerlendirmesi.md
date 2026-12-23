# 17 — BPR32 test değerlendirmesi

Notebook: [17_bpr32_test_degerlendirmesi.ipynb](../../../notebooks/collaborative/17_bpr32_test_degerlendirmesi.ipynb)

## Amaç

Doğrulama sonuçlarıyla seçilen tür katkılı BPR32 modelini mevcut test ayrımında değerlendirmek.

## Yapılanlar

- Kayıtlı model, kimlik eşlemeleri, veri ayrımı ve tür özellikleri kontrol edilir.
- Model yeniden eğitilmeden yumuşatılmış film ortalamasıyla karşılaştırılır.
- Precision@10, Recall@10 ve Hit Rate@10 hesaplanır.
- Sonuçlar kullanıcıların eğitim geçmişi uzunluğuna göre incelenir.
- Değerlendirme protokolü ve sonuç tabloları saklanır. Aynı test ayrımı önceki modellerde de kullanılmıştır.

## İlgili dosyalar

- [bpr_genres.py](../../../src/film_diary_recommendation/collaborative/bpr_genres.py)
- [storage.py](../../../src/film_diary_recommendation/collaborative/storage.py)
- [evaluation.py](../../../src/film_diary_recommendation/evaluation.py)
