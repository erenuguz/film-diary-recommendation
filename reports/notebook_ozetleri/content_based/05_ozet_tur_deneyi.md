# 05 — Özet ve tür benzerliği

Notebook: [05_ozet_tur_deneyi.ipynb](../../../notebooks/content_based/05_ozet_tur_deneyi.ipynb)

## Amaç

Tür bilgisinin, yalnızca özetle oluşturulan benzer film listelerini nasıl değiştirdiğini incelemek.

## Yapılanlar

- Önceki özet deneyinin aday havuzu ve kayıtlı vektörleri kullanılır; veri tekrar indirilmez veya vektör hesaplanmaz.
- Vektör kaydının film kimlikleri, sırası ve özetleri mevcut katalogla karşılaştırılır.
- Tür benzerliği, ortak tür sayısının tür birleşimine oranı olan Jaccard ile hesaplanır.
- Skor, `(1 − ağırlık) × özet benzerliği + ağırlık × Jaccard` olarak hesaplanır.
- Özet kosinüsü −1 ile 1, Jaccard 0 ile 1 arasındadır. Ağırlıklar olasılık veya kalibre edilmiş katkı oranı olarak yorumlanmaz.
- Türü eksik kayıtlarda Jaccard bilinmiyor kabul edilir; aday havuzda tutulup yalnızca özet skoru kullanılır. Bu yaklaşımın eksik türlere sahip adayların sıralamasını da etkileyebileceği dikkate alınır.
- Tür ağırlığı sıfırken önceki ilk 10 listesinin ve skorların korunduğu doğrulanır.
- İlk inceleme 0, 0.10 ve 0.25 ağırlıklarıyla Interstellar üzerinde yapılır. İkinci hücrede kaynak MovieLens kimliği değiştirilerek The Prestige (48780) ve Zodiac (51540) ayrıca incelenebilir.
- Üç kaynak film de bütün listelerde adaylardan çıkarılır.
- Sonuçlar ayrı deney klasörüne kaydedilir; bu üç örnekten nihai ağırlık veya genel başarı sonucu seçilmez.

## İlgili dosyalar

- [genres.py](../../../src/film_diary_recommendation/content_based/genres.py)
- [similarity.py](../../../src/film_diary_recommendation/content_based/similarity.py)
