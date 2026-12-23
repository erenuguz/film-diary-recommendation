# 15 — Eğitim geçmişine göre kullanıcı grubu analizi

Notebook: [15_model_degerlendirme.ipynb](../../../notebooks/collaborative/15_model_degerlendirme.ipynb)

## Amaç

Vektör boyutu karşılaştırmasını kullanıcıların eğitim geçmişi uzunluğuna göre ayrıntılandırmak.

## Yapılanlar

- Tamamlanmış boyut–seed deneyinin kullanıcı bazındaki kayıtları okunur ve ortalama ölçümlerin kaynak kayıtlarla eşleşmesi kontrol edilir.
- Her seed içinde aynı kullanıcıların karşılaştırıldığı ve her kullanıcının bütün başlangıçlarda bulunduğu doğrulanır.
- Kullanıcı başına önce seed ortalaması alınır; ardından eğitimdeki puanlama sayısına göre az, orta ve çok geçmişli gruplar oluşturulur.
- Her grupta kullanıcı sayısı, Recall farkı ve Hit Rate ölçümleri birlikte özetlenir.
- Bu notebook yeni model eğitmez ve test ölçümü yapmaz; kayıtlı doğrulama ölçümlerini kullanıcı grupları açısından inceler.

## İlgili dosyalar

- [data.py](../../../src/film_diary_recommendation/data.py)
- [storage.py](../../../src/film_diary_recommendation/collaborative/storage.py)

Grup karşılaştırmaları, kullanıcı özetleri ve değerlendirme bilgileri `results/runs/model_degerlendirme/` altında saklanır.

