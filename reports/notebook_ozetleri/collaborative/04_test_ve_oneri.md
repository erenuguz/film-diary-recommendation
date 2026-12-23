# 04 — Kayıtlı MF modelinin testi ve öneri üretimi

Notebook: [04_test_ve_oneri.ipynb](../../../notebooks/collaborative/04_test_ve_oneri.ipynb)

## Amaç

Seçilmiş MF modelini dosyadan yükleyerek değerlendirme ve öneri üretme akışını tamamlamak.

## Yapılanlar

- Model parametreleri, kullanıcı–film kimlik sıraları ve kayıtlı veri ayrımı birlikte yüklenir.
- Yüklenen modelin doğrulama hatası kayıtlı ölçümlerle karşılaştırılarak yükleme tutarlılığı kontrol edilir.
- Test ölçümü etkinleştirildiğinde model ile yumuşatılmış referansın hem puan hataları hem öneri sıralamaları değerlendirilir.
- Aday film kuralları ve beğeni tanımı yöntemler arasında aynı tutulur; test ölçümleri yeni ayar seçimi için kullanılmaz.
- Örnek bir MovieLens kullanıcısı için eğitim geçmişi dışında kalan filmlerden öneri listesi üretilir.

## İlgili dosyalar

- [storage.py](../../../src/film_diary_recommendation/collaborative/storage.py)
- [model.py](../../../src/film_diary_recommendation/collaborative/model.py)
- [evaluation.py](../../../src/film_diary_recommendation/evaluation.py)
- [recommend.py](../../../src/film_diary_recommendation/collaborative/recommend.py)

Model `models/` içindeki seçilmiş klasörden okunur; yeni test tabloları ve protokol bilgileri `results/runs/` altında saklanır.

