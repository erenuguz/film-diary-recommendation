# 05 — MF düzenlileştirme karşılaştırması

Notebook: [05_duzenlilestirme_deneyi.ipynb](../../05_duzenlilestirme_deneyi.ipynb)

## Amaç

MF modelinin düzenlileştirme ayarını kontrollü biçimde karşılaştırmak.

## Yapılanlar

- Kayıtlı modelden aynı veri ayrımı ve kimlik eşlemeleri geri yüklenir; doğrulama sıralama bağlamı hazırlanır.
- Diğer eğitim ayarları sabit tutularak düzenlileştirme adayları ayrı ayrı eğitilir.
- Adaylar doğrulama Recall değerine, eşitlikte doğrulama MAE değerine göre değerlendirilir.
- Seçilen aday, önceki MF modeli ve yumuşatılmış referans aynı öneri protokolünde karşılaştırılır.
- Kullanıcı bazındaki karşılaştırmalar ve eğitim geçmişine göre gruplamalar da incelenerek dönem kayıtları ve seçim bilgileri saklanır.

## İlgili dosyalar

- [training.py](../../src/film_diary_recommendation/training.py)
- [model.py](../../src/film_diary_recommendation/model.py)
- [evaluation.py](../../src/film_diary_recommendation/evaluation.py)
- [storage.py](../../src/film_diary_recommendation/storage.py)

Modeller `models/runs/duzenlilestirme/`, ölçümler ve karar kayıtları `results/runs/duzenlilestirme/` altında tutulur.
