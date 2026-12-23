# 02 — Öneri sıralaması ve yumuşatılmış referans

Notebook: [02_siralama_ve_referans.ipynb](../../../notebooks/collaborative/02_siralama_ve_referans.ipynb)

## Amaç

Puan tahmini yapan MF modelini öneri sıralaması açısından değerlendirmek ve karşılaştırma referansını geliştirmek.

## Yapılanlar

- Önceki bölümün kayıtlı MF modeli yüklenir; örnek bir kullanıcının eğitim geçmişi ve aday filmleri incelenir.
- Kullanıcının eğitimde puanladığı filmler adaylardan çıkarılarak ilk öneriler hazırlanır.
- Ham film ortalamasının az gözlemli filmleri nasıl sıraladığını incelemek için puanlama sayılarıyla birlikte değerlendirme yapılır.
- Az puanlanan filmlerin ortalamasını genel ortalamaya yaklaştıran yumuşatma yöntemi uygulanır.
- Yöntemler aynı kullanıcı ve aday havuzunda Precision, Recall ve Hit Rate ölçümleriyle karşılaştırılır; kullanıcı bazındaki eşleşmeler ayrıca incelenir.

## İlgili dosyalar

- [baselines.py](../../../src/film_diary_recommendation/collaborative/baselines.py)
- [evaluation.py](../../../src/film_diary_recommendation/evaluation.py)
- [recommend.py](../../../src/film_diary_recommendation/collaborative/recommend.py)

Yeni sıralama ölçümleri `results/runs/`, önceki deneyin karşılaştırma kayıtları `results/historical/` altında tutulur.

