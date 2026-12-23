# 03 — MF vektör boyutu karşılaştırması

Notebook: [03_boyut_deneyleri.ipynb](../../../notebooks/collaborative/03_boyut_deneyleri.ipynb)

## Amaç

Matris faktörizasyonunda vektör boyutunun puan tahmini ve öneri sıralaması üzerindeki etkisini incelemek.

## Yapılanlar

- Aynı veri ayrımı korunarak farklı vektör boyutları için bağımsız MF eğitimleri tanımlanır.
- Öğrenme oranı ve düzenlileştirme sabit tutulur; belirli dönemlerde eğitim ve doğrulama ölçümleri alınır.
- Her adayın kontrol noktası, doğrulama Recall değerine ve eşitlik durumunda doğrulama MAE değerine göre seçilir.
- Seçilen dönemlerin yanında seçilmeyen kontrol noktaları da saklanarak eğitim süresinin etkisi izlenir.
- Aday seçimi doğrulama üzerinden yapılır; test kümesi bu seçimde kullanılmaz.

## İlgili dosyalar

- [model.py](../../../src/film_diary_recommendation/collaborative/model.py)
- [training.py](../../../src/film_diary_recommendation/collaborative/training.py)
- [evaluation.py](../../../src/film_diary_recommendation/evaluation.py)
- [storage.py](../../../src/film_diary_recommendation/collaborative/storage.py)

Yeni aday modeller `models/runs/`, boyut karşılaştırmaları `results/runs/`, önceki deney geçmişleri `results/historical/` altında tutulur.

