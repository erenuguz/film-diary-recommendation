# 11 — Tür katkılı BPR ve eğitim süresi

Notebook: [11_bpr_tur_deneyi.ipynb](../../../notebooks/collaborative/11_bpr_tur_deneyi.ipynb)

## Amaç

Tür uyumunu BPR eğitiminin içine katmak ve eğitim süresinin etkisini kontrollü biçimde incelemek.

## Yapılanlar

- Film türleri modelin film sırasına hizalanır; her filmin tür katkısı kendi tür sayısına bölünerek normalleştirilir.
- Kullanıcıya ait tür ağırlıkları, kullanıcı ve film vektörleriyle birlikte öğrenilir; tür düzenlileştirmesi adayları BPR referansıyla karşılaştırılır.
- Seçilen adayın tür parametreleri ve doğrulama ölçümleri dosyadan yüklenerek kontrol edilir.
- Ayrı bir çalışma kaydında dönem sınırı artırılır ve önceki eğitim bölümüyle parametre ve ölçüm eşleşmesi denetlenir.
- Erken durdurma kuralı tanımlanır; seçilen dönem ve çalışma özeti son modelden ayrı olarak kaydedilir.

## İlgili dosyalar

- [bpr_genres.py](../../../src/film_diary_recommendation/collaborative/bpr_genres.py)
- [content.py](../../../src/film_diary_recommendation/collaborative/genres.py)
- [evaluation.py](../../../src/film_diary_recommendation/evaluation.py)
- [storage.py](../../../src/film_diary_recommendation/collaborative/storage.py)

İlk adaylar `models/runs/bpr_tur/` ve `results/runs/bpr_tur/`, uzun eğitim deneyi ise karşılık gelen `bpr_tur_donem/` klasörlerinde tutulur.

