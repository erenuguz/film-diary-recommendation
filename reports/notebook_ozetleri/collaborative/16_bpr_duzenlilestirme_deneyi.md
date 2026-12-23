# 16 — Tür katkılı BPR'de düzenlileştirme karşılaştırması

Notebook: [16_bpr_duzenlilestirme_deneyi.ipynb](../../../notebooks/collaborative/16_bpr_duzenlilestirme_deneyi.ipynb)

## Amaç

Seçilen tür katkılı BPR yapısında temel BPR düzenlileştirmesinin etkisini incelemek.

## Yapılanlar

- Vektör boyutu, dönem sayısı, tür düzenlileştirmesi ve başlangıç sabit tutulurken BPR düzenlileştirmesi adayları karşılaştırılır.
- Mevcut kontrol modeli yeniden kullanılır; yeni adaylarda aynı başlangıç parametreleri ve aynı örnekleme RNG durumu korunur.
- Ara model ve RNG kayıtları alınır; son dönem modelleri dosyadan yüklenerek değerlendirilir.
- Genel sıralama ölçümlerine ek olarak eğitim geçmişi grupları incelenir; bu gruplama yalnızca deneyin kontrol seed'ine aittir.
- Seçim ana ölçüt olan doğrulama Recall değerine göre yapılır; eşitlikte mevcut kontrol önceliği korunur ve deney kayıtları saklanır.

## İlgili dosyalar

- [bpr_genres.py](../../../src/film_diary_recommendation/collaborative/bpr_genres.py)
- [evaluation.py](../../../src/film_diary_recommendation/evaluation.py)
- [storage.py](../../../src/film_diary_recommendation/collaborative/storage.py)

Modeller `models/runs/bpr_duzenlilestirme/`, aday ve kullanıcı grubu karşılaştırmaları `results/runs/bpr_duzenlilestirme/` altında tutulur.

