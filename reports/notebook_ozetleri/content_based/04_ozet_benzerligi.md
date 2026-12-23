# 04 — Üç film için özet benzerliği

Notebook: [04_ozet_benzerligi.ipynb](../../../notebooks/content_based/04_ozet_benzerligi.ipynb)

## Amaç

Interstellar, The Prestige ve Zodiac için ayrı ayrı benzer film listeleri oluşturmak.

## Yapılanlar

- Tamamlanmış katalog taramasından uygun filmler okunur.
- İngilizce özetler hazır all-MiniLM-L6-v2 modeliyle normalize edilmiş vektörlere dönüştürülür.
- Vektörler parçalar halinde kaydedilir; sonraki çalıştırmada tamamlanan parçalar kullanılır.
- Her kaynak film için kosinüs benzerliğine göre ilk 10 aday hesaplanır.
- Üç kaynak film de öneri adaylarından çıkarılır. Vektör ortalaması veya kullanıcı profili oluşturulmaz.
- Adlar, özetler ve benzerlik skorları inceleme için kaydedilir.
- Tür, oyuncu, yönetmen veya genel puan sıralama girdisi değildir.

## İlgili dosyalar

- [similarity.py](../../../src/film_diary_recommendation/content_based/similarity.py)

Bu çalışma nitel bir benzerlik kontrolüdür; kullanıcı beğenisini ölçen bağımsız başarı testi veya model eğitimi değildir.
