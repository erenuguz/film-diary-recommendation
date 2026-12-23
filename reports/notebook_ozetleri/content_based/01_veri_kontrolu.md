# 01 — MovieLens 32M veri kontrolü

Notebook: [01_veri_kontrolu.ipynb](../../../notebooks/content_based/01_veri_kontrolu.ipynb)

## Amaç

MovieLens 32M film kataloğunu ve TMDB bağlantılarını incelemek.

## Yapılanlar

- Gerekli dört CSV dosyasının varlığı kontrol edilir.
- Film ve bağlantı tabloları MovieLens kimliği üzerinden eşleştirilir.
- Eksik başlıklar, türler, TMDB kimlikleri ve tekrar eden TMDB bağlantıları sayılır.
- Puan tablosu belleğe alınmaz; model eğitimi veya TMDB isteği yapılmaz.

## İlgili dosyalar

- [data.py](../../../src/film_diary_recommendation/content_based/data.py)
- [config.py](../../../src/film_diary_recommendation/config.py)
