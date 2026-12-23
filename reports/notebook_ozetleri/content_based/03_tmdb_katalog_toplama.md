# 03 — MovieLens 32M içerik toplama

Notebook: [03_tmdb_katalog_toplama.ipynb](../../../notebooks/content_based/03_tmdb_katalog_toplama.ipynb)

## Amaç

MovieLens 32M çalışma kataloğunun tamamını tarayıp özet benzerliği deneyine uygun kayıtları ayırmak.

## Yapılanlar

- TMDB detayları İngilizce alınır; mevcut JSON dosyaları yeniden kullanılır.
- Varsayılan olarak dört paralel bağlantı kullanılır; her bağlantının kendi HTTP oturumu vardır.
- Aynı TMDB kimliği tek kez indirilir. Tamamlanan kayıtlar kaynak katalog sırasıyla yazılır.
- Geçici bağlantı ve sunucu hataları yeniden denenir. Token hatasında işlem durur.
- Her indirilen içerik diske kaydedilir; kesilen işlem yeniden başlatılabilir.
- Eksik kimlik, IMDb çelişkisi, yıl farkı, boş özet ve tekrarlı içerik ayrı tutulur.
- Aynı yıl şartı bu ilk deneyin temkinli seçimidir; yıl farkı yanlış film kanıtı sayılmaz.
- Tür bilgisi kaydedilir ancak uygunluk için zorunlu değildir.
- IMDb ve yıl uyumu, eşleştirme doğruluğunun mutlak garantisi değildir. Adlar da inceleme tablosunda saklanır.

## İlgili dosyalar

- [tmdb.py](../../../src/film_diary_recommendation/content_based/tmdb.py)

Kaynak katalog ve indirilen içerikler `data/content_based/` altında yerel olarak saklanır.
