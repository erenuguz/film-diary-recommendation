# 06 — Üç başlangıç beğenisiyle doğrulama karşılaştırması

Notebook: [06_ozet_tur_dogrulama.ipynb](../../../notebooks/content_based/06_ozet_tur_dogrulama.ipynb)

## Amaç

Özet ve Jaccard tür katkısını, aynı kullanıcıların ayrılmış beğenileri üzerinde karşılaştırmak.

## Yapılanlar

- MovieLens 32M kullanıcılarından seed 42 ile 1.000 kişi seçilir. CSV parça parça okunur; bütün puanlar belleğe yüklenmez.
- Seçilenlerin bütün puanları kullanıcı içi zaman sırasına göre yaklaşık %70 geçmiş, %15 doğrulama ve %15 test olarak ayrılır. Eşit zaman damgaları aynı kümede kalır; bu nedenle oranlar değişebilir ve bazı kullanıcıların doğrulama veya testi boş kalabilir.
- Kullanıcı örneği, kaynak dosya özeti ve ayrımlar kaydedilir. Değerlendirme yalnızca geçmiş ve doğrulamayı okur; test beğenileriyle ayar seçilmez.
- Her uygun kullanıcı için geçmişindeki, aday kataloğunda bulunan en son üç adet 4 veya üzeri puanlı film başlangıç beğenisi olarak kullanılır. Puan büyüklüğüne göre ek ağırlık verilmez.
- Her kaynak ayrı öneri getirir. Üç liste sırayla birleştirilir; tekrarlar ve geçmişte puan verilmiş bütün filmler çıkarılır. Kaynak sırası yakın tarihliden eskiye doğrudur; ilk kaynak 10. öneriyi de getirebilir.
- Tür ağırlıkları 0, 0.10 ve 0.25 aynı kullanıcılar ve aynı adaylar üzerinde karşılaştırılır. Vektörler diskten yüklenir; metin modeli eğitilmez.
- Precision@10, Recall@10, Hit Rate@10 ve ikili beğeniyle NDCG@10 makro ortalamaları hesaplanır. Katalog dışında kalan doğrulama beğenileri de Recall ve NDCG'nin ideal sıralama hesabında tutulur.
- Üç geçmiş beğenisi bulunmayan veya doğrulamada beğenisi olmayan kullanıcılar nedenleriyle kaydedilir. Sonuçlar bu uygun kullanıcı grubuna aittir.
- Güncel TMDB metaverisi kullanıldığı için deney geçmişteki gerçek katalog durumunu birebir canlandırmaz. Bu, gerçek yeni kullanıcılarla yapılmış canlı bir test değildir.
- İlk karşılaştırma sonuçlarından otomatik nihai ağırlık seçilmez. Genel başarı için güçlü referans yöntemler ve ayrı test değerlendirmesi gerekecektir.

## İlgili dosyalar

- [validation_data.py](../../../src/film_diary_recommendation/content_based/validation_data.py)
- [validation.py](../../../src/film_diary_recommendation/content_based/validation.py)
