# MovieLens 32M: İçerik ve Davranış Öneri Deneyleri

## Amaç

Kullanıcının belirttiği üç beğeniden film önerisi üretmek ve eğitimde
puanı bulunmayan filmlerde içerik bilgisinin katkısını incelemek.

## Veri ve yöntem

Deney kataloğu 57,923 filmden oluşuyor.
Eğitimde yalnızca 2015-01-01 öncesindeki izin verilen puanlar
kullanıldı. Nihai test kullanıcılarının bütün puanları eğitimden çıkarıldı.
Önceki örneklemler ve değerlendirme kullanıcıları yeni test dışında tutuldu.

Hedeflenen 2.000 yeni kullanıcı yerine uygun koşulları sağlayan
1139 bağımsız kullanıcı bulundu.
Yeni eğitim desteğine göre profil uygunluğu kontrol edildiğinde
1139 kullanıcı değerlendirmede kaldı.
Normal ve soğuk koşulda aynı başlangıç profilleri kullanıldı.

Davranış modeli, en az 20 eğitim puanı olan filmlerde ikili beğeni
etkileşimlerinin kosinüs benzerliğini kullanıyor. Film başına 200 komşu
saklanıyor. Kullanıcının üç başlangıç filmine maksimum benzerlikle adaylar
getiriliyor. Adaylar, kullanıcı bazında normalize edilmiş
%75 yumuşatılmış puan ve %25 davranış benzerliğiyle sıralanıyor.
Puan yumuşatma katsayısı 20.

Anahtar kelime, yönetmen, oyuncu ve özet yöntemleri karşılaştırıldı.
Doğrulamada seçilen içerik yöntemi: **icerik_rrf**.
Zorunlu keşif kontenjanı varsayılan yönteme eklenmedi.

## Nihai genel sonuç

| yontem | kullanici_sayisi | precision_10 | recall_10 | hit_rate_10 | ndcg_10 |
| --- | --- | --- | --- | --- | --- |
| cold_davranis_puan | 1139 | 0.148815 | 0.043949 | 0.575944 | 0.164947 |
| cold_genel_puan | 1139 | 0.087709 | 0.024638 | 0.412643 | 0.109386 |
| icerik_secili | 1139 | 0.033977 | 0.011295 | 0.226514 | 0.044563 |
| normal_davranis_puan | 1139 | 0.148025 | 0.043863 | 0.569798 | 0.164063 |
| normal_genel_puan | 1139 | 0.087884 | 0.024655 | 0.411765 | 0.109518 |
| rastgele | 1139 | 0.000527 | 0.000047 | 0.005268 | 0.000528 |

## Soğuk başlangıç deneyi

Doğrulama aşamasında seçilip sabitlenen 1071
filmin eğitim puanları soğuk koşulda kaldırıldı. Film metadatası katalogda
korundu. Gizlenen kimlikler öneri seçiminde kullanılmadı; yalnızca ilgili
hedeflerdeki başarıyı ölçmek için kullanıldı.

| yontem | kullanici_sayisi | ilk10_isabet | recall_10 | hit_rate_10 | recall_500 |
| --- | --- | --- | --- | --- | --- |
| cold_davranis_puan | 842 | 0 | 0.000000 | 0.000000 | 0.000000 |
| cold_genel_puan | 842 | 0 | 0.000000 | 0.000000 | 0.000000 |
| icerik_secili | 842 | 32 | 0.006702 | 0.035629 | 0.069320 |
| normal_davranis_puan | 842 | 64 | 0.015807 | 0.073634 | 0.351715 |
| normal_genel_puan | 842 | 17 | 0.003188 | 0.016627 | 0.298739 |
| rastgele | 842 | 0 | 0.000000 | 0.000000 | 0.008830 |

## Güven aralıkları

Kullanıcı bazlı eşleştirilmiş bootstrap, 5.000 tekrar ve %95 aralık kullanıldı.
Birincil ölçüm Recall@10; NDCG@10 ikincil ölçümdür.
Çoklu karşılaştırma düzeltmesi uygulanmadı.

| kume | model | referans | metrik | ortalama_fark | yuzde95_alt | yuzde95_ust | kullanici_sayisi |
| --- | --- | --- | --- | --- | --- | --- | --- |
| genel | normal_davranis_puan | normal_genel_puan | recall_10 | 0.019208 | 0.015249 | 0.023422 | 1139 |
| genel | normal_davranis_puan | normal_genel_puan | ndcg_10 | 0.054545 | 0.045839 | 0.063079 | 1139 |
| cold | icerik_secili | rastgele | recall_10 | 0.006702 | 0.003614 | 0.010659 | 842 |
| cold | icerik_secili | rastgele | ndcg_10 | 0.007134 | 0.004516 | 0.010179 | 842 |

## Sınırlar

- Puanlanmamış önerilerin sevilip sevilmediği bilinmiyor.
- Güncel TMDB metadatası ve hazır metin modeli kullanıldı; deney tam bir
  tarihsel metadata görünümü sunmuyor.
- Soğuk film başarısı kontrollü gizleme ile ölçüldü; bütün yeni içeriklere
  genellenmesi ayrıca doğrulanmalı.
- Başlangıç profilleri iki koşulda da desteklenen üç beğeniden oluşturuldu.
  Hiç tercih belirtmeyen yeni kullanıcı ve dizi önerisi bu deneyde ölçülmedi.
- Nihai test sonuçlarına bakılarak ayar değiştirilmedi.
- Çevrimdışı sonuçlar canlı kullanıcı başarısını garanti etmez.

## Nihai sonuçların değerlendirilmesi

Bağımsız değerlendirme 1139 kullanıcıda
tamamlandı. Normal koşulda eğitilen davranış ve puan birleşiminin
Precision@10 değeri %14.80,
Recall@10 değeri %4.39,
Hit Rate@10 değeri %56.98 ve
NDCG@10 değeri 0.16406 olarak ölçüldü.

Bütün katalogdan yumuşatılmış puanla öneri veren referansın
Recall@10 değeri %2.47 oldu.
Davranış birleşiminin Recall@10 ve NDCG@10 artışları,
kullanıcı bazlı bootstrap güven aralıklarıyla desteklendi.

Gizlenen filmlerde hedef beğenisi bulunan
842 kullanıcıda seçilen içerik yöntemi
ilk 10'da 32 beğeni isabeti buldu.
Cold Recall@10 %0.67,
Cold Recall@500 %6.93 olarak ölçüldü.
İçerik yönteminin rastgele referansa karşı Recall@10 ve NDCG@10
artışları desteklendi. Bununla birlikte mutlak başarı düşük kaldığından
soğuk başlangıç problemi çözülmüş kabul edilmedi.

Bu aşamanın ana çalışma modeli, normal eğitim verisiyle oluşturulan
200 komşulu item-item modeli ve %75 yumuşatılmış puan +
%25 davranış benzerliği sıralamasıdır. Bu ayarlar doğrulama aşamasında
seçildi; nihai test sonucuna göre değiştirilmedi.

Soğuk koşul modeli, filmlerin eğitim bilgisinin kaldırılmasını inceleyen
kontrol koşuludur. İçerik yöntemi ise geçmişi olmayan filmler için ayrı
bir araştırma ve geliştirme bileşeni olarak korunmaktadır.

## Sonraki aşama

Model yükleme ve kimlik eşlemelerinin servis içinde doğrulanması,
öneri yanıt süresinin ölçülmesi ve uygulama bağlantısının kurulması.
İçerik tabanlı soğuk başlangıç geliştirmesi ayrı bir araştırma aşaması
olarak sürdürülebilir.

Deney kayıtları: `results/content_based/nihai_test/f53decadd54ebfd4`

