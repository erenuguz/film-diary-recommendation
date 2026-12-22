# BPR32 son test değerlendirmesi

Model: tür katkılı BPR32, 60 dönem, temel ve tür cezası 0.01, seed 42.
Ayarlar 16. deneyde doğrulama üzerinden seçildi. Yeniden eğitim yapılmadı.
Test sonucu yeni model/ayar seçmek için kullanılmadı.

Değerlendirilen kullanıcı: 6005.

| Yöntem | Precision@10 | Recall@10 | Hit Rate@10 |
| --- | ---: | ---: | ---: |
| Yumuşatılmış referans | 0.048010 | 0.035623 | 0.332556 |
| BPR32 | 0.160933 | 0.130860 | 0.711907 |

## Kapsam ve sınırlar
- Önceki modellerde aynı test kümesinin sonuçları görüldü.
- Bu ölçüm seçilen seed 42 kaydına aittir; seed ortalaması değildir.
- Bilinen kullanıcıların eğitimde bilinen filmleri üzerinden ölçüm yapıldı.
- Yeni film/dizi ve yeni kullanıcı cold start problemi çözülmüş sayılmaz.
- Sonucun tamamlanması web uygulaması entegrasyonunun tamamlanması değildir.

## Sonraki çalışma
Mevcut adayı karşılaştırma referansı olarak sakla. İçerik tabanlı yöntemi, eğitimde puanı bulunmayan içerikler ve yeni kullanıcılar için ayrı deneyle değerlendir.