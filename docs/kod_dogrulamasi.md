# Kod doğrulaması — 30 Ekim 2026

Bu belge kodun taşınma doğrulamasıdır; yeni bir MovieLens model karşılaştırması değildir.

- Ortam: Python 3.12.14, NumPy 2.3.5, pandas 2.2.3.
- `unittest` ile 13 kontrol geçti; servis bağımlılıkları kurulu ortamda HTTP testi de çalıştı.
- Dört notebook geçici küçük veri üzerinde, ayrı Python durumlarıyla yürütüldü.
  Eğitim, kalıcı model dosyası, yeniden yükleme, sıralama ve test kaydı akışı kontrol edildi.
- GroupLens'ten alınan MovieLens 1M üzerinde veri kalitesi ve ayrım sayıları doğrulandı.
- Doğrulama MAE değerleri: genel ortalama 0.936524691, kullanıcı ortalaması 0.831244635,
  film ortalaması 0.784154703, ortak sapmalar 0.720564771.
- MF8 bir dönem sonrası MAE 0.737725351 ve RMSE 0.929000362; önceki deneyin
  gösterilen sonuçlarıyla eşleşti.
- Bütün 50 dönemlik büyük eğitimler bu doğrulamada yeniden yapılmadı.
- `results/historical/` kayıtları eski deneylerdir; `results/runs/` yeni yerel ölçümlerdir.

Ham MovieLens dosyaları ve bu kontrollerdeki geçici modeller Git'e eklenmedi.
