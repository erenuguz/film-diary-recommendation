# 06 — Tür profili ve MF ile birleştirme

Notebook: [06_tur_bilgisi_deneyi.ipynb](../../../notebooks/collaborative/06_tur_bilgisi_deneyi.ipynb)

## Amaç

Film türlerinden kullanıcı profili oluşturmak ve bu profili MF tahminleriyle birlikte kullanmayı denemek.

## Yapılanlar

- Film türleri çoklu etiketli bir özellik matrisine dönüştürülür ve modelin film sırasına hizalanır.
- Kullanıcının tür bazındaki puanları kendi genel puanlama ortalamasına göre değerlendirilir; az gözlemli tür farklarına yumuşatma uygulanır.
- Tür modeli tek başına, MF modeli ve yumuşatılmış referansla aynı doğrulama protokolünde karşılaştırılır.
- MF ve tür skorlarını birleştiren farklı ağırlıklar denenir; kullanıcıların eğitim geçmişine göre ek karşılaştırma yapılır.
- Tür profilleri, film özellikleri ve ilgili MF dosyasına ait bilgiler kaydedilerek geri yükleme tutarlılığı kontrol edilir.

## İlgili dosyalar

- [content.py](../../../src/film_diary_recommendation/collaborative/genres.py)
- [baselines.py](../../../src/film_diary_recommendation/collaborative/baselines.py)
- [evaluation.py](../../../src/film_diary_recommendation/evaluation.py)
- [storage.py](../../../src/film_diary_recommendation/collaborative/storage.py)

Karşılaştırmalar `results/runs/tur_bilgisi/`, tür modeli ve hibrit model bilgileri `models/runs/hibrit/` altında tutulur.

