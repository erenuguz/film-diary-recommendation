# Film Diary — Python öneri servisi rehberi

Python hangi içeriklerin önerileceğini ve sırasını belirler. Spring aday kimliklerini kart verisine dönüştürür, React kartları gösterir. [Ortak servis sözleşmesi ve değişiklik kaydı](https://github.com/erenuguz/film-diary-backend/blob/docs/service-guides/docs/SERVICE_GUIDE.md)

## Mevcut araştırma servisi

MovieLens akışı sayısal bir kullanıcı kimliğine göre film önerir. `/recommendations/{user_id}` mevcut araştırma uç noktasıdır. Servis başlangıçta MovieLens veri dosyalarını ve kayıtlı modeli yükler. `/health` yüklenen model hakkında bilgi verir. [Araştırma ortamını kurma ve çalıştırma](../README.md)

`pyproject.toml` Python 3.11 ve üzerini proje tabanı olarak belirtir. Notebook deneyleri için kullanılan sabit paket sürümlerinin uyumluluğu ayrıca kullanılan Python sürümüne bağlıdır. Sanal ortam, model ve veri dosyaları yerelde kalır.

## İlk Film Diary demosu — planlanan

1. MovieLens servisinden bağımsız açılabilen bir FastAPI giriş noktası oluştur. FastAPI, Spring'den gelen HTTP isteğini Python fonksiyonuna yönlendirir. Yerel port için mevcut 8000 portu kullanılabilir. Araştırma servisi aynı anda çalışırsa iki süreç için farklı port kullanılır.
2. Spring'den `mediaType`, `id` ve isteğe bağlı `limit` al. Örnek giriş `movie` ve `interstellar`. Bu çift Spring'in demo kataloğundaki kaydı tanımlar.
3. Bir film ve bir dizi için küçük bir örnek aday listesi tanımla. Adayların Spring kataloğunda bulunan kimliklerle eşleştiğini kontrol et. Yanıt, öneri sırasındaki `mediaType` ve `id` çiftlerini içersin. Başlık, afiş ve puanı Spring ekler.
4. Film ve dizi isteğini, boş listeyi, bilinmeyen kaynağı, geçersiz limiti ve sıralamayı doğrula. Tam HTTP davranışı ortak sözleşmede.

İlk demo, servislerin bağlantısını sınar. Öneri kalitesi ölçümü MovieLens deneylerinde ve sonraki katalog çalışmasında ayrı yürür.

## Spring'i ne zaman haberdar et?

İç API'nin adresi, portu, alanları, hata kodları, kabul ettiği kimlikler veya sıralama garantisi değişiyorsa ortak sözleşmeyi ve Spring istemcisini aynı iş kapsamında güncelle. Yeni bir model veya veri dosyası demo servisini başlatmak için gerekli hale gelirse çalıştırma adımını ve ilgili ortam değişkenini belgeye ekle. Film ve dizi kartı davranışı etkileniyorsa frontend rehberinde de etkisini belirt. Doğrulanan değişiklik için ortak kayda PR ve test sonucunu ekle.
