# Tek filmden benzer film aday havuzu

## Karar ve kapsam

Havuz, referans TMDB film kimliğinden varsayılan olarak 50 tekil aday üretir. Adayın hangi kanallardan geldiğini, kaynak sırasını ve varsa ortak TMDB kimliklerini döndürür. Referans film, kullanıcının hariç tuttuğu filmler, yayın tarihi belirsiz içerikler ve kesim tarihinde henüz yayımlanmayanlar baştan çıkarılır. Aday havuzu için birincil ölçüm Recall@50. Kullanıcıya sunulacak son listenin değerlendirmesi Recall@10 ile ayrıca izleniyor.

Ürün için öneri sinyalleri TMDB film detayları, anahtar kelimeleri ve kredilerinden geliyor. Yerel deneydeki doğrulanmış katalog, hazır özet vektörlerini film kimlikleriyle güvenle eşlemek için kullanılıyor. Ürüne ait TMDB kimliklerinden doğrudan indeks oluşturabilen giriş de var.

## Katalog ve veri kaybı

| Kullanılabilir alan | Film | Kapsama |
| --- | ---: | ---: |
| Katalog toplamı | 79.751 | %100 |
| Doğrulanmış özet vektörü | 79.540 | %99,74 |
| Zenginleştirilmiş arama metni | 79.544 | %99,74 |
| TMDB anahtar kelimesi | 43.679 | %54,77 |
| İlk beş oyuncudan en az biri | 55.969 | %70,18 |
| Yönetmen | 57.629 | %72,26 |
| Yapımcı veya ortak yapımcı | 43.945 | %55,10 |
| Yapım şirketi | 70.932 | %88,94 |

Özet vektörlerinin TMDB kimlik sırası ve özet kataloğu mevcut önbellek kayıtlarına karşı doğrulanır. Kredi kayıtlarında oyuncu ve ekip kimlikleri kişi adı yerine TMDB kimliğiyle karşılaştırılır. Bir kişi farklı rollerde yer alabilir, roller ayrı kalır. Yapım şirketleri ayrı kimlik alanıdır. Koleksiyon bilgisi değerlendirmede hedef bulmak için kullanılır. Popülerlik, oy veya kullanıcı etkileşimi benzerlik puanına girmez.

## Kanallar, faydalar ve sınırlar

| Kanal | Uygulama ve fayda | Sınır ve tasarım kararı |
| --- | --- | --- |
| Anlamsal konu özeti | Hazır, normalize edilmiş özet vektörlerinde tam kosinüs araması. Farklı kelimelerle anlatılan benzer hikâyeleri yakalayabilir. | Uzun ya da genel özet yan temayı öne çıkarabilir. Kısa veya eksik özetin ifade gücü düşüktür. Havuzun kapsayıcı ana kaynağıdır. |
| Tür | TMDB türlerinde Jaccard örtüşmesi. Özet ve metin sıralarına yumuşak katkı verir. | Tür sayısı az ve sinyal geniş. Tür eşleşmesi tek başına binlerce alakasız filmi bağlayabilir. Varsayılan akışta sert filtre veya türle dolgu uygulanmaz. |
| TMDB anahtar kelimesi | Ortak kimliklerde ters katalog sıklığıyla ağırlıklı Jaccard. Seçilmiş ve özgül temaların katkısı görünür. | Kapsama %55 civarında. Meta veri yoksa bu kanal atlanır. Aynı etikete sahip iki filmin tonu farklı olabilir. |
| Zenginleştirilmiş metin | Özet, TMDB sloganı ve TMDB anahtar kelime adları üzerinde TF-IDF. Tek kelimeler ve yan yana gelen çiftler kullanılır. | Tam kelime eşleşmesi özel isimleri ve seri ifadelerini öne çıkarabilir. Kelime seçimi değiştiğinde anlamsal aramadan daha kırılgandır. Anlamsal kanalın tamamlayıcısıdır. |
| Oyuncu | İlk beş farklı TMDB kişi kimliği. Jenerik sırası ve katalogda seyrek görülen ortak kişiler daha fazla ağırlık taşır. | Aynı oyuncunun iki filmi konuca uzak olabilir. Konu adaylarına düşük katkı olarak sınırlandırılır. |
| Yönetmen | Yönetmen kimliği üzerinde ters sıklık ağırlıklı kosinüs. Filmografide üslup ve yaratıcı yakınlığı yakalayabilir. | Filmografiler kısa olabilir ve yönetmen tür değiştirebilir. Aynı kişinin oyuncu veya yapımcı olarak görünmesi yönetmen eşleşmesi yaratmaz. |
| Yapımcı | Açık yapımcı ve ortak yapımcı kredilerinde ayrı kişi benzerliği. Yapım ilişkilerini görünür kılar. | Popüler yapımcı geniş bir film yelpazesine yayılabilir. Yönetici yapımcı ve diğer görevler bu kanala dahil edilmez. Katkısı oyuncu ve yönetmenden de küçüktür. |
| Yapım şirketi | TMDB şirket kimliklerinde ters sıklık ağırlıklı kosinüs. Nadir ortak şirketler daha tanımlayıcıdır. | Büyük stüdyonun paylaşılması tematik benzerlik için zayıf kanıttır. En düşük katsayı bu kanaldadır. |

Karma yöntemde anlamsal özet, zengin metin ve anahtar kelime sıralarının katkısı `ağırlık / (20 + sıra)` ile toplanır. Tür katkısı yalnız özet ve zengin metnin kaynak içi sırasını etkiler. Oyuncu, yönetmen, yapımcı ve şirket desteği konu puanını toplamda en fazla %25 yükseltir. Referans filmin anahtar kelimesi eksik, anlamsal özeti hazırsa ilk ölçümlerde daha istikrarlı olan MPNet ve 0,25 tür katkısı kullanılır. Anlamsal vektörü eksik bir filmde zengin metin ve anahtar kelime kanalları kullanılabilir. Konu kanallarından hiçbir pozitif aday çıkmazsa mevcut kadro eşleşmeleri yedek havuz olabilir. Yalnızca türü olan filmler için varsayılan havuz boş dönebilir. Tür veya kadro kanalları tanı amacıyla ayrı çağrılabilir. Pozitif puanı olmayan içerikler sırf bütçeyi doldurmak için eklenmez. Eşit puanlar TMDB kimliğiyle kararlı biçimde sıralanır.

## Ölçüm düzeni

24 Aralık 2026 yayın kesimi kullanıldı. Geliştirmede 24 referans ve önceden seçilmiş 72 tematik hedef, ayrıca 100 koleksiyon sorgusu ve 234 seri hedefi vardı. Önceki kontroller bu turda geliştirme tarafına taşındı. Final değerlendirmesi yeni tematik referanslarda ve geliştirme koleksiyonlarıyla kesişmeyen bir koleksiyon grubunda yapıldı. Tematik hedefler elle etiketli ve sınırlı. Etiketlenmemiş bir film alakasız sayılmadı. Recall, referans başına bulunan hedef oranlarının ortalaması. Film başına aynı bütçeler ve yayın kesimi tüm yöntemlere uygulandı.

### Tek kaynak ve birleştirme sonuçları

Geliştirmede tek kaynak yöntemleri aynı katalogla ve 50 aday bütçesiyle ölçüldü. Sığ listeler olduğu gibi bırakıldı.

| Yöntem | Tematik Recall@50 | Seri Recall@50 | Tematik ortalama aday sayısı |
| --- | ---: | ---: | ---: |
| Önceki TMDB havuzu | %18,06 | %70,06 | 50,0 |
| Yalnız tür | %11,11 | %18,94 | 50,0 |
| Yalnız ham MPNet özeti | %13,89 | %58,40 | 50,0 |
| Yalnız TMDB anahtar kelimesi | %19,44 | %37,85 | 29,2 |
| Yalnız zenginleştirilmiş metin | %16,67 | %70,41 | 50,0 |
| Yalnız oyuncu | %0,00 | %52,20 | 26,3 |
| Yalnız yönetmen | %2,78 | %37,07 | 5,0 |
| Yalnız yapımcı | %0,00 | %41,28 | 15,5 |
| Yalnız yapım şirketi | %9,72 | %61,05 | 45,5 |

Oyuncu ve yapımcı tek başlarına tematik hedefleri bulamadı. Şirket bağlantısı seri filmlerinde işe yaradı, ama tematik hedeflerin çoğunu kaçırdı. Kadroyu bağımsız bir aday kaynağı olarak karma sıraya ekleyen ayar geliştirmede tematik %22,22 ve seri %82,68 verdi. Kadroyu zengin metinli konu havuzunda sınırlı destek olarak kullanmak tematik %26,39 ve seri %83,74 verdi. Aynı ayarda kadro desteği kapatıldığında tematik oran yine %26,39, seri oran %81,90 oldu. Yani kadro desteğinin burada ölçülen katkısı ağırlıkla seri tarafında.

Aynı zengin metinli ayarın yalnız özet kelimeleriyle çalıştırılması %19,44 tematik ve %82,04 seri Recall@50 verdi. Slogan ve TMDB anahtar kelime adları eklendiğinde bu oranlar %26,39 ve %83,74 oldu.

### Geliştirmede ağırlık ve model seçimi

| Ayar | Tematik Recall@50 | Seri Recall@50 |
| --- | ---: | ---: |
| MPNet, zengin metin ve sınırlı kadro, anahtar kelime ağırlığı 0,35 | %26,39 | %83,74 |
| Aynı ayar, daha güçlü tür katkısı (0,65) | %30,56 | %82,83 |
| Aynı ayar, daha güçlü anahtar kelime katkısı (0,65) | %33,33 | %82,15 |
| Merkezlenmiş MPNet, zengin metin, kadro ve anahtar kelime ağırlığı 0,65 | %30,56 | %82,04 |
| MPNet + MiniLM, zengin metin ve sınırlı kadro, anahtar kelime ağırlığı 0,35 | %30,56 | %85,58 |
| MPNet + MiniLM, zengin metin, kadro ve anahtar kelime ağırlığı 0,65 | **%36,11** | **%84,57** |

Son ayarı geliştirmede tematik Recall@50 en yüksek olduğu için final kontrolünden önce seçtim. Anlamsal kosinüsün %70’i MPNet, %30’u MiniLM’den geliyor. İki kayıtlı vektör matrisi film kimliğine göre doğrulanıyor. Daha güçlü anahtar kelime ayarı seri geliştirme sonucunda küçük bir düşüş karşılığında tematik hedefleri daha iyi yakaladı. İki model tek modele göre daha fazla indeks belleği ve kodlama işi gerektiriyor.

Varsayılan ağırlıklar özet 1,00, zengin metin 0,35, anahtar kelime 0,65. Tür çarpanının katsayısı 0,45. Kadro destek katsayıları oyuncu 0,12, yönetmen 0,18, yapımcı 0,08 ve şirket 0,05. Bunlar ayrı ölçeklerdeki katkılardır ve toplamları olasılık olarak yorumlanmaz.

### Ayrı değerlendirme

Tematik kontrol 12 yeni film ve 36 hedef, koleksiyon kontrolü 100 farklı koleksiyon ve 183 hedef içeriyordu. Önceki yöntem MPNet, tür katsayısı 0,25 ve TMDB anahtar kelime katsayısı 0,35 olan havuzdu.

| Ayrı kontrol | Ölçüm | Önceki TMDB havuzu | Seçilen TMDB havuzu |
| --- | --- | ---: | ---: |
| Tematik | Recall@10 | %11,11 | %13,89 |
| Tematik | Recall@50 | %16,67 | **%30,56** |
| Tematik | Recall@100 | %25,00 | %38,89 |
| Seri | Recall@10 | %53,89 | %69,19 |
| Seri | Recall@50 | %69,77 | **%77,75** |
| Seri | Recall@100 | %80,38 | %85,08 |

İlk 50 tematik adayda 5 yeni isabet kazanıldı ve isabet kaybı olmadı. *The Sixth Sense* için *The Others*, *Apollo 13* için *Hidden Figures*, *Into the Wild* için *Wild*, *The Lives of Others* için *Good Bye, Lenin!* ve *Barbara* havuza girdi. Seri kontrolünde ilk 50’de 15 yeni isabet ve 2 isabet kaybı var. Her sorguda 100 aday istendiğinde bellekteki indeksin tematik medyan süresi yaklaşık 25 ms’den 46 ms’ye çıktı. İlk kontrolün bütün referanslarında TMDB anahtar kelimesi vardı.

### Anahtar kelimesi olmayan filmler

Ek kontrolde TMDB anahtar kelimesi gerçekten bulunmayan 12 film ve 36 tematik hedef kullanıldı. Yeni karma yöntem bu grupta koşulsuz uygulanınca Recall@50 aynı kaldı, Recall@10 düştü. İlk 50’de *Ford v Ferrari* için *Days of Thunder* kazanılırken *Past Lives* için *Before Sunset* kaybedildi. Bu nedenle ürün politikası, bu koşulda anlamsal vektör hazırsa önceki MPNet sıralamasına dönüyor. Bu kontrol kararın ardından bir regresyon doğrulaması olarak tekrar çalıştırıldı.

| Anahtar kelimesi eksik grup | Recall@10 | Recall@50 | Recall@100 |
| --- | ---: | ---: | ---: |
| Önceki MPNet havuzu | %8,33 | %13,89 | %19,44 |
| Koşulsuz yeni karma havuz | %2,78 | %13,89 | %19,44 |
| Seçilen yedek yol | %8,33 | %13,89 | %19,44 |

Bu grup için ölçülen iyileşme sıfır. Yedek yol önceki isabetleri koruyor. Genel örneklem de küçük ve elle etiketlenmiş olduğundan, ölçülen artış bütün film kataloğuna genellenmemeli. Notebook’un *Interstellar* örneğinde *Space Chimps* gibi uzay temasını paylaşan fakat tonu farklı adaylar üst sıralara çıkabiliyor. Bu, aday havuzundan kullanıcıya gösterilecek kısa listeye geçerken ton ve uygunluk sıralaması yapılmasının somut bir gerekçesi.

## Kullanım

08 numaralı notebook, *Interstellar* için önceki ve seçilen havuzu, tek tek kaynakları ve ortak TMDB kimliklerini çalıştırılmış tablolarla gösterir. Yerel doğrulanmış katalogla programatik kullanım:

```python
from film_diary_recommendation.content_based.candidate_catalog import load_film_candidate_index

index = load_film_candidate_index()
pool = index.retrieve(157336, limit=50, exclude_tmdb_ids={286217})
```

Ürün kataloğu için `build_tmdb_candidate_index(tmdb_ids, data=...)` doğrudan yerel TMDB detay, kredi ve anahtar kelime yanıtlarını kullanır. Normalleştirilmiş semantik vektörleri `overview_vectors_by_id` ile veya özetleri kodlayan bir işlevi `encode_overviews` ile alabilir. Seçilen iki modelin hizalı vektörleri `combine_overview_vectors` ile birleştirilir. Bu birleşik temsili kullanırken `primary_overview_dimensions=768` MPNet yedek yolunu tanımlar. Özet vektörleri henüz hazırlanmamışsa mevcut zengin metin, anahtar kelime ve kadro verisiyle arama çalışabilir. İndeks katalog başına bir kez yüklenip tekrar kullanılır. TMDB yanıtlarının edinilmesi ve kullanıcıya sunulan liste bu aşamanın dışında kalan ürün entegrasyonlarıdır.

Repo kökünde yeniden ölçüm:

```powershell
$env:PYTHONPATH = 'src'
$env:PYTHONIOENCODING = 'utf-8'
$env:OPENBLAS_NUM_THREADS = '1'
./.venv/Scripts/python.exe tools/evaluate_film_candidates.py --study development --model all-mpnet-base-v2 --collections 100
./.venv/Scripts/python.exe tools/evaluate_film_candidates.py --study check --model mpnet-minilm --reference-model all-mpnet-base-v2 --collections 100 --variant production_policy
./.venv/Scripts/python.exe tools/evaluate_film_candidates.py --study no-keywords --model mpnet-minilm --reference-model all-mpnet-base-v2 --variant text_strong_keywords --variant production_policy
```
