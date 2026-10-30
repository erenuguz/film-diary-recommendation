# Sonuçların kaynağı

`historical/` önceki deneyin rapor ve notebook çıktılarından aktarılmış sayısal arşivdir.
Bu sonuçlar yeniden eğitim yapılmış gibi sunulmaz. Kaynaklar `historical/kaynaklar.json` içindedir.

`runs/` notebook'ların çalıştırılmasıyla oluşur. Her çalıştırma ayrı klasördedir.
Yeni ölçümler arşiv dosyalarının üzerine yazılmaz. Sonuç CSV/JSON dosyaları inceleme
sonrası commit edilebilir. Ham veriler ve model parametreleri Git'e eklenmez.
