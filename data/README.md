# Veri

Bu klasördeki görüntüler repoya eklenmez (`.gitignore`).

- `raw/` indirilen veri setleri (DeepFashion, Fashionpedia, Kaggle Fashion Product Images)
- `processed/` segmentasyon ve ışık düzeltmesi uygulanmış görüntüler
- `test_conditions/` kendi çektiğimiz fotoğraflar

## test_conditions adlandırma kuralı

`<kiyafet_id>_<isik>_<arkaplan>.jpg`

- isik: `gunisigi`, `sari`, `floresan`, `los`
- arkaplan: `duz`, `desenli`, `karisik`

Örnek: `k012_sari_desenli.jpg`
