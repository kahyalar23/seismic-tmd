# Gerçek deprem kayıtları / Real ground-motion records

Bu klasöre ivme kayıtlarını koyun. TBDY 2018 (§2.5.1) zaman tanım alanında analiz için
**en az 11 kayıt** ister (farklı istasyonlar / depremler).

## Nereden indirilir?

| Kaynak | İçerik | Biçim |
|---|---|---|
| **AFAD TADAS** — https://tadas.afad.gov.tr | Türkiye'nin resmî ivme veri tabanı (6 Şubat 2023 dahil) | ASCII |
| **ESM** — https://esm-db.eu | AFAD (TK ağı) kayıtları elle işlenmiş halde | ASCII (`SAMPLING_INTERVAL_S`, `UNITS`) |
| **PEER NGA-West2** — https://ngawest2.berkeley.edu | Dünya kayıtları | `.AT2` |

Hepsi ücretsizdir; indirme için üyelik/giriş istenebilir.

## Kayıt seçerken

* Binanın bulunduğu yere benzer **zemin sınıfı** (ör. ZC için Vs30 ≈ 360–760 m/s)
* **Fay mesafesi** ve **büyüklük** tasarım depremine yakın (ör. Mw 6.5–7.8, R < 50 km)
* Aynı istasyondan yalnızca bir yatay bileşen ya da her iki yatay bileşen ayrı kayıt olarak

## Kontrol

```bash
seismic-tmd inspect records/*.asc
```

dt, süre, PGA ve spektral değerleri gösterir. PGA birkaç g çıkıyorsa birim yanlış okunmuştur:
`--unit cm/s2` ile tekrar deneyin. Üç sütunlu eski AFAD dosyalarında bileşeni seçin: `--component EW`.
