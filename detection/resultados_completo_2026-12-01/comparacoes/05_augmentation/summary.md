# Comparação — 05_augmentation

Métrica de seleção: **mAP50_95** (validação). Δ ref = diferença contra a referência, fold a fold. Veredito: **melhor**/**pior** = diferença maior que a margem de adoção (0,015); **empate** = menor que a margem (ruído).

## 05_augmentation

Referência: `padrão (E1-E4)`.

| variante | folds | mAP50_95 | ± | Δ ref | veredito | Δ por fold | mAP50 | F1 | F1 buraco | F1 rachadura | F1 remendo | treino (min) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| luz_forte | 0 | 0.1805 | nan | +0.0044 | empate | f0: +0.004 | 0.347 | 0.413 | 0.497 | 0.283 | 0.458 | 5.5 |
| padrão (E1-E4) | 0 | 0.1761 | nan | +0.0000 | referência |  | 0.355 | 0.382 | 0.485 | 0.232 | 0.429 | 4.0 |
| close_mosaic_20 | 0 | 0.1761 | nan | +0.0000 | empate | f0: +0.000 | 0.355 | 0.382 | 0.485 | 0.232 | 0.429 | 4.3 |
| mixup | 0 | 0.1681 | nan | -0.0079 | empate | f0: -0.008 | 0.351 | 0.435 | 0.513 | 0.284 | 0.508 | 4.7 |
| geometria | 0 | 0.1333 | nan | -0.0427 | pior | f0: -0.043 | 0.304 | 0.350 | 0.467 | 0.268 | 0.316 | 2.5 |

Maior valor: **luz_forte** (mAP50_95 = 0.1805, Δ = +0.0044, veredito: empate). Os próximos experimentos só adotam uma variante nova se ela superar a configuração vigente por mais que a margem; num empate, fica a vigente.

