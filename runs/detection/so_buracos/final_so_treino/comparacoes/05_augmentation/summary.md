# Comparação — 05_augmentation

Métrica de seleção: **mAP50_95** (validação). Δ ref = diferença contra a referência, fold a fold. Veredito: **melhor**/**pior** = diferença maior que a margem de adoção (0,015); **empate** = menor que a margem (ruído).

## 05_augmentation

Referência: `padrão (E1-E4)`.

| variante | folds | mAP50_95 | ± | Δ ref | veredito | Δ por fold | mAP50 | F1 | F1 buraco | treino (min) |
|---|---|---|---|---|---|---|---|---|---|---|
| padrão (E1-E4) | 0 | 0.2355 | nan | +0.0000 | referência |  | 0.458 | 0.484 | 0.484 | 3.6 |
| close_mosaic_20 | 0 | 0.2355 | nan | +0.0000 | empate | f0: +0.000 | 0.458 | 0.484 | 0.484 | 3.4 |
| mixup | 0 | 0.2218 | nan | -0.0137 | empate | f0: -0.014 | 0.470 | 0.500 | 0.500 | 4.3 |
| luz_forte | 0 | 0.2173 | nan | -0.0182 | pior | f0: -0.018 | 0.473 | 0.515 | 0.515 | 5.2 |
| geometria | 0 | 0.2162 | nan | -0.0192 | pior | f0: -0.019 | 0.447 | 0.532 | 0.532 | 4.1 |

Maior valor: **padrão (E1-E4)** (mAP50_95 = 0.2355, Δ = +0.0000, veredito: referência). Os próximos experimentos só adotam uma variante nova se ela superar a configuração vigente por mais que a margem; num empate, fica a vigente.

