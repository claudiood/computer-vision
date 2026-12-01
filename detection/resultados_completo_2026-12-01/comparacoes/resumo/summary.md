# Comparação — resumo

Métrica de seleção: **mAP50_95** (validação). Δ ref = diferença contra a referência, fold a fold. Veredito: **melhor**/**pior** = diferença maior que a margem de adoção (0,015); **empate** = menor que a margem (ruído).

## 01_baseline

Referência: `yolo11n`.

| variante | folds | mAP50_95 | ± | Δ ref | veredito | Δ por fold | mAP50 | F1 | F1 buraco | F1 rachadura | F1 remendo | treino (min) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| yolo26n | 0 | 0.1761 | nan | +0.0324 | melhor | f0: +0.032 | 0.355 | 0.382 | 0.485 | 0.232 | 0.429 | 4.0 |
| yolo11n | 0 | 0.1437 | nan | +0.0000 | referência |  | 0.310 | 0.367 | 0.483 | 0.297 | 0.321 | 3.8 |

Maior valor: **yolo26n** (mAP50_95 = 0.1761, Δ = +0.0324, veredito: melhor). Os próximos experimentos só adotam uma variante nova se ela superar a configuração vigente por mais que a margem; num empate, fica a vigente.

## 02_models

Referência: `n (E1)`.

| variante | folds | mAP50_95 | ± | Δ ref | veredito | Δ por fold | mAP50 | F1 | F1 buraco | F1 rachadura | F1 remendo | treino (min) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| n (E1) | 0 | 0.1761 | nan | +0.0000 | referência |  | 0.355 | 0.382 | 0.485 | 0.232 | 0.429 | 4.0 |
| s | 0 | 0.1410 | nan | -0.0351 | pior | f0: -0.035 | 0.314 | 0.401 | 0.522 | 0.296 | 0.385 | 6.1 |
| m | 0 | 0.1305 | nan | -0.0456 | pior | f0: -0.046 | 0.283 | 0.371 | 0.485 | 0.276 | 0.352 | 8.7 |

Maior valor: **n (E1)** (mAP50_95 = 0.1761, Δ = +0.0000, veredito: referência). Os próximos experimentos só adotam uma variante nova se ela superar a configuração vigente por mais que a margem; num empate, fica a vigente.

## 03_imgsz

Referência: `imgsz 960 (E1/E2)`.

| variante | folds | mAP50_95 | ± | Δ ref | veredito | Δ por fold | mAP50 | F1 | F1 buraco | F1 rachadura | F1 remendo | treino (min) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| imgsz 960 (E1/E2) | 0 | 0.1761 | nan | +0.0000 | referência |  | 0.355 | 0.382 | 0.485 | 0.232 | 0.429 | 4.0 |
| imgsz_1280 | 0 | 0.1394 | nan | -0.0367 | pior | f0: -0.037 | 0.281 | 0.328 | 0.458 | 0.115 | 0.410 | 3.8 |

Maior valor: **imgsz 960 (E1/E2)** (mAP50_95 = 0.1761, Δ = +0.0000, veredito: referência). Os próximos experimentos só adotam uma variante nova se ela superar a configuração vigente por mais que a margem; num empate, fica a vigente.

## 04_clahe

Referência: `sem CLAHE (E1-E3)`.

| variante | folds | mAP50_95 | ± | Δ ref | veredito | Δ por fold | mAP50 | F1 | F1 buraco | F1 rachadura | F1 remendo | treino (min) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sem CLAHE (E1-E3) | 0 | 0.1761 | nan | +0.0000 | referência |  | 0.355 | 0.382 | 0.485 | 0.232 | 0.429 | 4.0 |
| clahe2 | 0 | 0.1535 | nan | -0.0225 | pior | f0: -0.023 | 0.308 | 0.359 | 0.531 | 0.282 | 0.264 | 3.8 |
| clahe1 | 0 | 0.1532 | nan | -0.0228 | pior | f0: -0.023 | 0.317 | 0.359 | 0.536 | 0.231 | 0.310 | 3.6 |

Maior valor: **sem CLAHE (E1-E3)** (mAP50_95 = 0.1761, Δ = +0.0000, veredito: referência). Os próximos experimentos só adotam uma variante nova se ela superar a configuração vigente por mais que a margem; num empate, fica a vigente.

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

## 05b_freeze

Referência: `sem freeze (E1-E5)`.

| variante | folds | mAP50_95 | ± | Δ ref | veredito | Δ por fold | mAP50 | F1 | F1 buraco | F1 rachadura | F1 remendo | treino (min) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sem freeze (E1-E5) | 0 | 0.1761 | nan | +0.0000 | referência |  | 0.355 | 0.382 | 0.485 | 0.232 | 0.429 | 4.0 |
| freeze10 | 0 | 0.1449 | nan | -0.0312 | pior | f0: -0.031 | 0.299 | 0.359 | 0.443 | 0.294 | 0.341 | 3.0 |
| freeze20 | 0 | 0.0781 | nan | -0.0980 | pior | f0: -0.098 | 0.169 | 0.217 | 0.304 | 0.217 | 0.130 | 2.5 |

Maior valor: **sem freeze (E1-E5)** (mAP50_95 = 0.1761, Δ = +0.0000, veredito: referência). Os próximos experimentos só adotam uma variante nova se ela superar a configuração vigente por mais que a margem; num empate, fica a vigente.

## 06b_optuna_best

Referência: `vigente (E1-E5b)`.

| variante | folds | mAP50_95 | ± | Δ ref | veredito | Δ por fold | mAP50 | F1 | F1 buraco | F1 rachadura | F1 remendo | treino (min) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| vigente (E1-E5b) | 0 | 0.1761 | nan | +0.0000 | referência |  | 0.355 | 0.382 | 0.485 | 0.232 | 0.429 | 4.0 |
| best_trial | 0 | 0.1360 | nan | -0.0401 | pior | f0: -0.040 | 0.318 | 0.381 | 0.450 | 0.268 | 0.424 | 2.7 |

Maior valor: **vigente (E1-E5b)** (mAP50_95 = 0.1761, Δ = +0.0000, veredito: referência). Os próximos experimentos só adotam uma variante nova se ela superar a configuração vigente por mais que a margem; num empate, fica a vigente.

