# Comparação — 02_models

Métrica de seleção: **mAP50_95** (validação). Δ ref = diferença contra a referência, fold a fold. Veredito: **melhor**/**pior** = diferença maior que a margem de adoção (0,015); **empate** = menor que a margem (ruído).

## 02_models

Referência: `n (E1)`.

| variante | folds | mAP50_95 | ± | Δ ref | veredito | Δ por fold | mAP50 | F1 | F1 buraco | F1 rachadura | F1 remendo | treino (min) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| n (E1) | 0 | 0.1761 | nan | +0.0000 | referência |  | 0.355 | 0.382 | 0.485 | 0.232 | 0.429 | 4.0 |
| s | 0 | 0.1410 | nan | -0.0351 | pior | f0: -0.035 | 0.314 | 0.401 | 0.522 | 0.296 | 0.385 | 6.1 |
| m | 0 | 0.1305 | nan | -0.0456 | pior | f0: -0.046 | 0.283 | 0.371 | 0.485 | 0.276 | 0.352 | 8.7 |

Maior valor: **n (E1)** (mAP50_95 = 0.1761, Δ = +0.0000, veredito: referência). Os próximos experimentos só adotam uma variante nova se ela superar a configuração vigente por mais que a margem; num empate, fica a vigente.

