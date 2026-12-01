# Comparação — 02_models

Métrica de seleção: **mAP50_95** (validação). Δ ref = diferença contra a referência, fold a fold. Veredito: **melhor**/**pior** = diferença maior que a margem de adoção (0,015); **empate** = menor que a margem (ruído).

## 02_models

Referência: `n (E1)`.

| variante | folds | mAP50_95 | ± | Δ ref | veredito | Δ por fold | mAP50 | F1 | F1 buraco | treino (min) |
|---|---|---|---|---|---|---|---|---|---|---|
| n (E1) | 0 | 0.2355 | nan | +0.0000 | referência |  | 0.458 | 0.484 | 0.484 | 3.6 |
| s | 0 | 0.1888 | nan | -0.0467 | pior | f0: -0.047 | 0.423 | 0.475 | 0.475 | 3.2 |
| m | 0 | 0.1312 | nan | -0.1043 | pior | f0: -0.104 | 0.324 | 0.372 | 0.372 | 6.8 |

Maior valor: **n (E1)** (mAP50_95 = 0.2355, Δ = +0.0000, veredito: referência). Os próximos experimentos só adotam uma variante nova se ela superar a configuração vigente por mais que a margem; num empate, fica a vigente.

