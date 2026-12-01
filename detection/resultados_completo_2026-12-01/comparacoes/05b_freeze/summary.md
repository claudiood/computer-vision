# Comparação — 05b_freeze

Métrica de seleção: **mAP50_95** (validação). Δ ref = diferença contra a referência, fold a fold. Veredito: **melhor**/**pior** = diferença maior que a margem de adoção (0,015); **empate** = menor que a margem (ruído).

## 05b_freeze

Referência: `sem freeze (E1-E5)`.

| variante | folds | mAP50_95 | ± | Δ ref | veredito | Δ por fold | mAP50 | F1 | F1 buraco | F1 rachadura | F1 remendo | treino (min) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sem freeze (E1-E5) | 0 | 0.1761 | nan | +0.0000 | referência |  | 0.355 | 0.382 | 0.485 | 0.232 | 0.429 | 4.0 |
| freeze10 | 0 | 0.1449 | nan | -0.0312 | pior | f0: -0.031 | 0.299 | 0.359 | 0.443 | 0.294 | 0.341 | 3.0 |
| freeze20 | 0 | 0.0781 | nan | -0.0980 | pior | f0: -0.098 | 0.169 | 0.217 | 0.304 | 0.217 | 0.130 | 2.5 |

Maior valor: **sem freeze (E1-E5)** (mAP50_95 = 0.1761, Δ = +0.0000, veredito: referência). Os próximos experimentos só adotam uma variante nova se ela superar a configuração vigente por mais que a margem; num empate, fica a vigente.

