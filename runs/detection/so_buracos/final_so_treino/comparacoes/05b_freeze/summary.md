# Comparação — 05b_freeze

Métrica de seleção: **mAP50_95** (validação). Δ ref = diferença contra a referência, fold a fold. Veredito: **melhor**/**pior** = diferença maior que a margem de adoção (0,015); **empate** = menor que a margem (ruído).

## 05b_freeze

Referência: `sem freeze (E1-E5)`.

| variante | folds | mAP50_95 | ± | Δ ref | veredito | Δ por fold | mAP50 | F1 | F1 buraco | treino (min) |
|---|---|---|---|---|---|---|---|---|---|---|
| sem freeze (E1-E5) | 0 | 0.2355 | nan | +0.0000 | referência |  | 0.458 | 0.484 | 0.484 | 3.6 |
| freeze10 | 0 | 0.2071 | nan | -0.0284 | pior | f0: -0.028 | 0.454 | 0.514 | 0.514 | 2.7 |
| freeze20 | 0 | 0.1271 | nan | -0.1084 | pior | f0: -0.108 | 0.262 | 0.322 | 0.322 | 2.7 |

Maior valor: **sem freeze (E1-E5)** (mAP50_95 = 0.2355, Δ = +0.0000, veredito: referência). Os próximos experimentos só adotam uma variante nova se ela superar a configuração vigente por mais que a margem; num empate, fica a vigente.

