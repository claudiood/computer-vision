# Comparação — 06b_optuna_best

Métrica de seleção: **mAP50_95** (validação). Δ ref = diferença contra a referência, fold a fold. Veredito: **melhor**/**pior** = diferença maior que a margem de adoção (0,015); **empate** = menor que a margem (ruído).

## 06b_optuna_best

Referência: `vigente (E1-E5b)`.

| variante | folds | mAP50_95 | ± | Δ ref | veredito | Δ por fold | mAP50 | F1 | F1 buraco | F1 rachadura | F1 remendo | treino (min) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| vigente (E1-E5b) | 0 | 0.1761 | nan | +0.0000 | referência |  | 0.355 | 0.382 | 0.485 | 0.232 | 0.429 | 4.0 |
| best_trial | 0 | 0.1360 | nan | -0.0401 | pior | f0: -0.040 | 0.318 | 0.381 | 0.450 | 0.268 | 0.424 | 2.7 |

Maior valor: **vigente (E1-E5b)** (mAP50_95 = 0.1761, Δ = +0.0000, veredito: referência). Os próximos experimentos só adotam uma variante nova se ela superar a configuração vigente por mais que a margem; num empate, fica a vigente.

