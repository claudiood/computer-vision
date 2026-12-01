# Comparação — 06b_optuna_best

Métrica de seleção: **mAP50_95** (validação). Δ ref = diferença contra a referência, fold a fold. Veredito: **melhor**/**pior** = diferença maior que a margem de adoção (0,015); **empate** = menor que a margem (ruído).

## 06b_optuna_best

Referência: `vigente (E1-E5b)`.

| variante | folds | mAP50_95 | ± | Δ ref | veredito | Δ por fold | mAP50 | F1 | F1 buraco | treino (min) |
|---|---|---|---|---|---|---|---|---|---|---|
| best_trial | 0 | 0.2532 | nan | +0.0178 | melhor | f0: +0.018 | 0.474 | 0.527 | 0.527 | 3.5 |
| vigente (E1-E5b) | 0 | 0.2355 | nan | +0.0000 | referência |  | 0.458 | 0.484 | 0.484 | 3.6 |

Maior valor: **best_trial** (mAP50_95 = 0.2532, Δ = +0.0178, veredito: melhor). Os próximos experimentos só adotam uma variante nova se ela superar a configuração vigente por mais que a margem; num empate, fica a vigente.

