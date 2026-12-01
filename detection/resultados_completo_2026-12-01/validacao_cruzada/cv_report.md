# Validação cruzada — 3 folds

Configuração: `01_baseline/yolo26n` (modelo yolo26n.pt, imgsz 960, dataset pavement_v3, oversample None).

| fold | mAP50_95 | mAP50 | P | R | F1 | F1_op | best_conf | melhor época |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.176 | 0.355 | 0.555 | 0.292 | 0.382 | 0.363 | 0.285 | 96 |
| 1 | 0.122 | 0.272 | 0.384 | 0.295 | 0.330 | 0.287 | 0.202 | 38 |
| 2 | 0.225 | 0.444 | 0.587 | 0.431 | 0.493 | 0.450 | 0.196 | 123 |
| **média ± desvio** | **0.174 ± 0.052** | **0.357 ± 0.086** | **0.509 ± 0.109** | **0.339 ± 0.080** | **0.402 ± 0.083** | **0.366 ± 0.082** | **0.228 ± 0.050** | |

## Por classe (média ± desvio entre folds)

| métrica | média | desvio |
|---|---|---|
| F1__buraco | 0.517 | 0.074 |
| F1__rachadura | 0.263 | 0.081 |
| F1__remendo | 0.426 | 0.099 |
| mAP50_95__buraco | 0.251 | 0.055 |
| mAP50_95__rachadura | 0.077 | 0.039 |
| mAP50_95__remendo | 0.195 | 0.066 |
| mAP50__buraco | 0.528 | 0.070 |
| mAP50__rachadura | 0.190 | 0.079 |
| mAP50__remendo | 0.353 | 0.121 |

## Overfitting: treino × validação (best.pt de cada fold)

| fold | mAP50 treino | mAP50 validação | diferença | mAP50-95 treino | mAP50-95 validação | diferença |
|---|---|---|---|---|---|---|
| 0 | 0.964 | 0.355 | +0.609 | 0.690 | 0.176 | +0.514 |
| 1 | 0.738 | 0.272 | +0.466 | 0.431 | 0.122 | +0.309 |
| 2 | 0.984 | 0.444 | +0.540 | 0.772 | 0.225 | +0.547 |

Diferença média de mAP50: **+0.538**. Quanto maior, mais o modelo decorou o treino (vai bem no que já viu e pior no que não viu).

Mediana da melhor época: **96** (referência de quantas épocas a configuração precisa).
Limiar de confiança que maximiza o F1 (mediana): **0.2022022022022022** (use no teste com `final_test.py --conf cv`).

Observação: o fold 0 foi usado em todas as decisões (modelo, tamanho, resolução, CLAHE, aumento e Optuna); os folds 1 e 2 não participaram de nenhuma escolha. Se a média dos folds 1 e 2 ficar bem abaixo do fold 0, as escolhas se ajustaram demais ao fold 0.
