# Detecção de danos em pavimento com YOLO

Trabalho de Visão Computacional (UFPel). Detector de três classes de dano em fotos de pavimento tiradas com celular: **rachadura**, **remendo** e **buraco**, com Ultralytics YOLO (YOLO26 e YOLO11).

## Estrutura

```
dataset/
  class/                  dados da classificação (train/, val/, test/)
  detection/              173 fotos (images/) e anotações YOLO de 3 classes (labels/)
  detection_buracos/      cópia das anotações só com buracos (classe 0)
scripts/
  classification/         scripts da classificação
  detection/              pipeline de detecção: configs/, pavedet/, scripts/, splits/, tests/ e roteiro
runs/
  class/                  resultados da classificação
  detection/
    rodada1_anotacao_original/
    rodada2_anotacao_revisada/
    so_buracos/
      final_so_treino/
      final_treino_validacao/
```

O roteiro completo do pipeline está em [`scripts/detection/TRAINING_ROADMAP.md`](scripts/detection/TRAINING_ROADMAP.md). A divisão das imagens de cada rodada fica em `scripts/detection/splits/`: `pavement_v2.csv` (rodada 1) e `pavement_v3.csv` (rodada 2 e só buracos).

## Experimentos e resultados

| Experimento | Pasta em `runs/detection/` | Teste: mAP50 | Teste: mAP50-95 |
|---|---|---|---|
| Rodada 1: anotação original | `rodada1_anotacao_original/` | 0,233 ± 0,051 | 0,088 ± 0,016 |
| Rodada 2: anotação revisada | `rodada2_anotacao_revisada/` | 0,303 ± 0,023 | 0,144 ± 0,018 |
| Só buracos (modelo final só no treino, 1 semente) | `so_buracos/final_so_treino/` | 0,387 | 0,213 |
| Só buracos (modelo final em treino + validação, 3 sementes) | `so_buracos/final_treino_validacao/` | 0,464 ± 0,033 | 0,226 ± 0,004 |

No modelo de 3 classes da rodada 2, buraco teve mAP50 de 0,502 no teste; o modelo só de buracos não o superou.

Principais conclusões:

- Revisar a anotação acompanhou a maior melhora do trabalho. Na rodada 2, nenhuma mudança de modelo, resolução, CLAHE, aumento de dados ou hiperparâmetros (Optuna) superou a configuração inicial (YOLO26n, 960 px) além da margem de ruído.
- O modelo quase não confunde as classes; o erro principal é deixar de detectar danos. Há forte sobreajuste (mAP50 ≈ 0,90 nas fotos de treino contra ≈ 0,30 no teste).
- O desempenho é limitado pela quantidade e pela consistência dos rótulos, e não pela escolha do modelo ou pelo número de classes.

## Divisão dos dados

15% das imagens (25) formam um teste fixo, usado uma única vez no fim. O restante é dividido em folds estratificados por classe e por anotador (5 folds na rodada 1, 3 na rodada 2). As decisões são tomadas na validação do fold 0; a validação cruzada com todos os folds é feita só no fim.

## Como rodar o pipeline

```bash
cd scripts/detection
pip install -r requirements.txt
python scripts/02_prepare_dataset.py                                   # usa splits/pavement_v3.csv
python scripts/02_prepare_dataset.py --preprocess clahe --clahe-clip 1.0
python scripts/02_prepare_dataset.py --preprocess clahe --clahe-clip 2.0
python scripts/run_experiment.py 01_baseline                           # E1 yolo26n × yolo11n (960)
python scripts/run_experiment.py 02_models                             # E2 tamanhos s e m
python scripts/run_experiment.py 03_imgsz                              # E3 resolução maior
python scripts/run_experiment.py 04_clahe                              # E4 CLAHE 1.0 / 2.0
python scripts/run_experiment.py 05_augmentation                       # E5 aumento de dados
python scripts/run_experiment.py 05b_freeze                            # E5b congelar camadas
python scripts/tune_optuna.py && python scripts/run_experiment.py 06b_optuna_best   # E6 Optuna
python scripts/run_experiment.py 07_cv && python scripts/cv_report.py  # E7 validação cruzada
python scripts/run_experiment.py 08b_final_trainval                    # E8 modelo final (treino + validação, 3 sementes)
python scripts/final_test.py --experiment 08b_final_trainval --confirm --conf cv   # teste (uma vez)
python scripts/export_report.py                                        # junta os resultados numa pasta
```

Os configs estão na versão usada no experimento só de buracos; em relação à rodada 2, a etapa E3 testa só 1280 px e há a etapa E5b. Uma mudança só é adotada se o mAP50-95 no fold 0 subir mais de 0,015 (`scripts/compare.py` mostra o veredito). O experimento só de buracos usa o mesmo pipeline com `configs/dataset_buracos.yaml` e `PAVEDET_WORKDIR=runs_buracos` (seção 12 do roteiro). Detalhes, justificativas e comandos úteis estão no [roteiro](scripts/detection/TRAINING_ROADMAP.md).

## Grupo

Andressa Blaskoski Von Ahnt, Cláudio de Oliveira Duarte, Edmar Jacinto Domingos Francisco, Eduarda Fernandes Gonçalves e Pâmela Braga dos Santos.
