# Agente de Exploração Intrínseca (MiniGrid)

Projeto de referência para treinar um agente que explora sem mapa usando recompensa intrínseca igual ao erro de predição de um forward model.

## Visão Geral

- **Ambiente**: MiniGrid (via `minigrid` + `gymnasium`)
- **Observação**: visão parcial (imagem do MiniGrid)
- **Encoder**: CNN → latent
- **Forward model**: prediz latent_{t+1} a partir de (latent_t, action)
- **Recompensa intrínseca**: erro de predição (MSE) entre latent_{t+1} e predição
- **Agente**: A2C simples implementado do zero

## Requisitos

- Python 3.9+
- Dependências fixadas em `requirements.txt`

## Instalação

### Opção 1: Script automático (recomendado)

```bash
bash scripts/setup.sh
```

### Opção 2: Manual

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip "setuptools<81" wheel
pip install -r requirements.txt
```

## Como Usar

### Treino Básico

```bash
# Ativar ambiente virtual (se não estiver ativo)
source .venv/bin/activate

# Treino rápido (defaults otimizados: 50 updates, gera logs + vídeos)
python -m src.train

# Treino padrão
python -m src.train --env MiniGrid-Empty-5x5-v0

# Treino longo
python -m src.train --updates 200 --rollout_len 50
```

**Nota**: Por padrão, execuções anteriores são limpas (checkpoints, logs, vídeos). Para preservar execuções anteriores, use `--no-cleanup`.

### Scripts Prontos

```bash
# Treino completo com todos defaults
bash scripts/run.sh

# TensorBoard
bash scripts/tensorboard.sh
```

### Monitoramento e Visualização

- **TensorBoard**: `bash scripts/tensorboard.sh` (depois acesse http://localhost:6006)
- **Vídeos**: Gravados automaticamente em `runs/exp/videos/` (GIF + MP4 por padrão)
- **Logs no Terminal**: Cada atualização imprime: `[update N] loss=... fm=... steps=... speed=... mean_intrinsic=... unique_pos=...`

### Configurações Avançadas

```bash
# Desabilitar vídeos (mais rápido)
python -m src.train --record_video=False

# Manter execuções anteriores
python -m src.train --no-cleanup

# Aumentar resolução dos vídeos
python -m src.train --video_tile_size 96

# Usar Weights & Biases (offline por padrão)
python -m src.train --use_wandb --wandb_project meu-projeto
```

### Avaliação

```bash
# Avaliar checkpoint e gerar vídeo
python -m src.evaluate --checkpoint checkpoint_40.pt --save_video

# Com resolução maior
python -m src.evaluate --checkpoint checkpoint_40.pt --save_video --video_tile_size 96
```

## Saídas Geradas

Após o treino, em `runs/exp/` (ou outro `--logdir`):
- `events.out.tfevents.*` — logs TensorBoard
- `videos/run_full.gif` — animação completa
- `videos/run_full.mp4` — vídeo completo

Checkpoints:
- `checkpoint_0.pt`, `checkpoint_10.pt`, etc. — salvos a cada `--save_interval` (padrão: 10)

## Parâmetros Principais

| Parâmetro | Padrão | Descrição |
|-----------|---------|-------------|
| `--env` | `MiniGrid-Empty-5x5-v0` | Ambiente MiniGrid |
| `--updates` | `50` | Número de atualizações |
| `--rollout_len` | `20` | Passos por rollout |
| `--lr` | `1e-4` | Taxa de aprendizado |
| `--logdir` | `runs/exp` | Diretório de logs |
| `--record_video` | `True` | Gravar vídeos |
| `--save_mp4` | `True` | Salvar MP4 |
| `--video_tile_size` | `64` | Tamanho de tile (maior = maior resolução) |
| `--no-cleanup` | `False` | Preservar execuções anteriores |

## Estrutura do Projeto

```
.
├── src/
│   ├── train.py           # Script principal de treino
│   ├── evaluate.py        # Avaliação de checkpoints
│   ├── agents/
│   │   └── a2c_agent.py  # Agente A2C (actor-critic)
│   ├── models/
│   │   ├── encoder.py    # CNN encoder
│   │   └── forward_model.py # Forward model para recompensa intrínseca
│   └── utils/
│       ├── logging.py    # TensorBoard logger
│       └── visualization.py # Heatmaps, GIF/MP4
├── scripts/
│   ├── setup.sh          # Instalação automática
│   ├── run.sh            # Treino com configurações padrão
│   └── tensorboard.sh    # Lançar TensorBoard
├── requirements.txt  # Dependências com versões fixadas
└── README.md
```

## Arquitetura e Detalhes

Consulte `src/` para código comentado com detalhes de implementação.

## Troubleshooting

### Avisos NNPACK

Avisos do tipo `Could not initialize NNPACK` são suprimidos automaticamente. Para habilitar stderr completo (debug), use:
```bash
DEBUG_STDERR=1 python -m src.train
```

### Ambiente Virtual

Se o ambiente virtual não estiver ativo:
```bash
source .venv/bin/activate
```

### TensorBoard / pkg_resources no Python 3.12

Se `bash scripts/tensorboard.sh` falhar com erro envolvendo `pkg_resources`, o ambiente provavelmente está com uma versão antiga do `setuptools`. Corrija com:

```bash
python -m pip install --upgrade "setuptools<81"
```

O script `scripts/tensorboard.sh` usa automaticamente o Python de `.venv` quando ele existir.

### Versões de Python

O projeto foi testado com Python 3.9+. Versões mais antigas podem causar problemas de compatibilidade.
