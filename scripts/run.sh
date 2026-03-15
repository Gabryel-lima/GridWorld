#!/usr/bin/env bash
# Script para executar treino padrão do GridWorld
# Por padrão, limpa execuções anteriores antes de iniciar

echo "======================================"
echo "GridWorld - Treino Padrão"
echo "======================================"
echo ""

# Verificar se ambiente virtual está ativo
if [ -z "$VIRTUAL_ENV" ]; then
    echo "⚠️  Ambiente virtual não está ativo."
    echo "   Ativando .venv..."
    if [ -f ".venv/bin/activate" ]; then
        source .venv/bin/activate
    else
        echo "❌ ERRO: Ambiente virtual não encontrado."
        echo "   Execute primeiro: bash scripts/setup.sh"
        exit 1
    fi
fi

echo "🚀 Iniciando treino..."
echo ""

# Executar treino com flags padrão otimizadas
# Nota: Por padrão, execuções anteriores são limpas automaticamente
# Use --no-cleanup para preservar execuções anteriores
python -m src.train \
    --env MiniGrid-Empty-5x5-v0 \
    --updates 50 \
    --rollout_len 20 \
    --logdir runs/exp

echo ""
echo "✅ Treino concluído!"
echo ""
echo "Para visualizar os resultados:"
echo "  - TensorBoard: bash scripts/tensorboard.sh"
echo "  - Vídeos: runs/exp/videos/"
echo ""
