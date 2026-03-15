#!/usr/bin/env bash
# Script de instalação do projeto GridWorld
# Cria ambiente virtual e instala dependências com versões fixadas

set -e  # Interrompe em caso de erro

echo "======================================"
echo "GridWorld - Script de Instalação"
echo "======================================"
echo ""

# Verificar se Python 3 está disponível
if ! command -v python3 &> /dev/null; then
    echo "❌ ERRO: python3 não encontrado. Por favor, instale Python 3.9+."
    exit 1
fi

# Descobrir versão do Python
PYTHON_VERSION=$(python3 --version 2>&1 | awk '{print $2}')
echo "✓ Python encontrado: $PYTHON_VERSION"

# Verificar versão mínima (3.9)
PYTHON_MAJOR=$(echo "$PYTHON_VERSION" | cut -d. -f1)
PYTHON_MINOR=$(echo "$PYTHON_VERSION" | cut -d. -f2)

if [ "$PYTHON_MAJOR" -lt 3 ] || ([ "$PYTHON_MAJOR" -eq 3 ] && [ "$PYTHON_MINOR" -lt 9 ]); then
    echo "⚠️  AVISO: Python $PYTHON_VERSION detectado. Recomendado: Python 3.9+"
    echo "   O projeto pode não funcionar corretamente."
    read -p "   Continuar mesmo assim? (s/N): " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Ss]$ ]]; then
        echo "Instalação cancelada."
        exit 1
    fi
fi

# Criar ambiente virtual
if [ -d ".venv" ]; then
    echo "⚠️  Ambiente virtual .venv já existe."
    read -p "   Deseja recriar? (Isso apagará o ambiente atual) (s/N): " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Ss]$ ]]; then
        echo "🗑️  Removendo ambiente virtual antigo..."
        rm -rf .venv
    else
        echo "✓ Usando ambiente virtual existente"
    fi
fi

if [ ! -d ".venv" ]; then
    echo "📦 Criando ambiente virtual..."
    python3 -m venv .venv
fi

# Ativar ambiente virtual
echo "🔧 Ativando ambiente virtual..."
source .venv/bin/activate

# Atualizar pip, setuptools e wheel
echo "⬆️  Atualizando pip, setuptools e wheel..."
pip install --upgrade pip "setuptools<81" wheel --quiet

# Instalar dependências
echo "📥 Instalando dependências..."
pip install -r requirements.txt

echo ""
echo "======================================"
echo "✅ Instalação concluída com sucesso!"
echo "======================================"
echo ""
echo "Para começar a usar, ative o ambiente virtual:"
echo ""
echo "    source .venv/bin/activate"
echo ""
echo "Então execute o treino básico:"
echo ""
echo "    python -m src.train"
echo ""
echo "Ou consulte o README.md para mais opções."
echo ""
