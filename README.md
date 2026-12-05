# Propensao de compra

Projeto de machine learning para estimar a propensao de compra de usuarios com base
no comportamento de navegacao em um e-commerce.

## Estrutura

```text
.
|-- configs/                 # Configuracoes do projeto e dos experimentos
|-- data/
|   |-- raw/                 # Dados originais, controlados pelo DVC
|   |-- interim/             # Dados intermediarios
|   `-- processed/           # Dados prontos para treino e avaliacao
|-- models/                  # Artefatos de modelo, fora do Git
|-- notebooks/               # Analises exploratorias
|-- reports/                 # Resultados e figuras
|-- src/propensao_compra/
|   |-- data/                # Ingestao e validacao dos dados
|   |-- features/            # Pre-processamento e transformacoes
|   |-- models/              # Treino e inferencia
|   `-- tracking/            # Integracao com MLflow
`-- tests/
    |-- unit/                # Testes unitarios
    `-- integration/         # Testes de integracao
```

## Configuracao local

Requer Python 3.10 ou superior.

```powershell
poetry install
```

## Comandos de qualidade

```powershell
poetry run pytest
poetry run ruff check .
```

## API

Inicie a API localmente com:

```powershell
poetry run uvicorn propensao_compra.api.main:app --reload
```

A documentacao interativa fica em `http://127.0.0.1:8000/docs`. O endpoint
`GET /health` verifica se a aplicacao esta ativa e `POST /predict` recebe os
atributos da sessao para estimar `{"Revenue": true | false}`.

Por padrao, a API carrega automaticamente o modelo MLflow mais recente salvo em
`models/`. Para apontar explicitamente para outro diretorio ou URI de modelo,
defina a variavel de ambiente `MODEL_PATH`.

## Selecao e avaliacao de modelos

A metrica principal para tuning e selecao e **Average Precision (AP)**. A classe
`Revenue=True` representa cerca de 15,5% dos registros, entao a acuracia isolada
pode ser enganosa. A AP avalia a precisao e o recall ao ordenar exemplos positivos,
sem depender de um unico limiar de classificacao.

O notebook usa validacao cruzada estratificada nos dados de treino para selecionar
o modelo e seus hiperparametros. O conjunto de teste fica reservado para a avaliacao
final. Acuracia, acuracia balanceada, precisao, recall e F1 continuam sendo
registrados como metricas complementares. O MLflow registra cada tentativa de
tuning, as metricas de validacao cruzada e o modelo     selecionado. O melhor modelo
tambem e salvo localmente no formato MLflow em `models/`, com o ID da execucao
do MLflow no nome do diretorio para manter cada versao.

## Carregamento de dados do Kaggle

O `KaggleDatasetLoader` usa o KaggleHub para baixar o dataset e delega a leitura
do CSV ao mesmo carregador usado para arquivos locais:

```python
from propensao_compra.data.loader import KaggleDatasetLoader

loader = KaggleDatasetLoader(
    dataset_handle="imakash3011/online-shoppers-purchasing-intention-dataset"
)
dataframe = loader.load()
```

Se o dataset disponibilizar mais de um CSV, informe o caminho relativo em
`file_name`. O KaggleHub pode exigir autenticacao para recursos privados ou que
necessitem de consentimento; configure as credenciais localmente e nunca as
adicione ao repositorio.

Dados e modelos gerados nao devem ser adicionados diretamente ao Git. O notebook
usa MLflow localmente com SQLite (`mlflow.db`) e artefatos em `mlartifacts/`; ambos
sao ignorados pelo Git. O versionamento de dados com DVC e a execucao em Docker
serao integrados ao pipeline do projeto.
