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

Requer Python 3.12 ou superior.

```powershell
poetry install
```

## Variaveis de ambiente

As configuracoes locais ficam centralizadas em um arquivo `.env` na raiz do
projeto, que e ignorado pelo Git (`.gitignore`) para evitar o versionamento de
credenciais ou caminhos locais. Apenas o modelo `.env.example` fica disponivel
no repositorio.

1. Crie seu arquivo `.env` local a partir do exemplo versionado:

```powershell
Copy-Item .env.example .env
```

No Linux ou macOS:

```bash
cp .env.example .env
```

2. Ajuste no `.env` os valores necessarios para o seu ambiente:

- **Aplicacao / API** (`APP_NAME`, `APP_VERSION`, `API_HOST`, `API_PORT`):
  metadados e endereco/porta de execucao da API.
- **Inferencia de modelo** (`MODEL_PATH`, `MODELS_DIR`): diretorio padrao de
  modelos (`models`) ou caminho/URI explicito de um artefato MLflow especifico.
- **Dados e treinamento** (`RAW_DATASET_PATH`, `PROCESSED_DATA_PATH`,
  `TARGET_COLUMN`, `KAGGLE_DATASET_HANDLE`): caminhos das particoes de dados,
  coluna alvo e identificador do dataset no Kaggle.
- **Rastreamento (MLflow)** (`MLFLOW_TRACKING_URI`, `MLFLOW_EXPERIMENT_NAME`):
  URI do servidor/banco de rastreamento e nome do experimento.

Nunca adicione segredos ou tokens reais ao `.env.example`. Caso adicione uma
nova variavel ao projeto, registre no `.env.example` apenas a chave com um valor
padrao seguro ou vazio.

## Comandos de qualidade

```powershell
poetry run pytest
poetry run ruff check .
```

## API

Inicie a API localmente carregando as variaveis do `.env`:

```powershell
poetry run uvicorn propensao_compra.api.main:app --reload --env-file .env
```

A documentacao interativa fica em `http://127.0.0.1:8000/docs`. O endpoint
`GET /health` verifica se a aplicacao esta ativa e `POST /predict` recebe os
atributos da sessao para estimar `{"Revenue": true | false}`.

Por padrao, a API carrega automaticamente o modelo MLflow mais recente salvo em
`models/`. Para apontar explicitamente para outro diretorio ou URI de modelo,
defina a variavel de ambiente `MODEL_PATH` (no `.env` ou no ambiente de
execucao).

Para executar a API em Docker, informe o arquivo `.env` (ou variaveis via `-e`)
e monte o diretorio local de modelos:

```powershell
docker build -t propensao-compra-api .
docker run --rm `
  --env-file .env `
  --read-only `
  --cap-drop=ALL `
  --security-opt=no-new-privileges:true `
  --tmpfs /tmp:rw,noexec,nosuid,size=64m `
  -p 8000:8000 `
  -v "${PWD}/models:/app/models:ro" `
  propensao-compra-api
```

O container inicia mesmo sem um modelo montado, mas `POST /predict` retorna
`503` ate que um modelo MLflow esteja disponivel.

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
sao ignorados pelo Git. O versionamento de dados e feito com DVC.
