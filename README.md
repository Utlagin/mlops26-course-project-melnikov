# mlops26-course-project-melnikov

Курсовой проект по ML/DL Ops. Данные: Inside Airbnb (листинги), задача регрессии: предсказание цены `price`.

## Данные

CSV лежит в S3-совместимом хранилище (Yandex Object Storage): bucket `mlops26-course-bucket`, key `prepared/train.csv`.
Признаки: `latitude`, `longitude`, `accommodates`, `bathrooms`, `bedrooms`, `beds`, `minimum_nights`, `neighbourhood_cleansed`, `property_type`, `room_type`.
Данные читаются напрямую из S3 через boto3, ручное скачивание не нужно.

## Структура

- `01_read_data.ipynb` - чтение данных из S3 с запасным чтением локальной копии `data/train.csv`
- `01_training.ipynb` - обучение модели и метрики на тесте
- `02_pipeline.ipynb` - sklearn Pipeline (ColumnTransformer + RandomForest на log1p(price)), сохранение в `model.pkl`
- `src/train.py` - обучение для Docker, сохраняет `model.pkl` в volume
- `src/api.py` - FastAPI: `GET /health`, `POST /predict`
- `docker/Dockerfile.train`, `docker/Dockerfile.api` - образы обучения и API
- `compose.yaml` - сервисы `train` и `api` с общим volume `model_data`
- `requirements.txt` - зависимости для ноутбуков
- `requirements-train.txt`, `requirements-api.txt` - зависимости для контейнеров
- `example_request.json` - пример запроса к API
- `.env.example` - шаблон переменных окружения

## Настройка S3

Ключи в Git не хранятся. Для Docker создайте файл `.env` (он в `.gitignore`) по образцу `.env.example`:

    AWS_ACCESS_KEY_ID=<ключ доступа>
    AWS_SECRET_ACCESS_KEY=<секретный ключ>
    S3_BUCKET=mlops26-course-bucket
    S3_KEY=prepared/train.csv

Для ноутбуков создайте в корне файл `secretkeys.py` (тоже в `.gitignore`):

    KEY_ID = "<ключ доступа>"
    ACCESS_KEY = "<секретный ключ>"

## Запуск ноутбуков

    python -m venv .venv
    .venv\Scripts\Activate.ps1
    pip install -r requirements.txt
    jupyter notebook

Ноутбуки выполняются сверху вниз. `02_pipeline.ipynb` создаёт `model.pkl` (в Git не хранится).

## Запуск в Docker

Нужны Docker Desktop и файл `.env`.

    docker compose up --build

Сначала сервис `train` читает данные из S3, обучает Pipeline и сохраняет `model.pkl` в volume `model_data`, затем завершается с кодом 0. После этого стартует `api`, загружает модель из volume и слушает порт 8000.

## Пример запроса

Проверка работы:

    curl http://localhost:8000/health

Предсказание (Windows PowerShell):

    curl.exe -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d "@example_request.json"

Linux/macOS:

    curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d @example_request.json

Пример ответа:

    {"price":155.3}

Остановка: `docker compose down`.
