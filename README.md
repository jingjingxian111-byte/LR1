# ЛР1. Инференс и развёртывание языковой модели

Экспериментальный клиент продолжает контракт ЛР0: конфигурация, проверка чистого Git, SHA-256 файла, каталог `runs/<run_id>`, метаданные, запись результатов по мере получения и MLflow. В ЛР1 единица измерения — потоковый запрос к локальному llama.cpp, а результаты записываются в `results.jsonl`. Анализ читает этот файл и сверяет полный список идентификаторов с планом.

## Окружение

Python 3.12. Установите зависимости из `requirements.txt` в виртуальное окружение. Для CPU-профиля использованы [llama.cpp для Windows x64](https://github.com/ggml-org/llama.cpp/releases/tag/b12921) и [Qwen3-4B-Instruct-2507 Q4_K_M](https://huggingface.co/bartowski/Qwen_Qwen3-4B-Instruct-2507-GGUF/tree/ae44f08e1392f39c0e474af10c3ff8355c8b6688). Разместите сервер вместе с его DLL и файл GGUF в `.tools` или передайте пути явно. Контрольная сумма весов проверяется перед запуском. Контрольная сумма текста Gutenberg хранится в `data/manifest.json`.

## Запуск и анализ

```powershell
python bench.py --server .tools/llama/llama-server.exe --model-file .tools/model.gguf
python analyze.py runs/<run_id> --log
python make_report.py runs/<run_id> --output report.pdf
python -m mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Запускайте команды из корня репозитория. `bench.py` запускает и завершает свой сервер: один слот для первых двух опытов, четыре для опыта нагрузки. Точные аргументы, лимиты и список запросов сохраняются в `config.yaml`, журнал запуска — в `server_1.log` и `server_4.log`. Перед каждым условием выполняется один прогрев. В опыте нагрузки клиенты берут следующий запрос сразу после окончания потока. Подготовка промптов выполняется до измеряемого интервала.

Для пересчёта сохранённых результатов распакуйте архив в корень репозитория и запустите `analyze.py` с каталогом нужного запуска. Для записи анализа в тот же MLflow run используйте `--log`. В `endpoint.yaml` сохранён адрес и профиль по умолчанию для последующих лабораторных.

## Отдельный запуск сервера для следующих работ

```powershell
.tools/llama/llama-server.exe -m .tools/model.gguf --alias Qwen3-4B-Instruct-2507 --host 127.0.0.1 --port 18080 -c 16384 -np 1 -t 8 -tb 8 -ngl 0 --cache-type-k f16 --cache-type-v f16 --no-kv-unified --metrics --jinja
```

Проверка готовности — `http://127.0.0.1:18080/health`. Совместимый API находится по адресу из `endpoint.yaml`; локальный сервер принимает любой непустой ключ клиента.
