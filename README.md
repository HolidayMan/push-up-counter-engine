# Push-up Counter Engine

Python-движок для подсчёта отжиманий по видео. На вход подаётся файл, на выходе — число завершённых повторов, время каждого подъёма в секундах, вариант упражнения и результаты голосования. Подходит для обработки видеофайлов и скачанных Telegram-кружочков.

## Установка

Для запуска нужны macOS или Linux, Python 3.12 и программы `ffmpeg` и `ffprobe` в PATH.

```sh
git clone https://github.com/HolidayMan/push-up-counter-engine.git
cd push-up-counter-engine
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install .
mkdir -p .models
curl -fL 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task' -o .models/pose_landmarker_lite.task
export PUSHUP_POSE_MODEL="$PWD/.models/pose_landmarker_lite.task"
```

Переменная `PUSHUP_POSE_MODEL` задаёт путь к модели позы для процесса бота. SHA-256 файла модели — `59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a`.

## Вызов из бота

После скачивания видео передайте путь к файлу в `count_video`. Обработка синхронная. В асинхронном обработчике её можно запустить через `await asyncio.to_thread(count_video, path, backend="api")`.

```python
from pushup_counter import count_video

result = count_video("workout.mp4", backend="offline")
if result["status"] == "counted":
    print(result["count"], result["end_times_s"])
else:
    print(result["status"], result.get("estimate"))
```

| Статус | Как использовать результат |
|---|---|
| `counted` | Два метода подтвердили число и таймкоды. Можно записать `count` в счёт участника, включая 0. |
| `estimated` | В `estimate` есть предварительная оценка. Поле `count` содержит `None`. |
| `unresolved` | Надёжно установить число по этому видео не удалось. |
| `error` | При обработке произошла техническая ошибка. Подробности находятся в записи результата. |

В Python по умолчанию используется `offline`. Для визуальной проверки задайте `backend="api"` и переменную окружения `OPENAI_API_KEY`. В этом режиме движок отправляет в API выбранные кадры и изображения движения во времени. Аргумент `model` позволяет указать совместимую визуальную модель. Режим `codex` использует авторизованный локальный Codex CLI. Режим `auto` выбирает доступный backend и используется по умолчанию в командной строке.

## Командная строка

```sh
pushup-count workout.mp4 --backend offline --out .runs/workout.json
pushup-count ./videos --backend api --jobs 2 --out .runs/batch.json
```

Рядом с JSON создаётся отчёт Markdown. Параметр `--audit` включает подробный визуальный разбор, когда выбран backend с моделью.

## Правило подсчёта

Повтор завершается, когда человек опустился и вернулся в верхнее положение. Счётчик сопоставляет три источника — движение суставов, движение изображения и визуальную оценку. Для зачёта нужны два голоса с одинаковым числом и совпадающими моментами подъёмов.

- У отжимания с поворотом засчитывается подъём корпуса. Последующий поворот сам по себе даёт ноль повторов. Если ноль подтвердил только один метод, итог остаётся неопределённым.
- Когда голова или плечи кратко исчезают за краем кадра, движок отслеживает спуск и возвращение силуэта. Визуальный просмотр независимо проверяет каждый цикл. При длительном исчезновении общий счёт может остаться неопределённым.

## Тесты

```sh
python -m unittest discover -s tests -v
```

Тесты используют синтетические данные и подставные ответы визуальных моделей. Их можно запустить без видео группы и ключа API.
