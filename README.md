# Traffic Participants Detection

Проект учебной практики по компьютерному зрению. Он обучает и сравнивает пять
моделей детектирования участников дорожного движения на подвыборке COCO Traffic:
SSDLite, Faster R-CNN, YOLO Nano, EfficientDet и DETR.

Целевые классы: `person`, `bicycle`, `car`, `motorcycle`, `bus`, `truck`.

## Что хранится в git

В репозитории хранятся код, конфиги, notebook и инструкции. Не хранятся:

- COCO images и annotations;
- подготовленные `data/processed`;
- checkpoint'ы и pretrained-веса;
- логи, predictions, графики и таблицы из `results`;
- локальное окружение `.venv`.

Эти файлы тяжёлые и пересоздаются командами ниже.

## 1. Установка после git clone

```powershell
git clone <repository_url>
cd cv-project-template

python -m venv .venv
.\.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m pip check
```

Проект рассчитан на Python 3.12 и CPU. Версии библиотек зафиксированы в
`requirements.txt`.

## 2. Подготовка данных

Скачать COCO 2017 annotations:

```powershell
python src/dataset/download_coco_annotations.py --config configs/default.yaml
```

Создать фиксированную подвыборку COCO Traffic:

```powershell
python src/dataset/coco_filter.py --config configs/default.yaml --split all
```

Скачать только изображения, которые попали в train/val/test:

```powershell
python src/dataset/download_coco_images.py --config configs/default.yaml --split all
```

Проверить датасет и сохранить первичный анализ:

```powershell
python src/dataset/analyze_coco_traffic.py --config configs/default.yaml --samples 5
```

Ожидаемые split'ы:

- train: 1000 images
- val: 300 images
- test: 300 images

## 3. Обучение

Проверить состояние проекта:

```powershell
python main.py
```

Обучить baseline для всех пяти моделей:

```powershell
python main.py --model all
```

Запустить эксперименты с изменёнными гиперпараметрами:

```powershell
python main.py --model all --config exp1
python main.py --model all --config exp2
python main.py --model all --config exp3
```

Можно запускать отдельную модель:

```powershell
python main.py --model yolo
python main.py --model detr --config exp1
```

Без `--config` используется `configs/default.yaml`.

## 4. Финальная test-оценка

После обучения выполнить финальную оценку на test split:

```powershell
python main.py --model all --stage test
```

По умолчанию выбирается лучший run каждой модели по val mAP. Если нужно оценить
только baseline:

```powershell
python main.py --model all --stage test --selection baseline
```

## 5. Анализ результатов

После обучения и test-оценки пересобрать таблицы, графики и примеры
предсказаний:

```powershell
python src/evaluation/analyze_experiments.py
python src/utils/plot_hyperparameter_effects.py
python src/utils/plot_loss_curves_by_model.py
```

Основные результаты появятся в:

- `results/logs/` - JSON/CSV логи, summary-таблицы, test-метрики;
- `results/checkpoints/` - checkpoint'ы моделей;
- `results/predictions/` - val/test predictions;
- `results/plots/` - графики и визуализации предсказаний;
- `results/experiment_analysis/` - таблицы анализа экспериментов;
- `results/dataset_analysis/` - анализ подготовленного датасета.

## 6. Воспроизводимость

Для повторения эксперимента из git-репозитория нужно выполнить шаги 1-5 в этом
README. Воспроизводимость обеспечивается за счёт:

- pinned-зависимостей в `requirements.txt`;
- фиксированных конфигов `configs/default.yaml`, `exp1.yaml`, `exp2.yaml`, `exp3.yaml`;
- seed `42`;
- детерминированного train/val/test split;
- единой точки входа `main.py`;
- сохранения всех логов, predictions, метрик, графиков и checkpoint'ов в `results`.

Метрики могут немного отличаться на другом компьютере, но при том же Python,
зависимостях, данных и конфигах результаты должны быть близкими.
