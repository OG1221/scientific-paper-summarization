# Как воспроизвести результаты PubMed

В [pubmed_metrics.csv](pubmed_metrics.csv) сохранены значения из выполненного прогона для всех четырёх методов с точностью до шести знаков.

## Тестовый набор

Первые 100 записей (индексы 0–99) из конфигурации `document`, сплит `test`, набор [ccdv/pubmed-summarization](https://huggingface.co/datasets/ccdv/pubmed-summarization). Скрипт [prepare_test.py](../prepare_test.py) сохраняет их в исходном порядке. SHA‑256 подготовленного JSONL: `92fb322b073d50279704aa45b22065888eab3690ddeabd9acd9678336d156813`.

## Модели и метрики

| Метод | Источник |
| --- | --- |
| Lead‑3 | Первые три фразы, выделенные по знакам конца предложения |
| BART | [facebook/bart-large-cnn](https://huggingface.co/facebook/bart-large-cnn/tree/37f520fa929c961707657b28798b30c003dd100b) |
| Исходная BERT2BERT | [patrickvonplaten/bert2bert_cnn_daily_mail](https://huggingface.co/patrickvonplaten/bert2bert_cnn_daily_mail/tree/60cef1a6c33d35ea07afb476b561ecc483df1d6f) |
| Дообученная BERT2BERT | Чекпойнт с минимальным validation loss, сохранённый после обучения на PubMed |

Вход моделей ограничен 512 токенами. При генерации использованы 4 луча и от 12 до 96 новых токенов. Остальные настройки берутся из чекпойнта. Метрики ROUGE‑1, ROUGE‑2 и ROUGE‑L рассчитаны как среднее F1 по 100 рефератам с английским стеммингом в `rouge-score==0.1.2`.

## Полный запуск

Дообученный чекпойнт хранится на Google Drive автора. Для своей копии можно использовать процедуру из [ноутбука курсовой](../notebooks/coursework.ipynb), раздел «Финальное обучение». В отчётном прогоне использованы первые 800 обучающих и 150 валидационных статей, 5 эпох, learning rate 3e‑5, batch size 2, накопление градиента на 2 батча и предел длины реферата 96 токенов. Модель и токенизатор сохранены вместе в `MyDrive/bert2bert-pubmed-final`.

```bash
python -m pip install -r requirements.txt "torch>=2.6" "transformers==4.57.6"
python prepare_test.py
python benchmark.py --input data/pubmed-test.jsonl --transformers --device cuda --finetuned /path/to/bert2bert-pubmed-final
```

Команда сохраняет `results/metrics.csv` и `results/predictions.jsonl`. Без параметра `--finetuned` можно запустить три базовых метода с общедоступными весами.
