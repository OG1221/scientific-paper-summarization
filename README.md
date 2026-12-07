# Scientific Paper Summarization

**Суммаризация англоязычных научных статей.** Проект вырос из курсовой по NLP в Финансовом университете. В общем тесте Lead‑3, BART и BERT2BERT получают одни и те же статьи PubMed и оцениваются по ROUGE F1.

**[Запустить сравнение в Google Colab](https://colab.research.google.com/github/OG1221/scientific-paper-summarization/blob/main/notebooks/pubmed_benchmark.ipynb)** · [Код оценки](benchmark.py) · [Ноутбук курсовой](notebooks/coursework.ipynb)

## Результаты общего теста

Первые 100 записей официального сплита `document/test` набора [ccdv/pubmed-summarization](https://huggingface.co/datasets/ccdv/pubmed-summarization). Lead‑3 берёт первые три фразы, выделенные по знакам конца предложения. Для BART и BERT2BERT задан общий лимит в 512 входных токенов, 96 новых токенов и поиск по четырём лучам. Модели загружаются из зафиксированных ревизий.

| Метод | Статей | ROUGE‑1 | ROUGE‑2 | ROUGE‑L |
| --- | ---: | ---: | ---: | ---: |
| Lead‑3 | 100 | 0,2821 | 0,0957 | 0,1773 |

Таблица содержит завершённый прогон Lead‑3. Результаты BART и BERT2BERT на этой выборке появятся после GPU-прогона.

## Как повторить

В Colab выберите GPU T4 и запустите все ячейки. Ноутбук сверит контрольную сумму выборки и скачает ZIP с метриками, поштучными рефератами и параметрами запуска.

Локально для базовой модели достаточно Python 3.10+.

```bash
python -m pip install -r requirements.txt
python prepare_test.py
python benchmark.py --input data/pubmed-test.jsonl
```

Для проверки формата можно подать `examples/demo.jsonl`. После установки PyTorch 2.6+ и Transformers 4.57.6 к команде оценки можно добавить `--transformers --device cuda`. На подходящем процессоре доступен `--device cpu`.

## Исходная курсовая

В ноутбуке курсовой есть опыты с RAKE, TextRank, TF‑IDF и дообучением BERT2BERT. В одном сохранённом прогоне дообученная модель получила ROUGE‑1 **0,2864**. Веса этого прогона не сохранились. В исходной работе модели оценивались на выборках разного размера, поэтому эта цифра приведена как исторический результат эксперимента.
