# Propaganda Detection in News Data

This repository is an exploratory NLP project for classifying propaganda techniques and locating propaganda spans in news sentences. The work is implemented in a single Jupyter notebook, [`propaganda_detection.ipynb`](propaganda_detection.ipynb), with its training and validation data archive and saved evaluation figures alongside it.

The notebook compares traditional machine-learning approaches rather than providing a trained model, command-line tool, or production API.

## What the notebook does

The project covers two related tasks:

1. **Technique classification (Task 1):** Given a sentence with the annotated propaganda span marked by `<BOS>` and `<EOS>`, predict one of eight propaganda techniques. The span is supplied to the model.
2. **End-to-end detection (Task 2):** Given a sentence without markers, predict whether it contains propaganda, locate a span, and assign a technique.

The nine dataset labels are `not_propaganda`, `appeal_to_fear_prejudice`, `causal_oversimplification`, `doubt`, `exaggeration,minimisation`, `flag_waving`, `loaded_language`, `name_calling,labeling`, and `repetition`. Task 1 excludes `not_propaganda`.

## Repository contents

| File | Description |
|---|---|
| [`propaganda_detection.ipynb`](propaganda_detection.ipynb) | Data exploration, feature/model training, validation evaluation, error analysis, and conclusions |
| [`propaganda_dataset_v2-2.zip`](propaganda_dataset_v2-2.zip) | Archive containing the training and validation TSV files |
| `fig_*.png` | Saved data exploration, model evaluation, and comparison figures produced by the notebook |

The archive contains `propaganda_dataset_v2/propaganda_train.tsv` and `propaganda_dataset_v2/propaganda_val.tsv`. The notebook reports 2,414 training rows and 580 validation rows. Each TSV has a label and text column; annotated examples use `<BOS>` and `<EOS>` around the span. For `not_propaganda` examples, there is no propaganda span.

## Setup and running

Use an installed Python interpreter with `pip`. From the repository root, create and activate a virtual environment, then install Jupyter and the notebook dependencies:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install jupyter numpy pandas matplotlib seaborn nltk scikit-learn sklearn-crfsuite
```

The notebook uses NLTK's English stopwords, tokenizer, and POS tagger. Download these resources once before running the notebook:

```bash
python -c "import nltk; nltk.download('stopwords'); nltk.download('punkt_tab'); nltk.download('averaged_perceptron_tagger_eng')"
```

Extract the archive into the directory expected by the notebook's relative data paths, then launch Jupyter from the repository root:

```bash
unzip -q propaganda_dataset_v2-2.zip -d propaganda_dataset_v2-2
jupyter notebook propaganda_detection.ipynb
```

The resulting data files should be at:

```text
propaganda_dataset_v2-2/propaganda_dataset_v2/propaganda_train.tsv
propaganda_dataset_v2-2/propaganda_dataset_v2/propaganda_val.tsv
```

Run the notebook cells in order. Running the analysis regenerates the figures in the repository root. The notebook has been recorded with NumPy 2.3.5, pandas 2.3.3, and scikit-learn 1.8.0; package versions and results may differ in other environments.

## Methods

### Task 1: classify the technique in a marked sentence

The notebook removes the boundary markers and combines the marked span with the sentence context, repeating the span to give it extra weight.

- **TF-IDF + Logistic Regression:** word unigram and bigram features, sublinear term frequency, and a regularized multiclass classifier.
- **Linguistic features + Random Forest:** a 20-feature vector including span length and position, POS-tag ratios, lexical cues, punctuation, and sentence/span statistics.

The main Task 1 TF-IDF run uses 50,000 maximum features, `min_df=2`, and Logistic Regression `C=1.0`. The Random Forest uses 300 trees, balanced class weights, and a minimum leaf size of 2.

### Task 2: detect and locate propaganda

- **Cascade pipeline:** a sentence-level classifier first predicts the label. For predicted propaganda sentences, candidate spans of 1–12 tokens are generated with a sliding window and scored with the Task 1 classifier.
- **CRF sequence labeller:** sentences are tokenized and labelled with BIO tags (`B-<technique>`, `I-<technique>`, or `O`). Token features include the word and lowercase form, POS tag, prefixes/suffixes, position, and a context window. This approach predicts span and technique jointly.

The notebook also includes a majority-class baseline, validation-based hyperparameter exploration, per-class and confusion-matrix views, and example-based error analysis.

## Saved validation results

These are the values displayed in the notebook's saved outputs. They are validation-set results, not a separate reproduction or a guarantee of performance on new data.

### Task 1

| System | Accuracy | Macro-F1 |
|---|---:|---:|
| Majority-class baseline | 0.1004 | 0.0228 |
| TF-IDF + Logistic Regression | 0.3871 | 0.3741 |
| Linguistic features + Random Forest | 0.3548 | 0.3574 |

### Task 2

| System | Label accuracy | Label macro-F1 | Span token-F1 (all) | Span token-F1 (propaganda only) |
|---|---:|---:|---:|---:|
| Majority-class baseline | 0.5190 | 0.0759 | 0.4925 | 0.5374 |
| Cascade pipeline | 0.5414 | 0.1424 | 0.0126 | 0.0263 |
| CRF sequence labeller | 0.5517 | 0.2274 | 0.0862 | 0.1639 |

The notebook's span token-F1 builds token sets for each predicted and gold span, computes an F1 score per sentence, and averages those scores. A pair of empty spans receives an F1 of 1, so the all-examples score is influenced by no-propaganda sentences; interpret it alongside the propaganda-only score and label macro-F1.

## Figure index

All figures below are checked into the repository and can be opened directly:

- Data exploration: [`fig_class_distribution.png`](fig_class_distribution.png), [`fig_span_lengths.png`](fig_span_lengths.png)
- Task 1: [`fig_t1_a1_confusion.png`](fig_t1_a1_confusion.png), [`fig_t1_a2_confusion.png`](fig_t1_a2_confusion.png), [`fig_t1_a2_importance.png`](fig_t1_a2_importance.png), [`fig_t1_c_search.png`](fig_t1_c_search.png), [`fig_t1_perclass_f1.png`](fig_t1_perclass_f1.png)
- Task 2: [`fig_t2_confusion.png`](fig_t2_confusion.png), [`fig_t2_span_quality.png`](fig_t2_span_quality.png), [`fig_crf_hparam.png`](fig_crf_hparam.png)

## Findings and limitations

In the saved results, TF-IDF with Logistic Regression has the strongest Task 1 macro-F1 among the compared classifiers, while the CRF has the strongest Task 2 label macro-F1 and propaganda-only span token-F1 among the two detection approaches. The notebook's error analysis highlights confusion between `loaded_language` and `name_calling,labeling`, difficulty identifying `repetition` from one sentence, and weaker performance for less frequent labels.

These experiments have important limitations: the data is imbalanced, the models use sentence-level context, and the sliding-window cascade produces weak span scores. The validation set is also used for model selection, so the reported scores should not be treated as an unbiased final test estimate. The notebook proposes transformer models, document-level context, data augmentation, multi-task learning, and official span-level evaluation as possible future work.

For reproducibility, note that the checked-in notebook's saved Task 1 comparison uses `C=1.0`, although its separate validation search reports `C=0.5` as the best tested value. Likewise, the main CRF evaluation uses `c1=0.1, c2=0.1`; its separate grid-search output reports `c1=0.1, c2=0.01` as the best tested setting. The tables above reflect the saved comparison outputs.

The notebook also includes an AI-use disclosure: ChatGPT and Gemini were used to assist with code suggestions, debugging, and proofreading.
