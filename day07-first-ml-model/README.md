# Day 7: First ML Model: Sentiment Analysis with Emoji

A first machine learning model that reads a sentence and says whether it is **positive 😊, negative 😡 or neutral 😐**.

**Notebook:** [sentiment_analysis_emoji.ipynb](sentiment_analysis_emoji.ipynb)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sriram2006-blip/ai-ml-internship/blob/main/day07-first-ml-model/sentiment_analysis_emoji.ipynb)

## What it does
1. **Data:** 120 hand-written sentences (40 per class), saved in [handwritten.csv](handwritten.csv), plus 180 template sentences used for training only.
2. **Model:** TF-IDF (single words and word pairs) with Logistic Regression.
3. **Testing:** the test sentences are always hand-written and never used for training.
4. **Output:** emoji and a confidence score. Below 50% confidence it says "not sure 🤔".
5. **Try it:** a text box and button in the notebook, and the model is saved with `pickle`.

## Results
| Test | Accuracy |
|---|---|
| 24 unseen sentences | 58.3% (random guessing is about 33%) |
| 5-fold cross-validation, hand-written data only | 41.7% |
| 5-fold cross-validation, plus practice sentences | 60.0% |

## Limits
- The dataset is small and made by hand, so the score is modest and varies between splits.
- The model reads words, not meaning. It labelled "I am not happy" as positive with 92% confidence, and sarcasm also fools it.
- It was written for short English sentences only.

## Run it
Click the Colab badge, or run it locally:
```bash
pip install pandas numpy matplotlib scikit-learn ipywidgets
jupyter notebook sentiment_analysis_emoji.ipynb
```
