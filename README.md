# Audience Sentiment and Cinematic Attribute Analysis of The Shawshank Redemption

An individual Social Media Analytics project using Python and the classroom NLP and text-mining methods.

## Data source
- [Movie-specific dataset on Hugging Face](https://huggingface.co/datasets/Daksh0505/IMDB-Reviews/blob/main/tt0111161_reviews.json)
- [Parent dataset repository](https://huggingface.co/datasets/Daksh0505/IMDB-Reviews)
- Collection method: repository download using Requests and Pandas; not live IMDb scraping.
- Raw records: 9,184; unique written reviews: 7,678; supervised corpus: 7,530; topic corpus: 6,356.

## Methodology
Data audit, regex cleaning, tokenization, stopwords, Porter/Snowball stemming and WordNet lemmatization; Counter and WordCloud; spaCy NER, POS and dependency parsing; Bag of Words and TF-IDF; classroom CART and class-weighted CART; VADER; MALLET and Tomotopy LDA; topic prevalence, heatmaps and Jaccard top-word comparison.

## Saved results
| Model | Accuracy | Balanced accuracy | Negative recall | Negative F1 |
|---|---:|---:|---:|---:|
| Majority baseline | 97.21% | 50.00% | 0.00% | 0.00% |
| CART | 97.41% | 54.73% | 9.52% | 17.02% |
| Weighted CART | 88.38% | 62.80% | 35.71% | 14.63% |
| VADER | 90.50% | 63.90% | 35.71% | 17.34% |

The 1,506-review held-out test set contains 42 negative labels. VADER has the highest balanced accuracy and negative F1, but negative detection remains weak. Recurring discussion themes include hope, friendship, prison life, storytelling and acting. General appreciation and prison/character topics have 81.82% top-word Jaccard overlap across the two LDA models.

## How to run in Google Colab
1. Download `SMA_Shawshank_Final_Annotated.ipynb` and open it in Colab (File > Upload notebook).
2. If the CSV is not already available locally, execute the following in a separate cell before the first analysis cell:

```python
import requests
import pandas as pd
url = 'https://huggingface.co/datasets/Daksh0505/IMDB-Reviews/resolve/main/tt0111161_reviews.json'
response = requests.get(url, timeout=60)
response.raise_for_status()
pd.DataFrame(response.json()['reviews']).to_csv('Shawshank_Redemption_Raw_Reviews.csv', index=False)
```

3. Run the notebook in order. NLTK resources, the spaCy English model, Little MALLET Wrapper, MALLET 2.0.8 (requires Java), and Tomotopy are installed/downloaded as needed by the notebook. Internet access is required for those downloads.
4. Inspect the outputs. Model topics may change on rerun; the Markdown summarizes the supplied saved run. The final cell creates `SMA_aggregate_outputs.zip` locally.

## Limitations and responsible use
Ratings are proxies for sentiment; negative samples are rare; near-duplicates, off-topic content and imperfect NER remain. Fifteen topics were chosen to follow classroom practice. Results are exploratory and not population-level or causal. The source repository is third-party; check underlying rights before redistributing any reviews. This package excludes the raw CSV and omits selected saved individual-review excerpts. Rerunning the notebook will recreate review-level outputs locally. Review the notebook and explain its methods independently before submission.
