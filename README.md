# Understanding the Critic–Audience Divide in The Shawshank Redemption (1994)

**Katru Ricky Ponting | MBA25135 | IIM Jammu | Social Media Analytics**

## Objective
Compare professional critic excerpts and general audience reviews of the same film using sentiment analysis, cinematic attribute frequencies, named entities, parts of speech and shared topic models. Use the observed differences to develop hypotheses for film marketing and audience communication. This is a single-film exploratory pilot, not a completed multiple-film or causal study.

## Data sources
- Audience: [Daksh0505/IMDB-Reviews](https://huggingface.co/datasets/Daksh0505/IMDB-Reviews/blob/main/tt0111161_reviews.json).
- Critics: [contemmcm/rotten_tomatoes, original.csv](https://huggingface.co/datasets/contemmcm/rotten_tomatoes/blob/main/original.csv), filtered to `shawshank_redemption`.
- Collection method: repository download (not live scraping).

### Verified input snapshot
| Metric | Audience | Critics |
|---|---:|---:|
| Original records | 9,184 | 78 |
| Missing/placeholder text removed | 1,461 | 6 |
| Known unrelated text removed | 3 | 0 |
| Duplicate text removed | 42 | 0 |
| Unique usable text | 7,678 | 72 |
| Eligible source labels | 7,532 | 72 |
| Mean words per review | 119.95 | 18.38 |

The merged dataset contains 7,750 rows. IMDb ratings 1–4 are mapped to negative and 5–10 to non-negative; missing/conflicting ratings are excluded from supervised evaluation. Rotten Tomatoes favorable/unfavorable labels are mapped separately. They are not equivalent scales.

## Run in Google Colab
1. Upload `SMA_Shawshank_Comparative.ipynb` in Google Colab.
2. Upload `Shawshank_Combined_Reviews.csv` to the Colab Files panel (root of the runtime, usually `/content`). The notebook can reconstruct the dataset from source URLs if the CSV is absent, but source snapshots may change.
3. Select Runtime → Run all. Internet access is required for dependencies, NLTK resources, spaCy model and MALLET 2.0.8. Java is required for MALLET.
4. Inspect all results, add your own interpretations, and download the executed notebook. The notebook produces an aggregate-output ZIP.

## Methods
- NLTK regex tokenization, stopword removal, Porter and Snowball stemming, WordNet lemmatization.
- Normalized frequencies, WordClouds, predeclared cinematic attribute dictionaries, spaCy NER, POS and dependency parsing.
- Bag of Words, TF-IDF and classroom CART (depth 3), weighted CART and majority baseline; training on audience text, testing on audience holdout and critic transfer set.
- VADER applied to raw text with common negative threshold; report group distributions and negative-class metrics.
- Shared MALLET and Tomotopy LDA models with four exploratory topics on a 3:1 length-matched audience-to-critic subset; compare group-level mean topic probabilities and top-word overlap.

## Limitations
Reviewer type is confounded with platform and excerpt format. Critics are few and their texts are short; matching controls length only approximately. Audience dates are unavailable. Results are descriptive, not causal; do not claim changes in audience mindset over time. Residual irrelevant content and near duplicates may remain. Topic labels require human validation. The supplied input counts are verified, but the new end-to-end NLP/model results need to be generated in Colab.

## Public repository
Publish the executed notebook and this README. Keep the merged text CSV and MALLET training artifacts private unless redistribution is permitted. Share only aggregate output tables where appropriate. Credit the source repositories and check their applicable rights and terms. If GitHub cannot render the notebook, use Colab's GitHub notebook viewer.
