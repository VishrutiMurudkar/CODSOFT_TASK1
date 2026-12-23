# Movie Genre Classification (CodSoft ML Internship, Task 1)

## Goal
Build a machine learning model that predicts a movie's genre from its plot summary using TF-IDF features and classical classifiers.

## Dataset
IMDb Genre Classification Dataset (from Kaggle):
- **Training set:** 54,214 movies across 27 genres
- **Test set:** 54,200 movies (`test_data_solution.txt`)
- **Missing values:** None

The genres are heavily imbalanced. The top 4 genres (`drama`, `documentary`, `comedy`, `short`) make up most of the data, while the smallest 5 (`biography`, `history`, `game-show`, `news`, `war`) each have only 132 to 265 training examples. Because raw accuracy gets inflated by always favoring the biggest genres, I also report **Macro F1** (treats every genre equally) and **Weighted F1**.

## Approach
1. Loaded the `:::`-separated train and test files and stripped extra whitespace from the text columns.
2. Turned plot descriptions into numbers with TF-IDF (fitted on the training set only, so there is no data leakage).
3. Trained and compared three baseline models: Naive Bayes, Logistic Regression, and Linear SVM.
4. Upgraded TF-IDF with word pairs (bigrams), sublinear term frequency scaling, `min_df=2`, and `max_features=100000`.
5. Tested `class_weight="balanced"` to see how weighting rare genres affects the results.
6. Looked at per-genre scores, the most confused genre pairs, and tested the final model on three plots I wrote myself.

## Results (test set, 54,200 movies)

| Model | Accuracy | Macro F1 | Weighted F1 |
| :--- | :---: | :---: | :---: |
| Naive Bayes (baseline) | 0.4615 | 0.0601 | 0.3395 |
| Logistic Regression (baseline) | 0.5889 | 0.2779 | 0.5426 |
| Linear SVM (baseline) | 0.5815 | 0.3500 | 0.5557 |
| **Linear SVM + bigrams/sublinear, C=0.5 (final)** | **0.6066** | **0.3507** | **0.5729** |
| Linear SVM + class weights, C=0.3 | 0.5622 | 0.3842 | 0.5691 |
| Logistic Regression + bigrams/sublinear, C=2.0 | 0.6039 | 0.3147 | 0.5646 |
| Logistic Regression + class weights, C=1.0 | 0.5176 | 0.3840 | 0.5374 |

## What improved the model
- **Bigrams and sublinear TF:** Adding word pairs and scaling down repeated words lifted Linear SVM accuracy from `0.5815` to `0.6066` and Weighted F1 from `0.5557` to `0.5729`.
- **Class weights:** Weighting rare genres equally pushed Linear SVM Macro F1 up to `0.3842`, but overall accuracy dropped to `0.5622`. I kept the unweighted `C=0.5` model as the final choice because it had the best overall accuracy and Weighted F1.

## Error analysis
- **Best genres (F1):** `western` (0.86), `documentary` (0.77), `game-show` (0.74), `drama` (0.65), `horror` (0.64).
- **Hardest genres (F1):** `biography` (0.00), `history` (0.02), `mystery` (0.04), `romance` (0.05). They have very few examples and share a lot of words with larger genres.
- **Most confused pairs (actual -> predicted):**
  - `comedy` -> `drama` (1,919)
  - `short` -> `drama` (1,322)
  - `short` -> `documentary` (1,280)
  - `drama` -> `comedy` (1,164)
  - `drama` -> `documentary` (1,114)
  - `documentary` -> `drama` (877)
  - `thriller` -> `drama` (741)

## Testing on my own plots

| Plot | Predicted Genre |
| :--- | :--- |
| "A lonely astronaut stranded on Mars must use science and grit to survive while NASA races to mount a rescue mission." | `documentary` |
| "Two rival wedding planners accidentally book the same venue on the same weekend and fall in love while fixing the chaos." | `comedy` |
| "A documentary crew follows deep-sea researchers exploring uncharted hydrothermal vents in the Pacific Ocean." | `documentary` |

The Mars survival plot got labeled `documentary` instead of `sci-fi`, probably because words like "NASA", "science", and "Mars" show up a lot in real space documentaries.

## What the model learned (top predictive words)
Inspecting the highest-weighted TF-IDF terms from the Linear SVM shows it picked up sensible signals:
- **western:** ranch, sheriff, outlaw, outlaws, marshal, indians, gang, cowboy
- **horror:** horror, vampire, evil, possessed, blood, terror, zombies, satan
- **sci-fi:** alien, earth, time travel, aliens, scientist, future, government, space
- **documentary:** documentary, interviews, portrait, years, history, documents, filmmaker, intimate
- **game-show:** contestants, teams, contestant, quiz, game, answer, questions, win

## Testing on my own plots (Top-3 scores)
Instead of showing only a single label, I also checked the top 3 Linear SVM decision scores for each custom plot:

| Plot | Top-3 Predictions (decision score) |
| :--- | :--- |
| "A lonely astronaut stranded on Mars must use science and grit to survive while NASA races to mount a rescue mission." | `documentary` (-0.187), `drama` (-0.383), `horror` (-0.658) |
| "Two rival wedding planners accidentally book the same venue on the same weekend and fall in love while fixing the chaos." | `comedy` (0.670), `romance` (-0.706), `family` (-0.808) |
| "A documentary crew follows deep-sea researchers exploring uncharted hydrothermal vents in the Pacific Ocean." | `documentary` (0.636), `short` (-0.841), `comedy` (-0.842) |

Notice that even for its #1 guess on the Mars plot (`documentary`), the score is negative (`-0.187`), showing the model has low confidence when science/NASA vocabulary overlaps between fiction and documentaries.

## Saved artifacts & visuals
- `confusion_matrix_top10.png`: confusion matrix heatmap for the top 10 genres
- `tfidf_vectorizer.joblib` & `linear_svm_genre_model.joblib`: saved vectorizer and trained Linear SVM

## Limitations
- **Single-label data:** Real movies often fit more than one genre (like rom-com or sci-fi thriller), while this dataset only gives each movie one label.
- **Class imbalance:** Small genres like `biography` and `history` get pulled into `drama` and `documentary`.
- **Bag-of-words limits:** TF-IDF only counts words and phrases, so it misses the difference between a fictional science plot and a real documentary.

## Future work
Cross-validation for tuning `C`, multi-label classification, and trying pretrained text embeddings (like DistilBERT).

## Files
- `movie-genre-classification.ipynb`: full notebook with code and outputs.

## Tools
Python, pandas, NumPy, scikit-learn, Kaggle Notebooks.
