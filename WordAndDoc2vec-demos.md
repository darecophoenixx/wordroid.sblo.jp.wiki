# Table of Contents
* [Negative Sampling](#negative-sampling)
  * [sample data (dimensions of feature vector is 3)](#demo-sample-data-dimensions-of-feature-vector-is-3)
  * [sample data (dimensions of feature vector is 2)](#demo-sample-data-dimensions-of-feature-vector-is-2)
  * [Reuters_newswire_topics](#demo_reuters_newswire_topics)
* When number of column is low ([No Negative Sampling](#no-negative-sampling))
  * [sample data](#sample-data)
  * [2020 Kaggle Machine Learning & Data Science Survey](#2020-kaggle-machine-learning--data-science-survey)
  * [Actual Survey Data](#actual-survey-data)
* [TF-IDF (SMART)](#tf-idf-smart)
<p><br/><br/></p>

# Negative Sampling

## demo sample data (dimensions of feature vector is 3)
![](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/wordanddoc2vec/demo3_sample_data_001/output_13_1.png)

* ~~[demo3_sample_data_001](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/wordanddoc2vec/demo3_sample_data_001/demo3_sample_data_001.md)~~
* ~~[kaggle notebook](https://www.kaggle.com/wordroid/usage-of-wordanddoc2vec-sample-data)~~
* kaggle notebook : [usage of WordAndDoc2vec (sample data) v2](https://www.kaggle.com/wordroid/usage-of-wordanddoc2vec-sample-data-v2)
  * [WordAndDoc2vec sample data](https://www.kaggle.com/wordroid/wordanddoc2vec-sample-data)

### pairplot of row side
![](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/wordanddoc2vec/demo3_sample_data_001/output_31_1.png)

### pairplot of col side
![](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/wordanddoc2vec/demo3_sample_data_001/output_29_1.png)

## demo sample data (dimensions of feature vector is 2)
![](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/wordanddoc2vec/demo3_sample_data_002/output_13_1.png)

* ~~[demo3_sample_data_002](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/wordanddoc2vec/demo3_sample_data_002/demo3_sample_data_002.md)~~
* kaggle notebook : [usage of WordAndDoc2vec](https://www.kaggle.com/wordroid/usage-of-wordanddoc2vec)
  * [WordAndDoc2vec sample data](https://www.kaggle.com/wordroid/wordanddoc2vec-sample-data)

### pairplot of row side
![](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/wordanddoc2vec/demo3_sample_data_002/output_31_1.png)

### pairplot of col side
![](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/wordanddoc2vec/demo3_sample_data_002/output_29_1.png)

## demo_Reuters_newswire_topics
* use dataset Reuters newswire topics
* ~~[demo_Reuters_newswire_topics_001](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/wordanddoc2vec/demo_Reuters_newswire_topics_001.ipynb)~~
* Kaggle notebook
  * [Calc vectors of docs and words simultaneously](https://www.kaggle.com/wordroid/calc-vectors-of-docs-and-words-simultaneously)
  * ~~[WordAndDoc2vec](https://www.kaggle.com/wordroid/wordanddoc2vec-with-reuters-newswire-topics)~~
  * [How to use "Dataset Reuters newswire topics"](https://www.kaggle.com/wordroid/how-to-use-dataset-reuters-newswire-topics)
  * [How to use "Dataset Reuters newswire topics" (2)](https://www.kaggle.com/wordroid/how-to-use-dataset-reuters-newswire-topics-2)

## demo : Anime Recommendations Database
* Kaggle dataset [Anime Recommendations Database](https://www.kaggle.com/CooperUnion/anime-recommendations-database)
* Kaggle notebook
  * [wd2v preparation](https://www.kaggle.com/wordroid/wd2v-preparation-omit-no-rated-no-genre)
  * [wd2v-2 train](https://www.kaggle.com/wordroid/wd2v-2-train-omit-no-rated-no-genre)
  * [wd2v-2 result](https://www.kaggle.com/wordroid/wd2v-2-result-omit-no-rated-no-genre)
<p><br/><br/></p>

# No Negative Sampling
You can use this class **when number of column is low**.  

## sample data
* kaggle notebook : [memo WordAndDoc2vec_lowcol](https://www.kaggle.com/wordroid/memo-wordanddoc2vec-lowcol)
* ~~[demo_sample_data_003_lowcol200](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/wordanddoc2vec/demo_sample_data_003_lowcol200/demo_sample_data_003_lowcol200.md)~~
  * low col length (col length 200)
  * num_features=3
  * WD2vec
  * kaggle notebook : ~~[WordAndDoc2vec lowcol 200](https://www.kaggle.com/wordroid/wordanddoc2vec-lowcol-200)~~
* ~~[demo_sample_data_003_lowcol200-num_features=2](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/wordanddoc2vec/demo_sample_data_003_lowcol200-num_features%3D2/demo_sample_data_003_lowcol200-num_features%3D2.md)~~
  * low col length (col length 200)
  * num_features=2
  * WD2vec
  * kaggle notebook : ~~[WordAndDoc2vec lowcol 200 (2 features)](https://www.kaggle.com/wordroid/wordanddoc2vec-lowcol-200-2-features)~~
* ~~[demo_sample_data_004_lowcol2000](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/wordanddoc2vec/demo_sample_data_003_lowcol2000.ipynb)~~
  * low col length (col length 2000)
  * kaggle notebook : ~~[WordAndDoc2vec lowcol 2000](https://www.kaggle.com/wordroid/wordanddoc2vec-lowcol-2000)~~

## 2020 Kaggle Machine Learning & Data Science Survey
* kaggle notebook : [memo WordAndDoc2vec_lowcol 2020 Kaggle MLDS Survey](https://www.kaggle.com/wordroid/memo-wordanddoc2vec-lowcol-2020-kaggle-mlds-survey)

## Actual Survey Data
* kaggle notebook : [memo WordAndDoc2vec_lowcol Actual Survey Data](https://www.kaggle.com/wordroid/memo-wordanddoc2vec-lowcol-actual-survey-data)(private)
<p><br/><br/></p>

# TF-IDF (SMART)
* demo using [Anime Recommendations Database](https://www.kaggle.com/CooperUnion/anime-recommendations-database) (Kaggle dataset)
  * [Recommendations using topic modeling](https://www.kaggle.com/wordroid/recommendations-using-topic-modeling)
  * [Love Live!, Bungou Stray Dogs, Evangelion, Saenai](https://www.kaggle.com/wordroid/love-live-bungou-stray-dogs-evangelion-saenai)
  * [Anime similar to Spirited Away (千と千尋の神隠し)](https://www.kaggle.com/wordroid/anime-similar-to-spirited-away)
  * Pre-Processing Data
    * [create tfidf of anime side](https://www.kaggle.com/wordroid/create-tfidf-of-anime-side)
    * [create tfidf of user side](https://www.kaggle.com/wordroid/create-tfidf-of-user-side-another-way)
  * Related Notebooks
    * [Load and Confirm tfidf of anime side](https://www.kaggle.com/wordroid/load-and-confirm-tfidf-of-anime-side)
    * [Load and Confirm tfidf of user side](https://www.kaggle.com/wordroid/load-and-confirm-tfidf-of-user-side)

