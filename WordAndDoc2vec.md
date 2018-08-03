now under constructing

now under constructing

# Our Goal
We often want to simultaneously obtain the feature vector of the user and purchased item. A similar example is the feature vector of the document and words contained in that document. In such a case, using dimensionality reduction is one solution.  
[Various dimensionality reduction](https://www.kaggle.com/wordroid/various-dimensionality-reduction)

We challenge to simultaneously obtain feature vectors of the row side and the column side (like documents and words).

This method is based on the idea of word2vec.

# Overview

# Require
* gensim
* keras

# Tutorials

## preparation
You need to create the following objects in advance.
* doc_seq (instance of DocSeq)
* word_dic (instance of gensim.corpora.dictionary.Dictionary)
* doc_dic (instance of gensim.corpora.dictionary.Dictionary)

## train
Create an instance of WordAndDoc2vec as follows.
```python
wd2v = WordAndDoc2vec(doc_seq, word_dic, doc_dic, logging=False)
```

create a model  
(num_features is the number of dimensions of the vector you want to find)
```python
wd2v.make_model(num_features=100)
```

train
```python
wd2v.train(epochs=50, verbose=0)
```
