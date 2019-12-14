source -> https://github.com/darecophoenixx/wordroid.sblo.jp/tree/master/lib/feature_eng

# Overview
We often want to simultaneously obtain the feature vector of the user and purchased item. A similar example is the feature vector of the document and words contained in that document. In such a case, using dimensionality reduction is one solution.  
Kaggle kernel -> [Various dimensionality reduction](https://www.kaggle.com/wordroid/various-dimensionality-reduction)

WordAndDoc2vec simultaneously calculates feature vectors of the row side and the column side (like marketing data such as users and purchased items or data such as documents and words).  

This methodology is based on the idea of word2vec. It is truly a wonderful idea.

[demo](https://github.com/darecophoenixx/wordroid.sblo.jp/wiki/WordAndDoc2vec-demos)

# Require
* gensim
* keras

# Tutorials

## preparation
You need to create the following objects in advance.
* doc_seq (sequence : sentences like gensim)
* word_dic (instance of gensim.corpora.dictionary.Dictionary)
* doc_dic (instance of gensim.corpora.dictionary.Dictionary)

see [WordAndDoc2vec preparation](https://github.com/darecophoenixx/wordroid.sblo.jp/wiki/WordAndDoc2vec-preparation)

## train
create an instance of WordAndDoc2vec as follows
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

## get feature vectors
column side
```python
wgt_col = wd2v.wgt_col
```
![](http://yunopon.sakura.ne.jp/sblo_files/wordroid/image/ttt00044.png)

row side
```python
wgt_row = wd2v.wgt_row
```
![](http://yunopon.sakura.ne.jp/sblo_files/wordroid/image/ttt00045.png)

see [demo_sample_data_002](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/lib/feature_eng/demo/demo_sample_data_002.ipynb) ([nbviewer](https://nbviewer.jupyter.org/github/darecophoenixx/wordroid.sblo.jp/blob/master/lib/feature_eng/demo/demo_sample_data_002.ipynb))

## similarity
(see [demo_Reuters_newswire_topics_001](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/lib/feature_eng/demo/demo_Reuters_newswire_topics_001.ipynb) ([nbviewer](https://nbviewer.jupyter.org/github/darecophoenixx/wordroid.sblo.jp/blob/master/lib/feature_eng/demo/demo_Reuters_newswire_topics_001.ipynb)))

get WordAndDocSimilarity instance
```python
sim = wd2v.sim
```

document 'd1' is
```
mcgrath rentcorp said as a result of its december acquisition of space co it expects earnings per share in 1987 of 1 15 to 1 30 dlrs per share up from 70 cts in 1986 the company said pretax net should rise to nine to 10 mln dlrs from six mln dlrs in 1986 and rental operation revenues to 19 to 22 mln dlrs from 12 5 mln dlrs it said cash flow per share this year should be 2 50 to three dlrs reuter 3
```

get feature vector of document 'd1'
```python
>>> query = sim.sim_row.index[sim.row_dic.token2id['d1']]
>>> query
array([-0.00145598,  0.10637893, -0.12178744,  0.0511283 , -0.03730572,
        0.18592931, -0.01872328, -0.00670979,  0.10408127,  0.01673153,
       -0.14180516, -0.17691217,  0.10259704,  0.0463693 , -0.15108474,
       -0.1183277 , -0.06282213, -0.03291653, -0.0889015 ,  0.08127014,
        0.05674594, -0.11154894,  0.13494979,  0.09328972, -0.05811135,
       -0.1175853 , -0.044901  ,  0.01360111, -0.048029  , -0.04805651,
       -0.12621473, -0.17540795, -0.14087237,  0.02106971,  0.11723787,
        0.13082072,  0.21402322, -0.19243687, -0.00415428, -0.10437682,
       -0.04014618,  0.0072426 , -0.03705163,  0.04295271,  0.00547049,
       -0.05178077, -0.04305869, -0.05638608,  0.14683317,  0.09342626,
        0.0174206 ,  0.06146245,  0.20659196, -0.10553887, -0.15106726,
       -0.15048751,  0.06213692,  0.19321555,  0.05088316,  0.0502626 ,
        0.0814086 ,  0.11363123,  0.18453427, -0.04094527, -0.19585042,
        0.07308935,  0.02514921,  0.09762814, -0.01961414, -0.10518127,
       -0.0003709 , -0.08181924, -0.09869114,  0.05070428, -0.13978237,
        0.05451589, -0.00707218, -0.11667874, -0.11494298,  0.01839655,
       -0.01245379, -0.00972528,  0.04930629, -0.08905242,  0.16862544,
        0.0665014 , -0.0792267 , -0.10725929,  0.08036014,  0.10211518,
        0.13415165,  0.00854581, -0.00405438, -0.22658536, -0.01502047,
        0.12422916], dtype=float32)
```

get words that are highly correlated with this document ('d1')
```python
>>> sim.get_sim_bycol(query, num_best=10)
[('rentcorp', 0.8822041749954224),
 ('mcgrath', 0.8816384077072144),
 ('operations', 0.7772080898284912),
 ('earnings', 0.751869797706604),
 ('operating', 0.7514611482620239),
 ('results', 0.750048041343689),
 ('gain', 0.7422263026237488),
 ('name', 0.7419929504394531),
 ('dlrs', 0.7370033264160156),
 ('restated', 0.7304490804672241)]
```

get documents that are highly correlated with this document ('d1').
```python
>>> sim.get_sim_byrow(query, num_best=10)
[('d1', 1.0),
 ('d9302', 0.7734317779541016),
 ('d54', 0.7637597322463989),
 ('d7985', 0.763381838798523),
 ('d5489', 0.7542403936386108),
 ('d11136', 0.7518569231033325),
 ('d1468', 0.7506330609321594),
 ('d2007', 0.7488575577735901),
 ('d3341', 0.7485907673835754),
 ('d9165', 0.7485580444335938)]

 >>> ' '.join([word_dic[ee] for ee in doc[sim.row_dic.token2id['d9302']]])
 'cardinal industries inc said it restated earnings for the first nine months of 1986 to 235 000 dlrs or nine cts per share from 485 000 dlrs or 18 cts reported previously due to the failure of an automated accounting system installed in mid year and replaced in the fourth quarter the company said its reliance segment sustained a significant operating loss for the full year 1986 due to the accounting problems and increased promotional and advertising expenses for the full year it said it earned 284 000 dlrs or 10 cts a share up from 271 000 dlrs or 10 cts in 1985 cardinal industries said revenues for the year were 30 7 mln dlrs up from 23 0 mln dlrs in 1985 the company said for the first quarter of 1987 earnings were about 48 000 dlrs up from 13 000 dlrs or nil per share in the year ago period the year ago first quarter earnings however have been restated from 101 000 dlrs or four cts per share it said sales for the first quarter were about 8 363 000 dlrs up from 6 636 000 dlrs for the first half of 1986 the company said it restated earnings to 141 000 dlrs or five cts per share from 340 000 dlrs or 12 cts per share reported previously reuter 3'
```

# When number of column is low
You can use ``lowcol``.

```python
from feature_eng import lowcols

wd2v = lowcols.WD2vec(X_df)
num_features = 2
wd2v.make_model(num_user=X_df.shape[0], num_product=NN_word, num_features=num_features)
wd2v.train(epochs=50, batch_size=32, verbose=2)
```

show [demo_sample_data_003_lowcol200](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/wordanddoc2vec/demo_sample_data_003_lowcol200-num_features%3D2/demo_sample_data_003_lowcol200-num_features%3D2.md)