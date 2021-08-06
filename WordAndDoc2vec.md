source -> https://github.com/darecophoenixx/wordroid.sblo.jp/tree/master/lib/feature_eng

# Overview
We often want to simultaneously obtain the feature vector of the user and purchased item. A similar example is the feature vector of the document and words contained in that document. In such a case, using dimensionality reduction is one solution.  
Kaggle kernel -> [Various dimensionality reduction](https://www.kaggle.com/wordroid/various-dimensionality-reduction)

WordAndDoc2vec simultaneously calculates feature vectors of the row side and the column side (like marketing data such as users and purchased items or data such as documents and words).  

This methodology is based on the idea of word2vec. It is truly a wonderful idea.

[demo](https://github.com/darecophoenixx/wordroid.sblo.jp/wiki/WordAndDoc2vec-demos)
<p><br/><br/></p>

# Require
* gensim
* keras
<p><br/><br/></p>

# Tutorials

## preparation
You need to create the following objects in advance.
* corpus_csr (scipy.sparse.csr_matrix)
* word_dic (instance of gensim.corpora.dictionary.Dictionary)
* doc_dic (instance of gensim.corpora.dictionary.Dictionary)

see [WordAndDoc2vec preparation](https://github.com/darecophoenixx/wordroid.sblo.jp/wiki/WordAndDoc2vec-preparation)

## train
create an instance of WordAndDoc2vec as follows
```python
wd2v = WordAndDoc2vec(corpus_csr, word_dic, doc_dic)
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

see [demo_sample_data_002](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/wordanddoc2vec/demo3_sample_data_002/demo3_sample_data_002.md)

## similarity
(see [demo_Reuters_newswire_topics_001](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/lib/feature_eng/demo/demo_Reuters_newswire_topics_001.ipynb) ([nbviewer](https://nbviewer.jupyter.org/github/darecophoenixx/wordroid.sblo.jp/blob/master/lib/feature_eng/demo/demo_Reuters_newswire_topics_001.ipynb)))

get WordAndDocSimilarity instance
```python
sim = wd2v.sim
```

## by document
document 'd1' is
```
mcgrath rentcorp said as a result of its december acquisition of space co it expects earnings per share in 1987 of 1 15 to 1 30 dlrs per share up from 70 cts in 1986 the company said pretax net should rise to nine to 10 mln dlrs from six mln dlrs in 1986 and rental operation revenues to 19 to 22 mln dlrs from 12 5 mln dlrs it said cash flow per share this year should be 2 50 to three dlrs reuter 3
```

get feature vector of document 'd1'
```python
>>> doc_name = 'd1'
>>> query = sim.get_fet_byrow(doc_name)
>>> query
array([ 0.31336293, -0.06484391, -0.23321326,  0.36519414, -0.25941163,
       -0.04505033, -0.0478741 ,  0.49288592,  0.18865015,  0.28461912,
        0.22441185, -0.08904947, -0.31154013,  0.01543916, -0.11273377,
       -0.2438573 , -0.205048  , -0.09314027, -0.29657567,  0.07454426,
       -0.22033168,  0.10749347,  0.3754357 , -0.330475  , -0.01908889,
        0.15202399,  0.22596821,  0.23604466,  0.14932516, -0.17554902,
       -0.18156224, -0.02773277,  0.13591626,  0.06178566, -0.08714228,
        0.15330097, -0.10073314, -0.16704366, -0.4682995 ,  0.52300626,
       -0.4230618 ,  0.29666537, -0.35266018, -0.37327754, -0.23606187,
        0.4386544 ,  0.23893197, -0.22749583,  0.15296297,  0.21512365,
       -0.06988221, -0.13774438,  0.15606727,  0.27395234, -0.24990287,
        0.25765428,  0.04941302,  0.2334567 ,  0.2500944 , -0.3941286 ,
        0.22214961, -0.17440233, -0.44667542, -0.02424703,  0.13876724,
        0.34216753, -0.15460822,  0.1539656 , -0.29588777,  0.20137085,
        0.31991535,  0.04565429, -0.04009445, -0.30484787, -0.28499913,
        0.051944  , -0.1713667 , -0.2192046 , -0.46878964,  0.04565923,
       -0.21514912, -0.16234994,  0.02363838, -0.01064966,  0.21852954,
        0.18115276, -0.41258052, -0.04264447,  0.12007016,  0.08094525,
       -0.09218528, -0.12094107, -0.32799414, -0.30790812, -0.01352936,
        0.13572592,  0.46528536, -0.12620252, -0.26058853, -0.11390999],
      dtype=float32)
```

get documents that are highly correlated with this document ('d1').
<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>0</th>
      <th>1</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>d1</td>
      <td>1.000000</td>
    </tr>
    <tr>
      <th>7984</th>
      <td>d7985</td>
      <td>0.913433</td>
    </tr>
    <tr>
      <th>9301</th>
      <td>d9302</td>
      <td>0.912171</td>
    </tr>
    <tr>
      <th>2607</th>
      <td>d2608</td>
      <td>0.910494</td>
    </tr>
    <tr>
      <th>11135</th>
      <td>d11136</td>
      <td>0.910339</td>
    </tr>
    <tr>
      <th>...</th>
      <td>...</td>
      <td>...</td>
    </tr>
    <tr>
      <th>2538</th>
      <td>d2539</td>
      <td>0.151967</td>
    </tr>
    <tr>
      <th>4767</th>
      <td>d4768</td>
      <td>0.127618</td>
    </tr>
    <tr>
      <th>1717</th>
      <td>d1718</td>
      <td>0.125358</td>
    </tr>
    <tr>
      <th>5082</th>
      <td>d5083</td>
      <td>0.117227</td>
    </tr>
    <tr>
      <th>9623</th>
      <td>d9624</td>
      <td>0.000356</td>
    </tr>
  </tbody>
</table>
<p>11228 rows × 2 columns</p>
</div>


get words that are highly correlated with this document ('d1')
<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>0</th>
      <th>1</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>186</th>
      <td>earnings</td>
      <td>0.898226</td>
    </tr>
    <tr>
      <th>0</th>
      <td>&lt;PH&gt;</td>
      <td>0.892148</td>
    </tr>
    <tr>
      <th>280</th>
      <td>assets</td>
      <td>0.879881</td>
    </tr>
    <tr>
      <th>98</th>
      <td>quarter</td>
      <td>0.877694</td>
    </tr>
    <tr>
      <th>49</th>
      <td>company</td>
      <td>0.876967</td>
    </tr>
    <tr>
      <th>...</th>
      <td>...</td>
      <td>...</td>
    </tr>
    <tr>
      <th>3</th>
      <td>&lt;WORD_id0&gt;</td>
      <td>0.000085</td>
    </tr>
    <tr>
      <th>30982</th>
      <td>northerly</td>
      <td>0.000083</td>
    </tr>
    <tr>
      <th>1</th>
      <td>&lt;$$$&gt;</td>
      <td>0.000067</td>
    </tr>
    <tr>
      <th>12</th>
      <td>3</td>
      <td>0.000064</td>
    </tr>
    <tr>
      <th>17</th>
      <td>reuter</td>
      <td>0.000061</td>
    </tr>
  </tbody>
</table>
<p>30983 rows × 2 columns</p>
</div>

## by word
```python
word_name = 'mcgrath'
```


```python
query = sim.get_fet_bycol(word_name)
query
```




    array([ 0.5856978 ,  1.1268972 , -1.2091253 ,  1.2114861 , -1.3502051 ,
            0.0449835 , -0.6338259 ,  1.8667669 ,  0.03231834,  0.7004435 ,
            0.48700827, -0.21060197, -0.64887893, -0.43611956,  0.4888768 ,
           -0.56873083, -0.4196031 , -0.4125401 ,  0.20348512, -0.03757181,
           -1.0257448 ,  0.6130526 ,  0.84729034, -0.8375142 ,  1.0306066 ,
            0.50246054,  0.22513278,  0.3671062 ,  0.32472876, -0.9517132 ,
            0.4691683 , -0.7422184 ,  0.9677099 ,  0.5343986 ,  0.14531022,
            0.48309848, -0.3566902 , -0.6483284 , -1.1608328 ,  1.3369402 ,
           -1.3395431 ,  1.6334052 , -1.339246  , -0.884484  , -0.5459023 ,
            0.75971943,  1.9922681 , -0.6616107 ,  0.6232877 ,  0.8148855 ,
           -0.5352607 , -0.08345966,  0.4935932 ,  0.19920702, -0.5270585 ,
            1.0831476 ,  0.12707809,  0.4573013 ,  0.31402674, -0.7882448 ,
            1.1483185 , -0.19451992, -0.8867113 ,  0.5467837 ,  1.1943681 ,
            0.8195018 , -1.4517266 ,  0.09100854, -1.097881  ,  0.88294274,
            1.0121627 ,  0.53762543,  0.16712956, -1.0960618 , -1.0687724 ,
            0.45168692, -0.7518415 , -0.5729375 , -1.4860383 ,  0.46247125,
           -0.94403887, -0.6460108 ,  0.265605  ,  0.48613906,  1.037386  ,
           -0.9523329 , -1.5459797 ,  0.00438171, -0.04002303, -0.03405311,
            0.18715006, -1.4936957 , -0.90726024, -1.2789017 , -0.69943345,
            0.10859226,  1.1845968 , -0.5428223 , -1.629032  ,  0.63129365],
          dtype=float32)


```python
df.sort_values(1, ascending=False).head(20)
```


<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>0</th>
      <th>1</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>d1</td>
      <td>0.168451</td>
    </tr>
    <tr>
      <th>4143</th>
      <td>d4144</td>
      <td>0.102273</td>
    </tr>
    <tr>
      <th>2754</th>
      <td>d2755</td>
      <td>0.100884</td>
    </tr>
    <tr>
      <th>8263</th>
      <td>d8264</td>
      <td>0.093962</td>
    </tr>
    <tr>
      <th>9986</th>
      <td>d9987</td>
      <td>0.092922</td>
    </tr>
    <tr>
      <th>5185</th>
      <td>d5186</td>
      <td>0.091893</td>
    </tr>
    <tr>
      <th>2556</th>
      <td>d2557</td>
      <td>0.091070</td>
    </tr>
    <tr>
      <th>1357</th>
      <td>d1358</td>
      <td>0.091059</td>
    </tr>
    <tr>
      <th>976</th>
      <td>d977</td>
      <td>0.090497</td>
    </tr>
    <tr>
      <th>7290</th>
      <td>d7291</td>
      <td>0.090195</td>
    </tr>
    <tr>
      <th>2948</th>
      <td>d2949</td>
      <td>0.090195</td>
    </tr>
    <tr>
      <th>11135</th>
      <td>d11136</td>
      <td>0.089455</td>
    </tr>
    <tr>
      <th>3809</th>
      <td>d3810</td>
      <td>0.089232</td>
    </tr>
    <tr>
      <th>11098</th>
      <td>d11099</td>
      <td>0.088762</td>
    </tr>
    <tr>
      <th>8790</th>
      <td>d8791</td>
      <td>0.088464</td>
    </tr>
    <tr>
      <th>2186</th>
      <td>d2187</td>
      <td>0.087860</td>
    </tr>
    <tr>
      <th>10056</th>
      <td>d10057</td>
      <td>0.087663</td>
    </tr>
    <tr>
      <th>4711</th>
      <td>d4712</td>
      <td>0.087276</td>
    </tr>
    <tr>
      <th>2580</th>
      <td>d2581</td>
      <td>0.087179</td>
    </tr>
    <tr>
      <th>3869</th>
      <td>d3870</td>
      <td>0.087089</td>
    </tr>
  </tbody>
</table>
</div>

```python
df.sort_values(1, ascending=False).head(20)
```




<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>0</th>
      <th>1</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>27595</th>
      <td>mcgrath</td>
      <td>1.000001</td>
    </tr>
    <tr>
      <th>28842</th>
      <td>rentcorp</td>
      <td>0.667098</td>
    </tr>
    <tr>
      <th>4579</th>
      <td>rental</td>
      <td>0.147452</td>
    </tr>
    <tr>
      <th>1259</th>
      <td>estate</td>
      <td>0.093350</td>
    </tr>
    <tr>
      <th>1974</th>
      <td>reflects</td>
      <td>0.092213</td>
    </tr>
    <tr>
      <th>504</th>
      <td>revenues</td>
      <td>0.092071</td>
    </tr>
    <tr>
      <th>703</th>
      <td>insurance</td>
      <td>0.089724</td>
    </tr>
    <tr>
      <th>280</th>
      <td>assets</td>
      <td>0.088977</td>
    </tr>
    <tr>
      <th>1169</th>
      <td>expenses</td>
      <td>0.088739</td>
    </tr>
    <tr>
      <th>211</th>
      <td>sale</td>
      <td>0.086360</td>
    </tr>
    <tr>
      <th>2647</th>
      <td>disposal</td>
      <td>0.085604</td>
    </tr>
    <tr>
      <th>2127</th>
      <td>reorganization</td>
      <td>0.084801</td>
    </tr>
    <tr>
      <th>186</th>
      <td>earnings</td>
      <td>0.084436</td>
    </tr>
    <tr>
      <th>220</th>
      <td>operations</td>
      <td>0.083070</td>
    </tr>
    <tr>
      <th>1123</th>
      <td>earned</td>
      <td>0.082410</td>
    </tr>
    <tr>
      <th>963</th>
      <td>related</td>
      <td>0.081806</td>
    </tr>
    <tr>
      <th>617</th>
      <td>preferred</td>
      <td>0.081730</td>
    </tr>
    <tr>
      <th>374</th>
      <td>operating</td>
      <td>0.081591</td>
    </tr>
    <tr>
      <th>685</th>
      <td>name</td>
      <td>0.081513</td>
    </tr>
    <tr>
      <th>728</th>
      <td>charge</td>
      <td>0.081104</td>
    </tr>
  </tbody>
</table>
</div>



<p><br/><br/></p>



# When number of column is low
You can use ``lowcol``.

```python
from feature_eng import lowcols

wd2v = lowcols.WD2vec(X_df)
num_features = 2
wd2v.make_model(num_features=num_features)
wd2v.train(epochs=50, batch_size=32, verbose=2)
```

show [demo_sample_data_003_lowcol200](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/wordanddoc2vec/demo_sample_data_003_lowcol200-num_features%3D2/demo_sample_data_003_lowcol200-num_features%3D2.md)