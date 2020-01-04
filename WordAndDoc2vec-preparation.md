You need to create the following objects in advance.
* corpus_csr (scipy.sparse.csr_matrix)
* word_dic (instance of gensim.corpora.dictionary.Dictionary)
* doc_dic (instance of gensim.corpora.dictionary.Dictionary)

[preparation sample program using Reuters newswire topics](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/lib/feature_eng/demo/preparation_001.ipynb)

## doc_seq
doc_seq is just a sequence that returns a list of word.
```python
>>> doc_seq[0]
['mcgrath',
 'rentcorp',
 'said',
 'as',
 'a',
 'result',
 'of',
 'its',
 'december',
 'acquisition',
 'of',
 'space',
 'co',
 'it',
 'expects',
 'earnings',
...
```
doc_seq is referenced as follows:  
(we explain 'doc_dic' later)
```python
>>> doc_seq[doc_dic.token2id['d1']]
['mcgrath',
 'rentcorp',
 'said',
 'as',
 'a',
 'result',
 'of',
 'its',
 'december',
 'acquisition',
 'of',
 'space',
 'co',
 'it',
 'expects',
 'earnings',
...
```

Suppose that you have the following pandas DataFrame data, you can define classes.
<table border="1" class="dataframe">
  <thead>
    <tr>
      <th></th>
      <th>c1</th>
      <th>c2</th>
      <th>c3</th>
      <th>c4</th>
      <th>c5</th>
      <th>c6</th>
      <th>c7</th>
      <th>c8</th>
      <th>c9</th>
      <th>c10</th>
      <th>...</th>
      <th>c1991</th>
      <th>c1992</th>
      <th>c1993</th>
      <th>c1994</th>
      <th>c1995</th>
      <th>c1996</th>
      <th>c1997</th>
      <th>c1998</th>
      <th>c1999</th>
      <th>c2000</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>r1</th>
      <td>0</td>
      <td>1</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>...</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>1</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
    </tr>
    <tr>
      <th>r2</th>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>1</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>...</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>1</td>
      <td>0</td>
    </tr>
    <tr>
      <th>r3</th>
      <td>1</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>1</td>
      <td>0</td>
      <td>0</td>
      <td>...</td>
      <td>0</td>
      <td>1</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
    </tr>
    <tr>
      <th>r4</th>
      <td>1</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>1</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>1</td>
      <td>0</td>
      <td>...</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>1</td>
    </tr>
    <tr>
      <th>r5</th>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>1</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>...</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>1</td>
      <td>0</td>
      <td>1</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
    </tr>
  </tbody>
</table>

```python
from collections.abc import Sequence

class DocSeq(Sequence):
    '''
    doc_dic  : doc_name (unique)
    word_dic : index=0 must be a place holder.
    '''
    def __init__(self, df):
        self.df = df
        self.cols = self.df.columns.values
        self.doc_dic = gensim.corpora.Dictionary([df.index.values.tolist()], prune_at=None)
        
        '''
        index=0 must be a place holder.
        '''
        self.word_dic = gensim.corpora.Dictionary([['PH_DUMMY']], prune_at=None)
        
        self.word_dic.add_documents([list(self.cols)], prune_at=None)
    
    def __getitem__(self, idx):
        return self._get(idx)
    
    def _get(self, idx):
        try:
            ebid = self.doc_dic[idx]
        except KeyError:
            raise IndexError
        irow = self.df.loc[ebid]
        res = []
        for icol in self.cols:
            if irow[icol] == 1:
                res.append(icol)
        return res
    
    def __len__(self):
        return self.df.shape[0]

doc_seq = DocSeq(X_df)
wd2v = WordAndDoc2vec(doc_seq, doc_seq.word_dic, doc_seq.doc_dic, logging=False)
```
In this class, we create word_dic and doc_dic at the same time.  
see [demo_sample_data_001](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/lib/feature_eng/demo/demo_sample_data_001.ipynb)

## word_dic
Word_dic is just an instance of gensim.corpora.dictionary.Dictionary.

```python
>>> word_index2 = dict([(k, v+3) for k, v in word_index.items()])
>>> word_dic = gensim.corpora.Dictionary([['<PH_DUMMY>',],], prune_at=None)
>>> word_dic.token2id.update(word_index2)
>>> word_dic[27595]
'mcgrath'
>>> word_dic[4]
'the'
>>> word_dic[0]
'<PH_DUMMY>'
```
Be sure to encode index 0 as a placeholder.

## doc_dic
Doc_dic is just an instance of gensim.corpora.dictionary.Dictionary.

```python
doc_dic = gensim.corpora.Dictionary(prune_at=None)
doc_dic.token2id.update(dict([('d'+str(ee+1), ee) for ee in range(len(doc))]))
```

```python
>>> list(doc_dic.token2id.keys())[:5]
['d1', 'd2', 'd3', 'd4', 'd5']
```