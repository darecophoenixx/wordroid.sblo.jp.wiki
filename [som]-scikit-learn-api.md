sksom is scikit-learn api for SimpleSOM. This class has method below  
* fit
* predict
* predict_proba

and attributes labels\_ too.

```python
som.sksom(kshape,
          form=None,
          init_K=None,
          r=None, gamma=None,
          alpha=1.0,
          it=5, early_stopping=(5, 1e-07),
          verbose=0, dtype=<class 'numpy.float64'>)
```

# Contents
* [quick start with iris](#quick-start-with-iris)
* train
* predict
* predict_proba
* 'r' and 'gamma'
* form='sphere'
* early_stopping
* prepare initial landmarks

# quick start with iris
Kaggle kernel: [[som] scikit-learn api](https://www.kaggle.com/wordroid/som-scikit-learn-api)  
github: [demo_iris_002](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/som/demo_iris_002.ipynb) or [nbviewer](https://nbviewer.jupyter.org/github/darecophoenixx/wordroid.sblo.jp/blob/master/demo/som/demo_iris_002.ipynb)

```python
sobj_init = som.SimpleSOM((20, 30), initialization_func='linear')
sobj = som.sksom((20, 30), init_K=sobj_init.K.copy(), r=1.5, it=1500, verbose=2)
sobj.fit(X_sc)
```
![](http://yunopon.sakura.ne.jp/sblo_files/wordroid/image/ttt00128.png)

<img src="http://yunopon.sakura.ne.jp/sblo_files/wordroid/image/ttt00127.png" width="250">

# train

# predict

# predict_proba

# prepare initial landmarks
## linear landmarks
## random landmarks
