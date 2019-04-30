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
* [train](#train)
* predict
* predict_proba
* ['r' and 'gamma'](#r-and-gamma)
* form='sphere'
* early_stopping
* [prepare initial landmarks](#prepare-initial-landmarks)

# quick start with iris
Kaggle kernel: [som and scikit-learn api](https://www.kaggle.com/wordroid/som-and-scikit-learn-api)  
github: [demo_iris_002](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/som/demo_iris_002.ipynb) or [nbviewer](https://nbviewer.jupyter.org/github/darecophoenixx/wordroid.sblo.jp/blob/master/demo/som/demo_iris_002.ipynb)

```python
sobj_init = som.SimpleSOM((20, 30), initialization_func='linear')
sobj = som.sksom((20, 30), init_K=sobj_init.K.copy(), r=1.5, it=1500, verbose=2)
sobj.fit(X_sc)
```
![](http://yunopon.sakura.ne.jp/sblo_files/wordroid/image/ttt00128.png)

<img src="http://yunopon.sakura.ne.jp/sblo_files/wordroid/image/ttt00127.png" width="250">

# train
train som map
```python
sobj.fit(X_sc)
```

If you want to change the parameter and execute it, please do as follows.
```python
sobj.verbose = 2
sobj.r = (1.0, 0.5)
sobj.it = 1500
sobj.early_stopping = (5, 1.0e-5)

sobj.fit(X_sc)
```

# predict

# predict_proba

# 'r' and 'gamma'
You don't have to take care about gamma. 'r' is a radius of the training area in som-algorithm.
```python
gamma = 1.0 / (2.0 * r**2)
```

If r is set to None, decreases from min(kshape) to one during training.  
(e.g.) kshape = (20, 30): r decreases from 20 to 1
```python
sobj = som.sksom((20, 30), init_K=sobj_init.K.copy(), r=None)
```

If r is set to a atomic number, r does not change during training.
```python
sobj = som.sksom((20, 30), init_K=sobj_init.K.copy(), r=1.5)
```

If r is set to a sequence, r decreases from r[0] to r[1] during training.  
```python
sobj = som.sksom((20, 30), init_K=sobj_init.K.copy(), r=(1.5, 1.0))
```

# prepare initial landmarks
## linear landmarks
[prepare initial landmarks (linear)](https://www.kaggle.com/wordroid/som-and-scikit-learn-api#prepare-initial-landmarks-(linear))  
![](http://yunopon.sakura.ne.jp/sblo_files/wordroid/image/ttt00130.png)

## random landmarks
[prepare initial landmarks (random)](https://www.kaggle.com/wordroid/som-and-scikit-learn-api#prepare-initial-landmarks-(random))  
![](http://yunopon.sakura.ne.jp/sblo_files/wordroid/image/ttt00129.png)
