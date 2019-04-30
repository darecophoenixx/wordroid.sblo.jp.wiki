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

## quick start with iris
```python
sobj_init = som.SimpleSOM((20, 30), initialization_func='linear')
sobj = som.sksom((20, 30), init_K=sobj_init.K.copy(), r=1.5, it=1500, verbose=2)
sobj.fit(X_sc)
```
![](http://yunopon.sakura.ne.jp/sblo_files/wordroid/image/ttt00128.png)


* quick start
* train
* predict
* predict_proba
* 'r' and 'gamma'
* form='sphere'
* early_stopping
* prepare initial landmarks



# quick start with iris
```python
sobj_init = som.SimpleSOM((20, 30), initialization_func='linear')
sobj = som.sksom((20, 30), init_K=sobj_init.K.copy(), r=1.5, it=1500, verbose=2)
sobj.fit(X_sc)
```

# train

# predict

# predict_proba

# prepare initial landmarks
## linear landmarks
## random landmarks
