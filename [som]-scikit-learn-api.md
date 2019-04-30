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
* [predict](#predict)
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

If you want to change the parameter and fit it, please do as follows.
```python
sobj.verbose = 2
sobj.r = (1.0, 0.5)
sobj.it = 1500
sobj.early_stopping = (5, 1.0e-5)

sobj.fit(X_sc)
```

# predict
'labels_' is a number assigned to each landmark (cell).
```python
>>> sobj.labels_
array([  0,   1,   2,   3,   4,   5,   6,   7,   8,   9,  10,  11,  12,
        13,  14,  15,  16,  17,  18,  19,  20,  21,  22,  23,  24,  25,
        26,  27,  28,  29,  30,  31,  32,  33,  34,  35,  36,  37,  38,
        39,  40,  41,  42,  43,  44,  45,  46,  47,  48,  49,  50,  51,
        52,  53,  54,  55,  56,  57,  58,  59,  60,  61,  62,  63,  64,
        65,  66,  67,  68,  69,  70,  71,  72,  73,  74,  75,  76,  77,
        78,  79,  80,  81,  82,  83,  84,  85,  86,  87,  88,  89,  90,
        91,  92,  93,  94,  95,  96,  97,  98,  99, 100, 101, 102, 103,
       104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116,
       117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128, 129,
       ...
```

'predict(X)' returns the nearest labels of input.
```python
>>> sobj.landmarks_[:10]
array([[-1.77355618, -0.20247989, -1.41455076, -1.36173539],
       [-1.72667287, -0.19810432, -1.4076275 , -1.3615098 ],
       [-1.58008529, -0.23560305, -1.38556268, -1.34186411],
       [-1.4416722 , -0.59512265, -1.36266652, -1.26855371],
       [-1.49881355, -1.20226273, -1.36435341, -1.19910916],
       [-1.53659898, -1.54136721, -1.30573462, -1.12025789],
       [-1.39753501, -1.63422262, -0.9698313 , -0.83284026],
       [-1.15871522, -1.65781462, -0.46283428, -0.41671465],
       [-1.0664315 , -1.73238189, -0.27612772, -0.27721533],
       [-1.01004347, -1.89594827, -0.20875217, -0.24785183]])

>>> sobj.predict(sobj.landmarks_[:30])
array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9], dtype=int32)

>>> sobj.predict(X_sc)
array([393,  94, 211,  90, 391, 512, 270, 303,   0, 153, 515, 301,  62,
         0, 572, 570, 512, 393, 575, 450, 427, 452, 390, 277, 300, 125,
       305, 424, 395, 181, 122, 397, 540, 570, 153, 214, 487, 153,  30,
       303, 362,   5, 180, 336, 480,  63, 480, 180, 484, 244, 588, 555,
       588,  42, 263, 255, 584,  38, 291, 191,  10, 405,  18, 318, 280,
       527, 344, 166,  21,  16, 493, 228,  53, 169, 290, 497, 293, 354,
       347, 130,  71, 101, 166, 143, 343, 581, 528,  80, 371,  45, 104,
       436, 107,   8, 163, 431, 283, 259,  98, 224, 592,  28, 476, 266,
       329, 539,  13, 448, 179, 597, 530, 207, 389,  26,  89, 532, 413,
       599, 509,  21, 535,  29, 509, 176, 595, 537, 205, 410, 268, 417,
       449, 599, 269, 202, 113, 539, 592, 442, 409, 474, 534, 504,  28,
       565, 594, 359, 116, 356, 591, 409], dtype=int32)
```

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
