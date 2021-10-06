Som is python implementation of self-organizing maps.  
It has
* fit
* predict

and attributes labels\_ too.

```python
sksom(kshape=(20, 30), init_K=None,
      initialization='linear',
      form=None,
      rand_stat=None,
      r1=None, r2=None,
      epochs=500,
      early_stopping=(5, 1.0e-7),
      batch_size=1024,
      loss='mae', optimizer=Adam(learning_rate=0.001),
      verbose=0)
```

# Contents
* [quick start with iris](#quick-start-with-iris)
* [train](#train)
* [predict](#predict)
* [predict_proba](#predict_proba)
* ['r' and 'gamma'](#r-and-gamma)
* [form='sphere'](#formsphere)
* [early_stopping](#early_stopping)
* [prepare initial landmarks](#prepare-initial-landmarks)
* [som gallery](#som-gallery)

# quick start with iris
Kaggle kernel: [som and scikit-learn api](https://www.kaggle.com/wordroid/som-and-scikit-learn-api)  
[som and scikit-learn api using GPU](https://www.kaggle.com/wordroid/som-and-scikit-learn-api-using-gpu)  
github: [demo_iris_002](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/som/demo_iris_002.ipynb) or [nbviewer](https://nbviewer.jupyter.org/github/darecophoenixx/wordroid.sblo.jp/blob/master/demo/som/demo_iris_002.ipynb)

```python
sobj_init = som.SimpleSOM((20, 30), initialization_func='linear') # prepare initial landmarks
sobj = som.sksom((20, 30), init_K=sobj_init.K.copy(), r=1.5, it=1500, verbose=2)
sobj.fit(X_sc)
```
![](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/img/ttt00128.png)

<p>
<a href="https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/img/ttt00127.png"><img src="https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/img/ttt00127.png" width="250"></a>
</p>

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

'predict(X)' returns the nearest labels of input X.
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

>>> sobj.predict(sobj.landmarks_[:10])
array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9], dtype=int32)
```

```python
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
'predict_proba()' returns probability array of shape = [n_query, n_landmarks].

```python
>>> sobj.predict_proba(sobj.landmarks_[:10])[:,:5]
array([[1.        , 0.99921379, 0.98628817, 0.90871321, 0.6815818 ],
       [0.99921379, 1.        , 0.99178157, 0.91701096, 0.68526367],
       [0.98628817, 0.99178157, 1.        , 0.94782986, 0.7160675 ],
       [0.90871321, 0.91701096, 0.94782986, 1.        , 0.87739153],
       [0.6815818 , 0.68526367, 0.7160675 , 0.87739153, 1.        ],
       [0.51360963, 0.51536968, 0.54229671, 0.72412903, 0.95716887],
       [0.3958732 , 0.39958255, 0.431381  , 0.60951957, 0.84453022],
       [0.22508666, 0.22952648, 0.25748486, 0.38557361, 0.54499996],
       [0.15806833, 0.16178331, 0.18443561, 0.28675535, 0.41946043],
       [0.11838124, 0.12136567, 0.13994971, 0.22847696, 0.35775143],
```

```python
>>> sobj.predict_proba(X_sc[:10])[:,:5]
array([[0.45093259, 0.46547644, 0.48713291, 0.35994236, 0.15531378],
       [0.86690558, 0.88471722, 0.93094867, 0.8971162 , 0.6365937 ],
       [0.85674135, 0.86845607, 0.88012229, 0.73752317, 0.43476081],
       [0.9374392 , 0.94636803, 0.95471177, 0.83931101, 0.54802451],
       [0.38865379, 0.39989049, 0.4108819 , 0.28323941, 0.11139015],
       [0.11020801, 0.11554061, 0.12324804, 0.07606215, 0.02217243],
       [0.67888379, 0.68662357, 0.68089542, 0.50625934, 0.24826553],
       [0.57561783, 0.59158943, 0.61575622, 0.47689153, 0.22794387],
       [0.98893786, 0.98884889, 0.98420177, 0.94799794, 0.75968544],
       [0.8357362 , 0.85372314, 0.89211477, 0.80674964, 0.5159384 ]])
```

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

# form='sphere'
By default, som is mapped to cells arranged in a two-dimensional plane. Therefore, the distance of each cell from A0 is as follows.

|-|A|B|C|D|E|...|
|:- |:- |:- |:- |:- |:- |:- |
|0|**A0**(0,0)|(0,1)->1|(0,2)->2|(0,3)->3|(0,4)->4|...|
|1|(1,0)->1|(1,1)->sqrt(2)|(1,2)->sqrt(5)|(1,3)|(1,4)|...|
|2|(2,0)->2|(2,1)->sqrt(5)|(2,2)->sqrt(8)|(2,3)|(2,4)|...|
|3|(3,0)->3|(3,1)->sqrt(10)|(3,2)|(3,3)|(3,4)->5|...|

When form is set to 'sphere', each cell is arranged to sphere surface.  
Please see [kaggle kernel](https://www.kaggle.com/wordroid/som-and-scikit-learn-api?scriptVersionId=13552170#sphere).  
<img src="https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/img/ttt00131.png" width="250">  
<img src="https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/img/ttt00132.png" width="250">  
<img src="https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/img/ttt00133.png" width="250">

# early_stopping
This stops learning when 'mean distance to closest landmark' does not decrease.  
By default, learning is interrupted when the decrease width being less than tol (=1.0e-7) counts 5 times.
```python
som.sksom(kshape,
          form=None,
          init_K=None,
          rand_stat=0,
          r=None, gamma=None,
          alpha=1.0,
          it=5, early_stopping=(5, 1e-07),
          verbose=0, dtype=<class 'numpy.float64'>)
```

# prepare initial landmarks
## linear landmarks
[prepare initial landmarks (linear)](https://www.kaggle.com/wordroid/som-and-scikit-learn-api#prepare-initial-landmarks-(linear))  
![](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/img/ttt00130.png)

## random landmarks
[prepare initial landmarks (random)](https://www.kaggle.com/wordroid/som-and-scikit-learn-api#prepare-initial-landmarks-(random))  
![](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/img/ttt00129.png)

# som gallery
## prepare initial landmarks (random)
https://www.kaggle.com/wordroid/som-and-scikit-learn-api#prepare-initial-landmarks-(random)  

<img src="http://yunopon.sakura.ne.jp/sblo_files/wordroid/image/ttt00129.png" width="350">[img](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/img/ttt00129.png)  

## prepare initial landmarks (linear)
https://www.kaggle.com/wordroid/som-and-scikit-learn-api#prepare-initial-landmarks-(linear)  

|img|src|
|:- |:-:|
|<img src="https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/img/ttt00130.png" width="350">|[img](http://yunopon.sakura.ne.jp/sblo_files/wordroid/image/ttt00130.png)|
|<img src="https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/img/ttt00134.png" width="350">|[img](http://yunopon.sakura.ne.jp/sblo_files/wordroid/image/ttt00134.png)|
|<img src="https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/img/ttt00135.png" width="350">|[img](http://yunopon.sakura.ne.jp/sblo_files/wordroid/image/ttt00135.png)|

## iris sksom
https://www.kaggle.com/wordroid/som-and-scikit-learn-api#sksom  

|img|src|
|:- |:-:|
|<img src="https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/img/ttt00136.png" width="350">|[img](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/img/ttt00136.png)|
|<img src="https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/img/ttt00137.png" width="350">|[img](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/img/ttt00137.png)|
|<img src="https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/img/ttt00138.png" width="350">|[img](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/img/ttt00138.png)|
|<img src="https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/img/ttt00139.png" width="350">|[img](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/img/ttt00139.png)|
|<img src="https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/img/ttt00140.png" width="350">|[img](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/img/ttt00140.png)|
|<img src="https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/img/ttt00141.png" width="350">|[img](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/img/ttt00141.png)|
|<img src="https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/img/ttt00142.png" width="350">|[img](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/img/ttt00142.png)|
|<img src="https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/img/ttt00143.png" width="350">|[img](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/img/ttt00143.png)|
|<img src="https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/img/ttt00144.png" width="350">|[img](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/img/ttt00144.png)|
|<img src="http://yunopon.sakura.ne.jp/sblo_files/wordroid/image/ttt00145.png" width="350">|[img](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/img/ttt00145.png)|

## moon data
https://www.kaggle.com/wordroid/som-and-scikit-learn-api#Moon-Data  

|img|src|
|:- |:-:|
|<img src="https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/img/ttt00146.png" width="350">|[img](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/img/ttt00146.png)|
|<img src="https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/img/ttt00147.png" width="350">|[img](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/img/ttt00147.png)|
|<img src="https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/img/ttt00148.png" width="350">|[img](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/img/ttt00148.png)|
|<img src="https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/img/ttt00149.png" width="350">|[img](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/img/ttt00149.png)|
|<img src="https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/img/ttt00150.png" width="350">|[img](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/img/ttt00150.png)|
|<img src="https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/img/ttt00151.png" width="350">|[img](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/img/ttt00151.png)|
|<img src="https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/img/ttt00152.png" width="350">|[img](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/img/ttt00152.png)|
|<img src="https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/img/ttt00153.png" width="350">|[img](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/img/ttt00153.png)|
|<img src="https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/img/ttt00154.png" width="350">|[img](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/img/ttt00154.png)|

## train from linear init
https://www.kaggle.com/wordroid/som-and-scikit-learn-api#train-from-linear-init

|img|src|
|:- |:-:|
|<img src="https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/img/ttt00155.png" width="350">|[img](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/img/ttt00155.png)|
|<img src="https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/img/ttt00156.png" width="350">|[img](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/img/ttt00156.png)|
|<img src="https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/img/ttt00157.png" width="350">|[img](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/img/ttt00157.png)|
|<img src="https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/img/ttt00158.png" width="350">|[img](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/img/ttt00158.png)|
|<img src="https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/img/ttt00159.png" width="350">|[img](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/img/ttt00159.png)|
|<img src="https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/img/ttt00160.png" width="350">|[img](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/img/ttt00160.png)|

## sphere
https://www.kaggle.com/wordroid/som-and-scikit-learn-api#sphere

|img|src|
|:- |:-:|
|<img src="https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/img/ttt00161.png" width="350">|[img](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/img/ttt00161.png)|
|<img src="https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/img/ttt00162.png" width="350">|[img](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/img/ttt00162.png)|
|<img src="https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/img/ttt00163.png" width="350">|[img](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/img/ttt00163.png)|
|<img src="https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/img/ttt00164.png" width="350">|[img](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/img/ttt00164.png)|
|<img src="https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/img/ttt00165.png" width="350">|[img](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/img/ttt00165.png)|
|<img src="https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/img/ttt00166.png" width="350">|[img](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/img/ttt00166.png)|
|<img src="https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/img/ttt00167.png" width="350">|[img](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/img/ttt00167.png)|

## Digit 8x8
https://www.kaggle.com/wordroid/som-and-scikit-learn-api#Digit-8x8

|img|src|
|:- |:-:|
|<img src="https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/img/ttt00168.png" width="350">|[img](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/img/ttt00168.png)|
|<img src="https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/img/ttt00169.png" width="350">|[img](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/img/ttt00169.png)|
|<img src="https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/img/ttt00170.png" width="350">|[img](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/img/ttt00170.png)|
|<img src="https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/img/ttt00171.png" width="350">|[img](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/img/ttt00171.png)|
|<img src="https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/img/ttt00172.png" width="350">|[img](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/img/ttt00172.png)|
|<img src="https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/img/ttt00173.png" width="350">|[img](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/img/ttt00173.png)|
