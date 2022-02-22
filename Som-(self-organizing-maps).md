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

* Kaggle notebook
  * [scikit-learn api](https://www.kaggle.com/wordroid/som-scikit-learn-api)
  * [quick start with iris](https://www.kaggle.com/wordroid/som-quick-start-with-iris)
* [API Reference](https://darecophoenixx.github.io/wordroid.sblo.jp/som.keras.html)

Since it is implemented in tf.keras, it can be calculated very fast if you have a GPU.  
Kaggle notebook: [[som] moon data 10000 with GPU](https://www.kaggle.com/wordroid/som-moon-data-10000-with-gpu)
```
No GPU: 6min 20s
↓
GPU: 1min 11s
```

# Contents
* [quick start with iris](#quick-start-with-iris)
* [train](#train)
* [predict](#predict)
* [prepare initial landmarks](#prepare-initial-landmarks)
* [som gallery](#som-gallery)

# quick start with iris
* Kaggle notebook: [[som] quick start with iris](https://www.kaggle.com/wordroid/som-quick-start-with-iris)

```python
data = datasets.load_iris()
X = data.data
ss = preprocessing.StandardScaler()
ss.fit(X)
X_sc = ss.transform(X)

# Get Initial Landmarks
K_shape = (20, 30)
k_init0 = m01f.linear_init(X_sc, shape=K_shape)

# Fit
sobj = som(kshape=K_shape, init_K=k_init0)
sobj.fit(X_sc, verbose=0)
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
