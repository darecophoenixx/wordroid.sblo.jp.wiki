## Overview
* Just gaussian transfer with the given landmarks and logit
* Use kmeans if landmarks is not given
  * Also implements a method to randomly select from input X
* If gamma is not given, calculate from landmarks
  * scale1 / scale2 / scale3
* no keras

[demo_SimpleRBFClassifier](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/gkernel/RBFClassifier/demo_SimpleRBFClassifier/demo_SimpleRBFClassifier.md)

<p><br><br></p>

## moon data
![](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/gkernel/RBFClassifier/demo_SimpleRBFClassifier/output_5_1.png)

<p><br><br></p>

## landmarks
```python
'''
get landmarks
n_clusters=num_lm
'''
kmeans = KMeans(n_clusters=num_lm)
kmeans.fit(xtrain)
landmarks = kmeans.cluster_centers_
```

![](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/gkernel/RBFClassifier/demo_SimpleRBFClassifier/output_12_1.png)

<p><br><br></p>

## Just gaussian transfer with the given landmarks
```python
'''
gaussian transfer
need
  input x   : xtrain
  landmarks : landmarks
  gamma     : gamma
'''
xtrain_gausses = SimpleRBFClassifier.calc_gauss(None, xtrain, landmarks, gamma)
```

show first 5 landmarks  

![](https://github.com/darecophoenixx/wordroid.sblo.jp/raw/master/demo/gkernel/RBFClassifier/demo_SimpleRBFClassifier/output_15_0.png)

<p><br><br></p>

## and Logit
```python
logit = LogisticRegression()
logit.fit(xtrain_gausses, ytrain)
```

![](https://github.com/darecophoenixx/wordroid.sblo.jp/raw/master/demo/gkernel/RBFClassifier/demo_SimpleRBFClassifier/output_20_1.png)

<p><br><br></p>

## SimpleRBFClassifier (the same)
```python
rbf_clf = SimpleRBFClassifier(
    init_lm=landmarks,
    logit=LogisticRegression()
)
rbf_clf.fit(xtrain, ytrain)
```

![](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/gkernel/RBFClassifier/demo_SimpleRBFClassifier/output_24_1.png)

| landmarks[0] | landmarks[1] | landmarks[1] gamma=3 |
|:-------------:|:-------------:|:-----:|
| ![](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/gkernel/RBFClassifier/demo_SimpleRBFClassifier/output_25_0.png) | ![](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/gkernel/RBFClassifier/demo_SimpleRBFClassifier/output_26_0.png) | ![](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/gkernel/RBFClassifier/demo_SimpleRBFClassifier/output_28_0.png) |

<p><br><br></p>

## Use kmeans if ``init_lm`` is not given
```python
num_lm = 30
rbf_clf = SimpleRBFClassifier(
    num_lm=num_lm
)
```

![](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/gkernel/RBFClassifier/demo_SimpleRBFClassifier/output_34_1.png)

<p><br><br></p>

## Also implements a method to randomly select from input X
```python
rbf_clf = SimpleRBFClassifier(
    num_lm=num_lm,
    init_lm='select_from_x'
)
```

![](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/gkernel/RBFClassifier/demo_SimpleRBFClassifier/output_38_1.png)

<p><br><br></p>

## Bagging
```python
ens_clf = BaggingClassifier(
    SimpleRBFClassifier(
        num_lm=num_lm,
        init_lm='select_from_x'
    ),
    n_estimators=30,
    verbose=2
)
```

![](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/gkernel/RBFClassifier/demo_SimpleRBFClassifier/output_53_2.png)

| ens_clf.estimators_[0] | ens_clf.estimators_[1] | ens_clf.estimators_[2] |
|:-------------:|:-------------:|:-----:|
| ![](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/gkernel/RBFClassifier/demo_SimpleRBFClassifier/output_54_1.png) | ![](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/gkernel/RBFClassifier/demo_SimpleRBFClassifier/output_55_1.png) | ![](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/gkernel/RBFClassifier/demo_SimpleRBFClassifier/output_56_1.png) |

<p><br><br></p>

## Bagging (logit=DecisionTree)
```python
ens_clf = BaggingClassifier(
    SimpleRBFClassifier(
        num_lm=num_lm,
        init_lm='select_from_x',
        logit=DecisionTreeClassifier()
    ),
    n_estimators=30,
    verbose=2
)
```
![](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/gkernel/RBFClassifier/demo_SimpleRBFClassifier/output_66_2.png)

| ens_clf.estimators_[0] | ens_clf.estimators_[1] | ens_clf.estimators_[2] |
|:-------------:|:-------------:|:-----:|
| ![](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/gkernel/RBFClassifier/demo_SimpleRBFClassifier/output_67_1.png) | ![](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/gkernel/RBFClassifier/demo_SimpleRBFClassifier/output_68_1.png) | ![](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/gkernel/RBFClassifier/demo_SimpleRBFClassifier/output_69_1.png) |
