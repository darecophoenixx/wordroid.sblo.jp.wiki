## Overview
* Just gaussian transfer with the given landmarks and logit
* Use kmeans if LM is not given
  * Also implements a method to randomly select from input X
* If gamma is not given, calculate from LM
  * scale1 / scale2 / scale3

[demo_SimpleRBFClassifier](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/gkernel/RBFClassifier/demo_SimpleRBFClassifier/demo_SimpleRBFClassifier.md)

<p><br><br></p>

## moon data
![](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/gkernel/RBFClassifier/demo_SimpleRBFClassifier/output_5_1.png)

## landmarks
![](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/gkernel/RBFClassifier/demo_SimpleRBFClassifier/output_12_1.png)

## Just gaussian transfer with the given landmarks
show first 5 columns  

![](https://github.com/darecophoenixx/wordroid.sblo.jp/raw/master/demo/gkernel/RBFClassifier/demo_SimpleRBFClassifier/output_15_0.png)

## and Logit
```python
logit = LogisticRegression()
logit.fit(xtrain_gausses, ytrain)
```

![](https://github.com/darecophoenixx/wordroid.sblo.jp/raw/master/demo/gkernel/RBFClassifier/demo_SimpleRBFClassifier/output_20_1.png)

## SimpleRBFClassifier (the same)
```python
rbf_clf = SimpleRBFClassifier(
    init_lm=landmarks,
    logit=LogisticRegression()
)
rbf_clf.fit(xtrain, ytrain)
```

![](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/gkernel/RBFClassifier/demo_SimpleRBFClassifier/output_24_1.png)

| landmarks[0] | landmarks[1] | landmarks[1] gamma=1.5 |
|:-------------:|:-------------:|:-----:|
| ![](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/gkernel/RBFClassifier/demo_SimpleRBFClassifier/output_25_0.png) | ![](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/gkernel/RBFClassifier/demo_SimpleRBFClassifier/output_26_0.png) | ![](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/gkernel/RBFClassifier/demo_SimpleRBFClassifier/output_28_0.png) |