
![](http://yunopon.sakura.ne.jp/sblo_files/wordroid/image/ttt00180.png)  
([moon demo 2](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/gkernel/RBFClassifier/demo_moon_002/demo_moon_002.md))

<p><br><br></p>

see also [SimpleRBFClassifier](https://github.com/darecophoenixx/wordroid.sblo.jp/wiki/SimpleRBFClassifier)

<p><br><br></p>

RBFClassifier / RBFRegressor is a scikit-learn API implemented with [GaussianKernel layer](https://github.com/darecophoenixx/wordroid.sblo.jp/tree/master/lib/keras_ex/gkernel).  

The features are :
* High expressive power
* High generalization performance
* Fewer hyper-parameters
  * (ex.) Since gamma is learned as a weight of NN, there is no need to consider.

and very scalable compared to SVM, as it uses fewer landmarks ([Landmarks Animation](https://github.com/darecophoenixx/wordroid.sblo.jp/wiki/%5BGaussianKernel-layer%5D-Landmarks-Animation)).

<p><br><br></p>

## Requirement
* Keras
* scikit-learn

<p><br><br></p>

## Install
```
pip install git+https://github.com/darecophoenixx/wordroid.sblo.jp
```

<p><br><br></p>

## Demo
* [iris demo](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/gkernel/RBFClassifier/demo_iris_001/demo_iris_001.md)
  * set landmarks on input x randomly (num_lm = 25)
  * set landmarks automatically on input x
  * set initial landmarks manually and train
  * select landmarks and gamma with Gaussian Mixture Model
  * sigmoid + binary_crossentropy
  * Regressor
  * confirm if it can be used with adaboost
* [moon demo](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/gkernel/RBFClassifier/demo_moon_001/demo_moon_001.md)
  * Select initial LM with GaussianMixture
  * LogisticRegression
  * LGBMClassifier
  * looking for valid num_lm (validation_curve)
* [moon demo 2](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/gkernel/RBFClassifier/demo_moon_002/demo_moon_002.md)
  * select landmarks on input x
  * select landmarks on input x and train landmarks
  * Select initial LM with Gaussian Mixture Model
  * looking for valid num_lm (validation_curve)
* [Compare different classifier with moon2 data](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/gkernel/RBFClassifier/demo_moon_003/demo_moon_003.md)
  * Prepare moon data
  * Getting Started with RBFClassifier
  * Select landmarks on input x
  * Select landmarks on input x and train landmarks
  * Select initial LM with Gaussian Mixture Model
  * Validation curve + RBFClassifier
  * LogisticRegression
  * LGBMClassifier
  * Bagging + SimpleRBFClassifier + logit
  * Bagging + SimpleRBFClassifier + DecisionTree
  * RandomForest
* [digit28 demo](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/gkernel/RBFClassifier/demo_digits28_001/demo_digits28_001.md)
* [digit8 demo](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/gkernel/RBFClassifier/demo_digits8_001/demo_digits8_001.md)

<p><br><br></p>

## Getting Started
```python
iris = datasets.load_iris()
X = iris.data.astype(np.float32)
Y = iris.target
N = Y.size
Y2 = keras.utils.to_categorical(Y, num_classes=3)

index = np.arange(N)
xtrain = X[index[index % 2 != 0],:]
ytrain = Y2[index[index % 2 != 0]]
xtest = X[index[index % 2 == 0],:]
yans = Y2[index[index % 2 == 0]]


from keras_ex.gkernel.sklearn import RBFClassifier

clf = RBFClassifier(
    num_lm=15,
    lm_select_from_x=True,
    epochs=200, verbose=0
)
clf.fit(xtrain, ytrain)
```

<p><br><br></p>

## Parameters
- ``num_lm`` : int, optional (default=2)
  - number of landmarks
- ``lm`` : array shape (num_lm, num_features), optional (default=None)
  - initial landmarks
  - if set make_model_gkernel = make_model_gkernel2, ``lm`` is not trained
  - [lm example](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/gkernel/RBFClassifier/iris-landmark_example/iris-landmark_example.md)
- ``lm_select_from_x`` : bool, optional (default=False)
  - if True, lm are selected from input x (if ``lm`` is given, it is ignored)
- ``make_model_gkernel`` : function, optional (default=make_model_gkernel2)
  - function to configure RBF kernel
  - make_model_gkernel2 : use fixed landmarks, gamma is trained
  - make_model_gkernel3 : train landmarks and gamma
  - make_model_gkernel1 : use fixed landmarks and gamma, just activation
- ``make_model_out`` : function, optional (default=make_model_out)
  - dense layer just before output
- ``gamma`` : float or str, optional (default=None)
  - RBF kernel parameter
  - if using make_model_gkernel2 or make_model_gkernel3 for ``make_model_gkernel``, gamma is trained
  - gamma='scale', use ``1 / (nn * x.var())``
  - gamma=None, use...
- ``session_clear`` : bool, optional (default=False)
  - execute K.clear_session() or not
  - [iris session clear example](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/gkernel/RBFClassifier/iris-session_clear_example/iris-session_clear_example.md)
- ``reg_l1`` : float, optional (default=0.0)
  - regularization parameter for Dense layer
- ``reg_l2`` : float, optional (default=0.0)
  - regularization parameter for Dense layer
- ``tol`` : float, optional (default=float(np.sqrt(np.finfo(np.float32).eps)))
  - tolerance for stopping criterion
  - ``tol`` halves in the middle of learning
- ``activation`` : str, optional (default='softmax')
  - activation for output
  -  [keras activations](https://keras.io/activations/)
- ``loss`` : str, optional (default='categorical_crossentropy')
  - loss function
  - [keras losses](https://keras.io/losses/)
- ``lr`` : float, optional (default=0.05)
  - learning rate
  - lr decreases with each stage of learning (learning rate annealing)
- ``random_state`` : int or None, optional (default=None)
  - The seed of the pseudo random number generator
- ``verbose`` : int, optional (default=1)
  - param for keras
- ``epochs`` : int, optional (default=1)
  - param for keras
  - epochs increases with each stage of learning
- ``epochs_warmup`` : int, optional (default=3)
  - epochs for warm-up start
  - set to 0, no warm-up
  - warm-up means that set model_gkernel.trainable=False, just train dense layer
- ``batch_size`` : int, optional (default=32)
  - param for keras
  - batch_size at initial stage
  - doubles every stage. In the end of the stages, batch_size will be 8 times.

### landmarks

[iris landmark example](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/gkernel/RBFClassifier/iris-landmark_example/iris-landmark_example.md)

*  [no parameters](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/gkernel/RBFClassifier/iris-landmark_example/iris-landmark_example.md#no-parameters)
*  [set landmarks manually](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/gkernel/RBFClassifier/iris-landmark_example/iris-landmark_example.md#set-landmarks-manually)
*  [set landmarks manually (2)](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/gkernel/RBFClassifier/iris-landmark_example/iris-landmark_example.md#set-landmarks-manually-2)
*  [set landmarks automatically on input x](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/gkernel/RBFClassifier/iris-landmark_example/iris-landmark_example.md#set-landmarks-automatically-on-input-x)
*  [by default, landmarks are not trained](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/gkernel/RBFClassifier/iris-landmark_example/iris-landmark_example.md#by-default-landmarks-are-not-trained)
*  [use 'make_model_gkernel3' to train lm](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/gkernel/RBFClassifier/iris-landmark_example/iris-landmark_example.md#use-make_model_gkernel3-to-train-lm)

It is also a good idea to select initial landmarks with kmeans or gaussian mixture model.  

### session_clear
execute K.clear_session() or not  
[iris session clear example](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/gkernel/RBFClassifier/iris-session_clear_example/iris-session_clear_example.md)

### batch_size
batch_size doubles at each stage of learning  
for this reason, batch_size=x.shape[0]/10 is good if it can be set

### make_model_gkernel / make_model_out
[iris-make_model_example](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/gkernel/RBFClassifier/iris-make_model_example.ipynb)

### dump and load
These instances cannot be loaded in the normal way, since the GaussianKernel layer cannot be loaded.  

* [model_save](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/gkernel/RBFClassifier/demo_iris_002-model_save/demo_iris_002-model_save.md)
* [model_load](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/gkernel/RBFClassifier/demo_iris_002-model_load/demo_iris_002-model_load.md)