In the ensemble method, it is necessary that the correlation between multiple learner is low (or the independence of multiple learner is high). In order to obtain various classifiers with high independence, it is necessary to use a significantly different algorithm. Can we obtain a highly independent learner in a neural network with the same structure?  

In order to confront this issue, we challenged to obtain a highly independent learner by using RBF kernel with fixed landmarks in classifier just before output of the network.  

In this article we used keras. We used the [GaussianKernel layer (karas RBF layer)](https://github.com/darecophoenixx/wordroid.sblo.jp/tree/master/lib/keras_ex/gkernel) to implement the RBF kernel.  

see also [Cifar 10 RBF kernel 2 features ensemble](https://github.com/darecophoenixx/wordroid.sblo.jp/wiki/Cifar-10-RBF-kernel-2-features-ensemble)


## Result
|...|kaggle LB score|
|:--|--:|
|[10001](https://www.kaggle.com/wordroid/digit28-only-2-features-gkernel-bn-5-s10001?scriptVersionId=9882404)|0.77528|
|[10002](https://www.kaggle.com/wordroid/digit28-only-2-features-gkernel-bn-5-s10002?scriptVersionId=9882471)|0.86085|
|[10003](https://www.kaggle.com/wordroid/digit28-only-2-features-gkernel-bn-5-s10003?scriptVersionId=9882522)|0.83028|
|[10004](https://www.kaggle.com/wordroid/digit28-only-2-features-gkernel-bn-5-s10004?scriptVersionId=9883212)|0.82985|
|[10005](https://www.kaggle.com/wordroid/digit28-only-2-features-gkernel-bn-5-s10005?scriptVersionId=9883254)|0.85571|
|[10006](https://www.kaggle.com/wordroid/digit28-only-2-features-gkernel-bn-5-s10006?scriptVersionId=9883275)|0.87328|
|||
|[ensemble007](https://www.kaggle.com/wordroid/digit28-only-2-features-gkernel-bn-2-ensemble007?scriptVersionId=10174057) (6 learners above)|**<span style="color:blue">0.99228</span>**|
|[ensemble018](https://www.kaggle.com/wordroid/digit28-2-features-gkernel-bn-ensemble018?scriptVersionId=10175184) (90 learners)|**<span style="color:blue">0.99514</span>**|


# Overview
* Network in Handwritten Digit Recognizer
* Independence between learners
* Result of the ensemble
* Another network

# Network in Handwritten Digit Recognizer
## Whole model
|...|MODEL|INPUT|OUTPUT|DESC|
|-------------|:-------------|-----:|-----:|:-----|
|1| image converter | 28x28x1 | 128 |   |
|2| classifier | 128 | 10 | quasi SVM(RBF) |

## 1 : image converter
This model outputs feature values of images
```
__________________________________________________________________________________________________
Layer (type)                    Output Shape         Param #     Connected to                     
==================================================================================================
input_1 (InputLayer)            (None, 784)          0                                            
__________________________________________________________________________________________________
reshape_1 (Reshape)             (None, 28, 28, 1)    0           input_1[0][0]                    
__________________________________________________________________________________________________
conv2d_1 (Conv2D)               (None, 28, 28, 32)   832         reshape_1[0][0]                  
__________________________________________________________________________________________________
conv2d_2 (Conv2D)               (None, 28, 28, 32)   25632       conv2d_1[0][0]                   
__________________________________________________________________________________________________
max_pooling2d_1 (MaxPooling2D)  (None, 14, 14, 32)   0           conv2d_2[0][0]                   
__________________________________________________________________________________________________
conv2d_3 (Conv2D)               (None, 14, 14, 64)   18496       max_pooling2d_1[0][0]            
__________________________________________________________________________________________________
conv2d_4 (Conv2D)               (None, 14, 14, 64)   36928       conv2d_3[0][0]                   
__________________________________________________________________________________________________
global_max_pooling2d_1 (GlobalM (None, 64)           0           conv2d_4[0][0]                   
__________________________________________________________________________________________________
global_average_pooling2d_1 (Glo (None, 64)           0           conv2d_4[0][0]                   
__________________________________________________________________________________________________
concatenate_1 (Concatenate)     (None, 128)          0           global_max_pooling2d_1[0][0]     
                                                                 global_average_pooling2d_1[0][0] 
__________________________________________________________________________________________________
batch_normalization_1 (BatchNor (None, 128)          512         concatenate_1[0][0]              
==================================================================================================
Total params: 82,400
Trainable params: 82,144
Non-trainable params: 256
__________________________________________________________________________________________________
```

## 2 : classifier
We construct quasi SVM using RBF kernel (Gaussian kernel) and Dense layer (see [Dense vs. GaussianKernel in moon data](https://github.com/darecophoenixx/wordroid.sblo.jp/wiki/%5BGaussianKernel-layer%5D-Dense-vs.-GaussianKernel-in-moon-data)). Two fixed landmarks are used for the RBF kernel (Gaussian kernel). By using different values for this fixed landmark, independence of each learner is guaranteed. This is empirical, not mathematically proven.

|...|LAYER|INPUT|OUTPUT|DESC|
|:-:|:-------------|---:|---:|:-----|
|1| GaussianKernel(RBF) | 128 | 2 |using TWO fixed Landmarks|
|2| Dense | 2 | 10 | |

# Independence between learners
Let's see the output of the RBF kernel in several learner using different landmarks. The output of this layer is two-dimensional since using two landmarks.

|state|image|state|image|
|:-|:-:|:-|:-:|
|[10001](https://www.kaggle.com/wordroid/digit28-only-2-features-gkernel-bn-5-s10001?scriptVersionId=9882404)|![](http://yunopon.sakura.ne.jp/sblo_files/wordroid/image/ttt00105_s10001.png)|[10002](https://www.kaggle.com/wordroid/digit28-only-2-features-gkernel-bn-5-s10002?scriptVersionId=9882471)|![](http://yunopon.sakura.ne.jp/sblo_files/wordroid/image/ttt00105_s10002.png)|
|[10003](https://www.kaggle.com/wordroid/digit28-only-2-features-gkernel-bn-5-s10003?scriptVersionId=9882522)|![](http://yunopon.sakura.ne.jp/sblo_files/wordroid/image/ttt00105_s10003.png)|[10004](https://www.kaggle.com/wordroid/digit28-only-2-features-gkernel-bn-5-s10004?scriptVersionId=9883212)|![](http://yunopon.sakura.ne.jp/sblo_files/wordroid/image/ttt00105_s10004.png)|
|[10005](https://www.kaggle.com/wordroid/digit28-only-2-features-gkernel-bn-5-s10005?scriptVersionId=9883254)|![](http://yunopon.sakura.ne.jp/sblo_files/wordroid/image/ttt00105_s10005.png)|[10006](https://www.kaggle.com/wordroid/digit28-only-2-features-gkernel-bn-5-s10006?scriptVersionId=9883275)|![](http://yunopon.sakura.ne.jp/sblo_files/wordroid/image/ttt00105_s10006.png)|

state :: random state

# Result of the ensemble
The following is f1_score in the training data of each learner and Kaggle LB score in test data.  

|state|training data<br/>(f1 macro avg)|test data<br/>kaggle LB score|
|:--|--:|--:|
|[10001](https://www.kaggle.com/wordroid/digit28-only-2-features-gkernel-bn-5-s10001?scriptVersionId=9882404)|0.72|0.77528|
|[10002](https://www.kaggle.com/wordroid/digit28-only-2-features-gkernel-bn-5-s10002?scriptVersionId=9882471)|0.89|0.86085|
|[10003](https://www.kaggle.com/wordroid/digit28-only-2-features-gkernel-bn-5-s10003?scriptVersionId=9882522)|0.81|0.83028|
|[10004](https://www.kaggle.com/wordroid/digit28-only-2-features-gkernel-bn-5-s10004?scriptVersionId=9883212)|0.84|0.82985|
|[10005](https://www.kaggle.com/wordroid/digit28-only-2-features-gkernel-bn-5-s10005?scriptVersionId=9883254)|0.87|0.85571|
|[10006](https://www.kaggle.com/wordroid/digit28-only-2-features-gkernel-bn-5-s10006?scriptVersionId=9883275)|0.89|0.87328|

The results of ensemble by soft voting of these results are as follows.  

|state|training data<br/>(f1 macro avg)|test data<br/>kaggle LB score|
|:--|--:|--:|
|[ensemble007](https://www.kaggle.com/wordroid/digit28-only-2-features-gkernel-bn-2-ensemble007?scriptVersionId=10174057) (6 learners above)|0.99795|0.99228|
|[ensemble018](https://www.kaggle.com/wordroid/digit28-2-features-gkernel-bn-ensemble018?scriptVersionId=10175184) (90 learners)|0.99905|0.99514|

# Another network
We changed the classifier in the network as follows.

|...|LAYER|INPUT|OUTPUT|DESC|
|:-:|:-------------|---:|---:|:-----|
|1| GaussianKernel(RBF) | 128 | 2 |using TWO fixed Landmarks|
|2| <span style="color:blue">GaussianKernel(RBF)</span> | 2 | 10 | |

## Independence between learners
|state|image|state|image|
|:-|:-:|:-|:-:|
|[10001](https://www.kaggle.com/wordroid/digit28-2-features-gkernel-bn-gkgk-s10001?scriptVersionId=10096185)|![](http://yunopon.sakura.ne.jp/sblo_files/wordroid/image/ttt00106_s10001.png)|[10002](https://www.kaggle.com/wordroid/digit28-2-features-gkernel-bn-gkgk-s10002?scriptVersionId=10096193)|![](http://yunopon.sakura.ne.jp/sblo_files/wordroid/image/ttt00106_s10002.png)|
|[10003](https://www.kaggle.com/wordroid/digit28-2-features-gkernel-bn-gkgk-s10003?scriptVersionId=10096201)|![](http://yunopon.sakura.ne.jp/sblo_files/wordroid/image/ttt00106_s10003.png)|[10004](https://www.kaggle.com/wordroid/digit28-2-features-gkernel-bn-gkgk-s10004?scriptVersionId=10096208)|![](http://yunopon.sakura.ne.jp/sblo_files/wordroid/image/ttt00106_s10004.png)|
|[10005](https://www.kaggle.com/wordroid/digit28-2-features-gkernel-bn-gkgk-s10005?scriptVersionId=10096225)|![](http://yunopon.sakura.ne.jp/sblo_files/wordroid/image/ttt00106_s10005.png)|[10006](https://www.kaggle.com/wordroid/digit28-2-features-gkernel-bn-gkgk-s10006?scriptVersionId=10096236)|![](http://yunopon.sakura.ne.jp/sblo_files/wordroid/image/ttt00106_s10006.png)|

state :: random state

## result
|state|training data<br/>(f1 macro avg)|test data<br/>kaggle LB score|
|:--|--:|--:|
|[10001](https://www.kaggle.com/wordroid/digit28-2-features-gkernel-bn-gkgk-s10001?scriptVersionId=10096185)|0.98|0.95700|
|[10002](https://www.kaggle.com/wordroid/digit28-2-features-gkernel-bn-gkgk-s10002?scriptVersionId=10096193)|1.00|0.97128|
|[10003](https://www.kaggle.com/wordroid/digit28-2-features-gkernel-bn-gkgk-s10003?scriptVersionId=10096201)|1.00|0.97714|
|[10004](https://www.kaggle.com/wordroid/digit28-2-features-gkernel-bn-gkgk-s10004?scriptVersionId=10096208)|0.99|0.97014|
|[10005](https://www.kaggle.com/wordroid/digit28-2-features-gkernel-bn-gkgk-s10005?scriptVersionId=10096225)|0.99|0.96742|
|[10006](https://www.kaggle.com/wordroid/digit28-2-features-gkernel-bn-gkgk-s10006?scriptVersionId=10096236)|0.98|0.95242|
|[ensemble008](https://www.kaggle.com/wordroid/digit28-2-features-gkernel-bn-gkgk-ensemble008?scriptVersionId=10174604) (6 learners above)|0.99902|0.99200|

The score of [this kernel](https://www.kaggle.com/wordroid/digit-recognizer-rbf-2-features-ensemble-0-99657?scriptVersionId=10467819) is the result of ensemble of 90 learners.

|state|training data<br/>(f1 macro avg)|test data<br/>kaggle LB score|
|:--|--:|--:|
|[Digit Recognizer RBF 2 features ensemble 0.99657](https://www.kaggle.com/wordroid/digit-recognizer-rbf-2-features-ensemble-0-99657?scriptVersionId=10467819)|0.99801|0.99657|
