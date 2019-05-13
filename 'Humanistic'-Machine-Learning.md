# Abstract
Identifying digits correctly from a dataset of handwritten images. This is classification problem or pattern recognition.

Ordinary, when solving this problem by machine learning, inputs and outputs are set as follows:  

|input|->|output (supervised data)|
|:-:|:-:|:-:|
|image|->|digit|

(digit means categorical data)

In Human learning, images and digits are both inputs. We assume that human learning consists of memories, abstractions and associations. By using humanistic machine learning we can expect the following things.

* improve cognitive ability
* avoid over fitting
* avoid spending too much time to tune hyperparameters

# Our Goal
We classify digits without directly learning like human being.

|<u>input</u>|->|<u>output (supervised data)</u>|<u>train</u>||
|:-:|:-:|:-:|:-:|:--|
|image|->|digit|__no__||
|digit|->|image|yes|we obtain abstract image of digit|
|image|->|(abstract) image|yes|association|
|digit|->|digit|yes||

(digit means categorical data)

# Example
* using scikit-learn hand-written digits
* neural network
* implemented by keras

## memory and abstractions
<img src="http://yunopon.sakura.ne.jp/sblo_files/wordroid/image/ttt00038.png">

Gives digits as categorical data and gets abstracted images.

|<u>input</u>|->|<u>output (supervised data)</u>|<u>train</u>||
|:-:|:-:|:-:|:-:|:--|
|digit|->|image|yes|we obtain abstract image of digit|

jupyter notebook : [hml_001](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/HumanisticMachineLearning/hml_001.ipynb)  

```
_________________________________________________________________
Layer (type)                 Output Shape              Param #   
=================================================================
input_cls (InputLayer)       (None, 10)                0         
_________________________________________________________________
model_cls_img (Model)        (None, 64)                26305     
_________________________________________________________________
pass_cls_img (Activation)    (None, 64)                0         
=================================================================
Total params: 26,305
Trainable params: 26,305
Non-trainable params: 0
_________________________________________________________________
```
original images  
<img src="http://yunopon.sakura.ne.jp/sblo_files/wordroid/image/hml_001_03.png">

obtained abstract images  
<img src="http://yunopon.sakura.ne.jp/sblo_files/wordroid/image/hml_001_02.png">

## associations
<img src="http://yunopon.sakura.ne.jp/sblo_files/wordroid/image/ttt00036.png">

Gives an image of digit and associates an abstracted image.

|<u>input</u>|->|<u>output (supervised data)</u>|<u>train</u>||
|:-:|:-:|:-:|:-:|:--|
|digit|->|image|yes|we obtain abstract image of digit|
|image|->|(abstract) image|yes|association|

jupyter notebook : [hml_002](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/HumanisticMachineLearning/hml_002.ipynb)  

```
____________________________________________________________________________________________________
Layer (type)                     Output Shape          Param #     Connected to                     
====================================================================================================
input_cls (InputLayer)           (None, 10)            0                                            
____________________________________________________________________________________________________
input_img (InputLayer)           (None, 64)            0                                            
____________________________________________________________________________________________________
model_cls_img (Model)            (None, 64)            26305       input_cls[0][0]                  
____________________________________________________________________________________________________
model_img_img (Model)            (None, 64)            25665       input_img[0][0]                  
____________________________________________________________________________________________________
pass_cls_img (Activation)        (None, 64)            0           model_cls_img[1][0]              
____________________________________________________________________________________________________
pass_img_imgA (Activation)       (None, 64)            0           model_img_img[2][0]              
____________________________________________________________________________________________________
pass_fit_imgA (Lambda)           (None, 64)            0           pass_img_imgA[0][0]              
                                                                   pass_cls_img[0][0]               
====================================================================================================
Total params: 26,305
Trainable params: 26,305
Non-trainable params: 0
____________________________________________________________________________________________________
```
upper : original images  
lower : associated images  
<img src="http://yunopon.sakura.ne.jp/sblo_files/wordroid/image/hml_002_01.png">

upper : original images  
lower : associated images  
<img src="http://yunopon.sakura.ne.jp/sblo_files/wordroid/image/hml_002_02.png">

## predict
<img src="http://yunopon.sakura.ne.jp/sblo_files/wordroid/image/ttt00037.png">

When a new image is given, the following path is taken.
* associate an abstracted image from a given new image
* predict what digit the associated abstract image is

jupyter notebook : [hml_003](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/HumanisticMachineLearning/hml_003.ipynb)  


result of training data  
```
print(confusion_matrix(y_train, np.argmax(pred_cls_train, axis=1)))
print(classification_report(y_train, np.argmax(pred_cls_train, axis=1)))

[[118   0   0   0   0   0   0   0   0   0]
 [  0 109   0   0   0   0   0   0   0   0]
 [  0   0 106   0   0   0   0   0   0   0]
 [  0   0   0 113   0   0   0   0   0   0]
 [  0   0   0   0 118   0   0   0   0   0]
 [  0   0   0   0   0  93   0   0   0   0]
 [  0   0   0   0   0   0 105   0   0   0]
 [  0   0   0   0   0   0   0 114   0   0]
 [  0   0   0   0   0   0   0   0  96   0]
 [  0   0   0   0   0   0   0   0   0 106]]
             precision    recall  f1-score   support

          0       1.00      1.00      1.00       118
          1       1.00      1.00      1.00       109
          2       1.00      1.00      1.00       106
          3       1.00      1.00      1.00       113
          4       1.00      1.00      1.00       118
          5       1.00      1.00      1.00        93
          6       1.00      1.00      1.00       105
          7       1.00      1.00      1.00       114
          8       1.00      1.00      1.00        96
          9       1.00      1.00      1.00       106

avg / total       1.00      1.00      1.00      1078
```

result of test data  
```
print(confusion_matrix(y_test, np.argmax(pred_cls_test, axis=1)))
print(classification_report(y_test, np.argmax(pred_cls_test, axis=1)))

[[60  0  0  0  0  0  0  0  0  0]
 [ 0 70  0  0  0  0  0  0  3  0]
 [ 0  0 69  0  0  0  0  0  2  0]
 [ 0  0  0 69  0  0  0  0  1  0]
 [ 0  0  0  0 63  0  0  0  0  0]
 [ 0  0  0  0  0 87  0  0  1  1]
 [ 0  0  0  0  0  0 74  0  2  0]
 [ 0  0  0  0  0  0  0 64  1  0]
 [ 0  0  0  0  0  0  0  0 78  0]
 [ 0  0  0  0  0  0  0  0  1 73]]
             precision    recall  f1-score   support

          0       1.00      1.00      1.00        60
          1       1.00      0.96      0.98        73
          2       1.00      0.97      0.99        71
          3       1.00      0.99      0.99        70
          4       1.00      1.00      1.00        63
          5       1.00      0.98      0.99        89
          6       1.00      0.97      0.99        76
          7       1.00      0.98      0.99        65
          8       0.88      1.00      0.93        78
          9       0.99      0.99      0.99        74

avg / total       0.99      0.98      0.98       719
```
In this example, a good estimation result is obtained.   

***This model does not use digit values as supervised-data for learning.***  

|model|code|f1-score<br>train data|f1-score<br>test data|number of incorrect<br>(test data)|
|:-|:-|-:|-:|-:|
|our model|[hml_003](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/HumanisticMachineLearning/hml_003.ipynb)|1.00|0.98172|14 / 719|
|better result|[hml_004](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/HumanisticMachineLearning/hml_004.ipynb)|1.00|0.98567|11 / 719|
|much better result|[hml_005](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/HumanisticMachineLearning/hml_005.ipynb)|1.00|0.98834|9 / 719|
|multinomial logt|[hml_101](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/HumanisticMachineLearning/hml_101.ipynb)|1.00|0.97356|20 / 719|
