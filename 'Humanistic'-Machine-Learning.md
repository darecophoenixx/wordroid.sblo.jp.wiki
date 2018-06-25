under construction

# Abstract
Assuming that cognitizing what digit it is when you look at image of digit. This is classification problem or pattern recognition.

Ordinary, when solving this problem by machine learning, inputs and outputs are set as follows:  

|input|->|output (supervised data)|
|:-:|:-:|:-:|
|image|->|digit|

(digit means categorical data)

In Human learning, images and digits are both inputs. We assume that human learning consists of memories, abstractions and associations here. By using humanistic machine learning we can expect the following things.

* improve cognitive ability
* avoid over fitting
* avoid spending too much time to tune hyperparameters

# Our Goal
We classify digits without directly learning digits like human being.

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

## abstractions 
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

abstract images  
<img src="http://yunopon.sakura.ne.jp/sblo_files/wordroid/image/hml_001_02.png">

## associations
no convolutional layers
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
When a new image is given, the following path is taken.
* associate an abstracted image from a given new image
* predict what digit the associated abstract image is

In this example, a good estimation result is obtained.  

