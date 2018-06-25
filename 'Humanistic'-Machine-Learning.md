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
original images  
<img src="http://yunopon.sakura.ne.jp/sblo_files/wordroid/image/hml_001_03.png">

abstract images  
<img src="http://yunopon.sakura.ne.jp/sblo_files/wordroid/image/hml_001_02.png">

## associations
upper : original images  
lower : associated images  
<img src="http://yunopon.sakura.ne.jp/sblo_files/wordroid/image/hml_002_01.png">

upper : original images  
lower : associated images  
<img src="http://yunopon.sakura.ne.jp/sblo_files/wordroid/image/hml_002_02.png">

## predict
When a new image is given and the digit is recognized, the following path is taken.
* associate an abstracted image from a given new image
* predict what digit the associated abstract image is

In this example, a good estimation result is obtained.  

