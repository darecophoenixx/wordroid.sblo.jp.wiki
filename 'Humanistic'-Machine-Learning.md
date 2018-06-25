under construction

# Abstract
Assuming that cognitizing what digit it is when you look at image of digit. This is classification problem or pattern recognition.

Ordinary, when solving this problem by machine learning, inputs and outputs are set as follows:  

|input|->|output (training data)|
|:-:|:-:|:-:|
|image|->|digit|

In Human learning, images and digits are both inputs. We assume that human learning consists of memories, abstractions and associations here. By using humanistic machine learning we can expect the following things.

* improve cognitive ability
* avoid over fitting
* avoid spending too much time to tune hyperparameters

# Our concept
We recognize digits without learning directly.

|<u>input</u>|->|<u>output (training data)</u>|<u>train</u>||
|:-:|:-:|:-:|:-:|:--|
|image|->|digit|__no__||
|digit|->|image|yes|we obtain abstract digit image|
|image|->|(abstract) image|yes|association|
|digit|->|digit|yes||

# Example
* using scikit-learn hand-written digits
* neural network
* implemented by keras



<img src="http://yunopon.sakura.ne.jp/sblo_files/wordroid/image/hml_001_02.png" width="">

