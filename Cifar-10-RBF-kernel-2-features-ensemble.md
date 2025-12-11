In Cifar-10 we tried the ensemble method with Digit Recognizer. Please see also '[Digit Recognizer RBF 2 features ensemble [0.99657]](https://www.kaggle.com/wordroid/digit-recognizer-rbf-2-features-ensemble-0-99657?scriptVersionId=10467819)'.

(Submitting the output submit.csv of [this kernel](https://www.kaggle.com/wordroid/cifar-10-rbf-2-features-ensemble-lb-0-9304?scriptVersionId=11395283) with '[CIFAR-10 - Object Recognition in Images](https://www.kaggle.com/c/cifar-10)' gives 0.9304.)

kaggle notebook （2018）[Cifar10 gkernel 2 features gkgk7 da ensemble05](https://www.kaggle.com/code/wordroid/cifar10-gkernel-2-features-gkgk7-da-ensemble05) → [Cifar10 gkernel 2 features ensemble [LB 0.93210]](https://www.kaggle.com/code/wordroid/cifar10-gkernel-2-features-gkgk7-da-ensemble)

## Whole model
The input of network is 32x32x3, since the image data of Cifar-10 is an ordinary RGB image.

|...|MODEL|INPUT|OUTPUT|
|-------------|:-------------|-----:|-----:|
|1| image converter | 32 x 32 x 3 | 512 |
|2| classifier | 512 | 10 |

In this trial with Cifar-10, we try to make the configuration of the classifier different from Digit Recognizer.

### classifier
|...|LAYER|INPUT|OUTPUT|DESC|
|:-:|:-------------|---:|---:|:-----|
|LAYER-1| GaussianKernel(RBF) | 512 | 2 | |
|LAYER-2| GaussianKernel(RBF) | 2 | 10 | 10 fixed Landmarks |

Digit Recognizer used fixed values for the two landmarks of LAYER-1, but here we use a fixed value for the 10 landmarks of LAYER-2. **<u>The landmark of LAYER-1 will be trained.</u>**

The 10 landmarks used are shown below. We change this landmarks little by little during 300 epochs. While maintaining the positional relationship of individual landmarks, we gradually reduce the radius of the circle. When using circle-3 from the beginning it did not converge well.


|LM|fixed 10 landmarks|
|:-|:-:|
|circle-1|![](http://yunopon.sakura.ne.jp/sblo_files/wordroid/image/ttt00107.png)|
|circle-2|![](http://yunopon.sakura.ne.jp/sblo_files/wordroid/image/ttt00108.png)|
|circle-3|![](http://yunopon.sakura.ne.jp/sblo_files/wordroid/image/ttt00109.png)|

Let's see the output of LAYER-1 and the landmark of LAYER-2. You can see that the output of LAYER-1 is distributed around the landmark of LAYER-2.

|state|image|
|:-|:-:|
|[10001](https://www.kaggle.com/wordroid/cifar10-gkernel-2-features-gkgk7-da-s10001?scriptVersionId=11316674)|![](http://yunopon.sakura.ne.jp/sblo_files/wordroid/image/ttt00110.png)|



## Result
Individual learner only use two variables at classifier. Since we are trying to represent feature values with two variables, the bias is high and it looks like a weak learner. Therefore, the generalization performance of each learner is not so high.

The results of ensemble of these individual results are very good.

|state|train data<br/>f1_score|test data<br/>kaggle LB|
|:--|--:|--:|
|[10001](https://www.kaggle.com/wordroid/cifar10-gkernel-2-features-gkgk7-da-s10001?scriptVersionId=11316674)|0.96747|0.87210|
|[10002](https://www.kaggle.com/wordroid/cifar10-gkernel-2-features-gkgk7-da-s10002?scriptVersionId=11331793)|0.96433|0.87170|
|[10003](https://www.kaggle.com/wordroid/cifar10-gkernel-2-features-gkgk7-da-s10003?scriptVersionId=11331801)|0.95208|0.86900|
||||
|[3 learners above](https://www.kaggle.com/wordroid/cifar10-gkernel-2-features-gkgk7-da-ensemble01?scriptVersionId=11335985)|0.99123|**<span style="color:blue">0.91760</span>**|
||||
|[10004](https://www.kaggle.com/wordroid/cifar10-gkernel-2-features-gkgk7-da-s10004?scriptVersionId=11331810)|0.95641|0.87220|
|[10005](https://www.kaggle.com/wordroid/cifar10-gkernel-2-features-gkgk7-da-s10005?scriptVersionId=11331815)|0.95259|0.86310|
|[10006](https://www.kaggle.com/wordroid/cifar10-gkernel-2-features-gkgk7-da-s10006?scriptVersionId=11331820)|0.95889|0.87910|
|[6 learners above](https://www.kaggle.com/wordroid/cifar10-gkernel-2-features-gkgk7-da-ensemble02?scriptVersionId=11336397)|0.99444|**<span style="color:blue">0.92530</span>**|
|[9 learners](https://www.kaggle.com/wordroid/cifar-10-rbf-2-features-ensemble-lb-0-9304?scriptVersionId=11395283)|0.99534|**<span style="color:blue">0.93040</span>**|

