Let's see the difference in expressiveness between dense layer and GaussianKernel layer (keras RBF layer).  

[example in SVM](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/lib/keras_ex/gkernel/demo/demo01_svm_01.ipynb)

# Moon data
Moon data are two interleaving half circles like the following.  

![](http://yunopon.sakura.ne.jp/sblo_files/wordroid/image/ttt00058.png)

see scikit-learn [make_moons](http://scikit-learn.org/stable/modules/generated/sklearn.datasets.make_moons.html) method

# Neural Network with Dense layers
Let's classify moon data above.  
[demo01_linear.ipynb](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/lib/keras_ex/gkernel/demo/demo01_linear.ipynb)

## make model
Build neural network with two hidden layers. The output of each layer is activated with sigmoid.

![](http://yunopon.sakura.ne.jp/sblo_files/wordroid/image/ttt00062.png)  
![](http://yunopon.sakura.ne.jp/sblo_files/wordroid/image/ttt00061.png)

## result
It is not successfully classified.  
![](http://yunopon.sakura.ne.jp/sblo_files/wordroid/image/ttt00059.png)  
![](http://yunopon.sakura.ne.jp/sblo_files/wordroid/image/ttt00057.png)

# Neural Network with GaussianKernel layer
[demo01_gkernel_01.ipynb](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/lib/keras_ex/gkernel/demo/demo01_gkernel_01.ipynb)

## make model
We replace the hidden layer of above network with the GaussianKernel layer. We set the number of landmarks to 30.  
```python
num_landmark = 30

def make_modelz():
    inp = Input(shape=(2,), name='inp')
    oup = inp
    
    oup = GaussianKernel3(num_landmark, 2, name='gkernel1')(oup)
    oup = Dense(1, activation='sigmoid', name='classifier')(oup)
    model = Model(inp, oup)
    model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])
    return {
        'model': model,
    }

models = make_modelz()
model = models['model']
model.summary()
```
![](http://yunopon.sakura.ne.jp/sblo_files/wordroid/image/ttt00063.png)  
![](http://yunopon.sakura.ne.jp/sblo_files/wordroid/image/ttt00064.png)

### initial landmarks
Using the initialization of the weight of keras, the GaussianKernel layer generates 30 landmarks. 

![initial landmarks](http://yunopon.sakura.ne.jp/sblo_files/wordroid/image/ttt00065.png)

In the GaussianKernel layer, landmarks can be fixed or the landmarks can be trained as weights. 

The landmarks are regarded as weights and are trained here.

## result
It can be classified very well. This is the power of the gaussian kernel.  
![](http://yunopon.sakura.ne.jp/sblo_files/wordroid/image/ttt00067.png)  
![](http://yunopon.sakura.ne.jp/sblo_files/wordroid/image/ttt00068.png)

## landmarks trained
Let's take a look at the trained landmarks. The landmarks are trained to fit the data as layer weights and are moving from the initial position.  

![](http://yunopon.sakura.ne.jp/sblo_files/wordroid/image/ttt00066.png)