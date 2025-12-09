## 🌟 Project Summary: Bridging the Power of SVM Expressiveness with Deep Learning Efficiency

The **GaussianKernel** is a custom Keras layer designed to provide the superior **non-linear expressive power of Support Vector Machines (SVMs)** and the **Radial Basis Function (RBF) kernel**, while overcoming the inherent **computational limitations** of traditional kernel methods.

The GaussianKernel layer is a keras layer that projects to arbitrary high dimensions using the Gaussian kernel. If you need a strong classifier machine with neural network, it is one way to create a network using this layer. The network using this layer will have a very high expressive power.

Developed in **2018** (before the rise of many modern custom solutions), this layer offers a **computationally efficient alternative** to deep, over-parameterized networks for complex, non-linear classification tasks.

-----

## 🚀 Key Technical Advantages (The "Why")

This layer was engineered to solve three major challenges faced by conventional modeling approaches:

### 1\. Solving the $O(N^2)$ Problem of Traditional SVMs

| Traditional RBF-SVM | Custom GaussianKernel Layer |
| :--- | :--- |
| **Computational Cost:** Requires calculating the kernel matrix for all $N$ data points, leading to $O(N^2)$ complexity. **Unsustainable for Big Data.** | **Solution: Learnable Landmarks ($M$):** Calculates distance only against a small, trainable set of **Landmarks ($\mu$)**, reducing complexity to **$O(N \times M)$**. |

### 2\. Strategic Flexibility: Three Unique Learning Modes

Unlike basic RBF implementations where $\gamma$ (gamma) is fixed, the `GaussianKernel` provides three specialized modes to optimize performance and enable advanced strategies:


| Layer Version | LandMark | $\gamma$ | Development History and Strategic Intent |
| :--- | :--- | :--- | :--- |
| **`GaussianKernel` (V1)** | **Trainable** | **Fixed** | **Initial version.** Requires fixing the value of $\gamma$, which proved inconvenient. Used when you want to learn only the Landmarks with a fixed $\gamma$. |
| **`GaussianKernel2` (V2)** | **Fixed** | **Trainable** | **A method emerged that proved highly effective for generating low-correlation learners**: While attempting to solve the issue of fixed $\gamma$, it was unexpectedly discovered that **fixing the Landmarks** and only changing the initial value (seed) was extremely effective for **generating low-correlation learners**. |
| **`GaussianKernel3` (V3)** | **Trainable** | **Trainable** | **Most Flexible (Auto-Tuning).** Both $\gamma$ and Landmarks are automatically optimized from the data. **No expert knowledge of $\gamma$ tuning is required**, and it is recommended for most use cases. |

kaggle notebook [Keras RBF Layer (GaussianKernel) Quick Start](https://www.kaggle.com/code/wordroid/keras-rbf-layer-gaussiankernel-quick-start)

-----

## 🥇 Performance & Real-World Validation

The layer’s strategic design has delivered verified, top-tier results in challenging environments:

  * **Non-Linear Classification:** Achieves near-perfect separation on complex, **non-linear "Moon Data"** where shallow Dense layers fail.
    * kaggle notebook [Usage of keras GaussianKernel layer](https://www.kaggle.com/code/wordroid/usage-of-keras-gaussiankernel-layer) (with Landmarks Animation)
    * kaggle notebook [Usage of keras GaussianKernel (moon)](https://www.kaggle.com/code/wordroid/usage-of-keras-gaussiankernel-moon) (with Landmarks Animation. Using GaussianKernel not GaussianKernel3)
    * kaggle notebook [Usage of keras GaussianKernel (blobs samples)](https://www.kaggle.com/code/wordroid/usage-of-keras-gaussiankernel-blobs-samples) (with Landmarks Animation. Using GaussianKernel3)
    * [[GaussianKernel layer] Dense vs. GaussianKernel in moon data](https://github.com/darecophoenixx/wordroid.sblo.jp/wiki/%5BGaussianKernel-layer%5D-Dense-vs.-GaussianKernel-in-moon-data)
  * **Ensemble Power:** Served as the classification head in a shallow network that achieved a **Kaggle Digit Recognizer score of 0.99657** using only 2 features, proving its effectiveness in creating **highly independent learners**.
    * kaggle notebook [Digit Recognizer RBF 2 features ensemble [0.99657]](https://www.kaggle.com/code/wordroid/digit-recognizer-rbf-2-features-ensemble-0-99657)
    * kaggle notebook [Cifar-10 RBF 2 features ensemble \[LB 0.9304\]](https://www.kaggle.com/code/wordroid/cifar-10-rbf-2-features-ensemble-lb-0-9304)
  * **Feature Visualization:** The learning process is intuitive, as the **Landmarks** actively move to define the optimal classification boundary.

![](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/demo/img/LM.gif)






## 💻 Getting Started (Quick Start)

Install and integrate the layer into your Keras model instantly.

```bash
pip install git+https://github.com/darecophoenixx/wordroid.sblo.jp
```

```python
from keras_ex.gkernel import GaussianKernel, GaussianKernel2, GaussianKernel3

from tensorflow.keras.layers import Input, Dense
from tensorflow.keras.models import Model

# Example: Using the layer with a fixed gamma
inp = Input(shape=(64,), name='inp')
oup = GaussianKernel(num_lm, 64, kernel_gamma=1./(2.*64*0.1), weights=[init_wgt], name='gkernel1')(inp)
oup = Dense(10, activation='softmax')(oup)
model = Model(inp, oup)
# ... compile and fit
```

```
_________________________________________________________________
Layer (type)                 Output Shape              Param #   
=================================================================
inp (InputLayer)             (None, 64)                0         
_________________________________________________________________
gkernel1 (GaussianKernel)    (None, 100)               6400      
_________________________________________________________________
dense_1 (Dense)              (None, 10)                1010      
=================================================================
Total params: 7,410
Trainable params: 7,410
Non-trainable params: 0
_________________________________________________________________
```

* [API Reference](https://darecophoenixx.github.io/wordroid.sblo.jp/keras_ex.gkernel.html#module-keras_ex.gkernel)
* [keras RBF layer quick start](https://www.kaggle.com/wordroid/keras-rbf-layer-quick-start) (Kaggle notebook)
* [Dense vs. GaussianKernel in moon data](https://github.com/darecophoenixx/wordroid.sblo.jp/wiki/%5BGaussianKernel-layer%5D-Dense-vs.-GaussianKernel-in-moon-data)  
* [Landmarks Animation](https://github.com/darecophoenixx/wordroid.sblo.jp/wiki/%5BGaussianKernel-layer%5D-Landmarks-Animation)  
* see also [Does RBF kernel (GaussianKernel) with two fixed Landmarks work well in ensemble?](https://github.com/darecophoenixx/wordroid.sblo.jp/wiki/Does-RBF-kernel-(GaussianKernel)-with-two-fixed-Landmarks-work-well-in-ensemble%3F)  

![](http://yunopon.sakura.ne.jp/sblo_files/wordroid/image/demo01_01.png)

![](http://yunopon.sakura.ne.jp/sblo_files/wordroid/image/demo03_02.png)

# Requirement
tensorflow.keras

# Licence
Copyright (c) 2018 Norio Tamada  
Released under the MIT license  
https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/lib/keras_ex/gkernel/LICENSE.md


# Author
[darecophoenixx](https://github.com/darecophoenixx)
