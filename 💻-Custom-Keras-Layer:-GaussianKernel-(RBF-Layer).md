### 🌟 Project Summary: Bridging the Power of SVM Expressiveness with Deep Learning Efficiency

The **GaussianKernel** is a custom Keras layer designed to provide the superior **non-linear expressive power of Support Vector Machines (SVMs)** and the **Radial Basis Function (RBF) kernel**, while overcoming the inherent **computational limitations** of traditional kernel methods.

Developed in **2018** (before the rise of many modern custom solutions), this layer offers a **computationally efficient alternative** to deep, over-parameterized networks for complex, non-linear classification tasks.

-----

### 🚀 Key Technical Advantages (The "Why")

This layer was engineered to solve three major challenges faced by conventional modeling approaches:

#### 1\. Solving the $O(N^2)$ Problem of Traditional SVMs

| Traditional RBF-SVM | Custom GaussianKernel Layer |
| :--- | :--- |
| **Computational Cost:** Requires calculating the kernel matrix for all $N$ data points, leading to $O(N^2)$ complexity. **Unsustainable for Big Data.** | **Solution: Learnable Landmarks ($M$):** Calculates distance only against a small, trainable set of **Landmarks ($\mu$)**, reducing complexity to **$O(N \times M)$**. |

#### 2\. Strategic Flexibility: Three Unique Learning Modes

Unlike basic RBF implementations where $\gamma$ (gamma) is fixed, the `GaussianKernel` provides three specialized modes to optimize performance and enable advanced strategies:

| Layer Version (e.g.) | Trainable Parameters | Primary Strategic Purpose |
| :--- | :--- | :--- |
| **`GaussianKernel`** | **Landmarks ($\mu$)** | **Standard Use / Flexible Tuning.** Replaces the traditional SVM's dependence on Support Vectors with a fixed number of trainable centers. |
| **`GaussianKernel2`** | **Landmarks ($\mu$) and $\gamma$** | **Automatic Tuning.** Allows the model to automatically learn the optimal **scale** (width) of the kernel, avoiding manual $\gamma$ tuning. |
| **`GaussianKernel3`** | **$\gamma$ only** (**Landmarks Fixed**) | **Ensemble Strategy.** Enables the creation of multiple, low-correlation learners by simply changing the random seed for fixed Landmarks. |

-----

### 🥇 Performance & Real-World Validation

The layer’s strategic design has delivered verified, top-tier results in challenging environments:

  * **Non-Linear Classification:** Achieves near-perfect separation on complex, **non-linear "Moon Data"** where shallow Dense layers fail.
    \*
  * **Ensemble Power:** Served as the classification head in a shallow network that achieved a **Kaggle Digit Recognizer score of 0.99657** using only 2 features, proving its effectiveness in creating **highly independent learners**.
  * **Feature Visualization:** The learning process is intuitive, as the **Landmarks** actively move to define the optimal classification boundary.

[Image of Landmarks Animation]

-----

### 💻 Getting Started (Quick Start)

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
oup = GaussianKernel(num_lm, 64, kernel_gamma=1./(2.*64*0.1), name='gkernel1')(inp)
oup = Dense(10, activation='softmax')(oup)
model = Model(inp, oup)
# ... compile and fit
```

-----

### 🔮 Next-Generation Modeling Strategy (The Challenge)

This layer is the key to creating **hybrid, End-to-End** models that combine the best of both worlds:

We propose the validation of the **ResNet + RBF Classification Head** strategy: simultaneously training a powerful feature extractor (like ResNet) and a custom `gkernel` classification layer to achieve SOTA performance with enhanced robustness.

  * **Read the full technical analysis and strategic roadmap here:** [Link to your Note Article Series (coming soon\!)]

-----

  * **API Reference (Detailed Parameter Description):** [[https://darecophoenixx.github.io/wordroid.sblo.jp/keras\_ex.gkernel.html\#module-keras\_ex.gkernel](https://darecophoenixx.github.io/wordroid.sblo.jp/keras_ex.gkernel.html#module-keras_ex.gkernel)]