# Improvement
## add path

The path to obtain an abstract image is as follows.

![](http://yunopon.sakura.ne.jp/sblo_files/wordroid/image/ttt00053.png)

At learning, we will be considering a few candidates.

![](http://yunopon.sakura.ne.jp/sblo_files/wordroid/image/ttt00054.png)

Therefore, we also enter information that there are several candidates. Even in learning of neural networks, it is known that such perturbation increases the efficiency of learning.

The additional path is as follows. (This path is also not an image -> category path.)

![](http://yunopon.sakura.ne.jp/sblo_files/wordroid/image/ttt00056.png)

## change docoder
![](http://yunopon.sakura.ne.jp/sblo_files/wordroid/image/ttt00055.png)

In the previous model, we used a single dense layer for the decoder. By making this a little more complicated layer, we can get a highly expressive decoder. In addition, this gives us high predictive power and fast convergence.




