## Our Network
<img src="http://yunopon.sakura.ne.jp/sblo_files/wordroid/image/ttt00047.png">


|<u>input</u>|->|<u>output (supervised data)</u>|<u>train</u>||
|:-:|:-:|:-:|:-:|:--|
|image|->|digit|__no__|Ⅰ→Ⅳ|
|digit|->|image|yes|Ⅱ→Ⅲ (we obtain abstract image of digit)|
|image|->|(abstract) image|yes|Ⅰ→Ⅲ (association)|
|digit|->|digit|yes|Ⅱ→Ⅲ→Ⅰ→Ⅳ|

(digit means categorical data)


## memory and abstractions
<img src="http://yunopon.sakura.ne.jp/sblo_files/wordroid/image/ttt00038.png">

<img src="http://yunopon.sakura.ne.jp/sblo_files/wordroid/image/ttt00048.png">

Gives digits as categorical data and gets abstracted images.

|<u>input</u>|->|<u>output (supervised data)</u>|<u>train</u>||
|:-:|:-:|:-:|:-:|:--|
|digit|->|image|yes|we obtain abstract image of digit|

original images  
<img src="http://yunopon.sakura.ne.jp/sblo_files/wordroid/image/hml_001_03.png">

obtained abstract images  
<img src="http://yunopon.sakura.ne.jp/sblo_files/wordroid/image/hml_001_02.png">

## associations
<img src="http://yunopon.sakura.ne.jp/sblo_files/wordroid/image/ttt00036.png">

<img src="http://yunopon.sakura.ne.jp/sblo_files/wordroid/image/ttt00049.png">

Gives an image of digit and associates an abstracted image.

|<u>input</u>|->|<u>output (supervised data)</u>|<u>train</u>||
|:-:|:-:|:-:|:-:|:--|
|digit|->|image|yes|we obtain abstract image of digit|
|image|->|(abstract) image|yes|association|

upper : original images  
lower : associated images  
<img src="http://yunopon.sakura.ne.jp/sblo_files/wordroid/image/hml_002_01.png">

upper : original images  
lower : associated images  
<img src="http://yunopon.sakura.ne.jp/sblo_files/wordroid/image/hml_002_02.png">

## train classify
<img src="http://yunopon.sakura.ne.jp/sblo_files/wordroid/image/ttt00050.png">

Ⅱ→Ⅲ→Ⅰ→Ⅳ : train classify  

## predict
<img src="http://yunopon.sakura.ne.jp/sblo_files/wordroid/image/ttt00037.png">
<img src="http://yunopon.sakura.ne.jp/sblo_files/wordroid/image/ttt00047.png">

Ⅰ→Ⅲ : obtain abstract image  
Ⅲ→Ⅰ→Ⅳ : input obtained abstract image and get digit


