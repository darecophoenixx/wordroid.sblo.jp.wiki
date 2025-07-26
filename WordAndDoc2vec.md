# WordAndDoc2vec

**マーケティングのための効率的で理解可能な大規模データ分析**  
*(Efficient and Interpretable Large-Scale Data Analysis for Marketing)*

---

*ランダムな状態から、データが意味のある塊へと「知的に」まとまっていく様子*
![学習過程のGIF](https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/images/weights_evolution005.gif?raw=true)


## 概要 (Overview)

WordAndDoc2vecは、顧客の購買履歴やWebサイトの閲覧ログといった**大規模で疎（スパース）なデータ**から、その本質的な**非線形構造**を効率的かつ解釈可能な形で抽出する新しい埋め込み学習手法です。

この手法は、顧客理解や市場構造分析を目的としており、データに隠されたインサイトを直感的に可視化・分析することを可能にします。

### ✨ 主な特徴 (Key Features)

- **🚀 圧倒的な計算効率とスケーラビリティ**: 複雑なネットワーク構造を避け、数百万件規模のデータでも現実的な時間で学習を完了できます。
- **🧠 高い解釈性と直感的な理解**: 学習されたベクトル間の距離がそのまま「類似度」となり、モデルの挙動が非常に分かりやすいです。
- **📊 クラスタリングへの優れた親和性**: 学習後のベクトルは自然と**球状のクラスタ**を形成するため、K-meansなどの手法で容易に高精度な顧客セグメンテーションが可能です。
- **🎯 独自のネガティブサンプリング戦略**: 「行同士・列同士が離れる」というユニークな斥力（反発力）を学習に導入することで、過学習を抑制し、美しいクラスタ構造の形成を促します。

## 解決する課題 (Problem Statement)

現代のマーケティングデータは「大規模」かつ「疎」であり、その中から顧客の真のニーズや商品間の複雑な関連性といった非線形な構造を抽出することが不可欠です。しかし、既存の手法には以下のような課題がありました。

- **計算コスト**: ディープラーニングモデルは計算に膨大な時間とリソースを要する。
- **解釈性の欠如**: ブラックボックス化したモデルは、ビジネス上の意思決定に繋げにくい。
- **分析への障壁**: 抽出された特徴量が、その後のクラスタリング分析などと結びつきにくい。

WordAndDoc2vecは、これらの課題を解決するために設計されました。

## 仕組み (How It Works)

この手法の核心は、**「引力」** と **「斥力」** のバランスを取る学習メカニズムにあります。

1.  **引力 (Positive Sampling)**: 実際のデータ（例：顧客Aが商品Xを購入）に基づき、関連する行（顧客A）と列（商品X）のベクトルをベクトル空間上で **引き寄せます** 。
2.  **斥力 (Negative Sampling)**: 独自のアプローチとして、ランダムに選んだ行ベクトル同士（例：顧客Aと顧客B）、および列ベクトル同士（例：商品Xと商品Y）を互いに **引き離します** 。

このシンプルな力学により、ベクトルは過学習することなく、意味のある構造（クラスタ）を自律的に形成していきます。類似度の計算には、内積ではなくユークリッド距離に基づく **RBFカーネル** を採用しており、これがクラスタリングとの高い親和性を生み出しています。

## 🛠️ インストール (Installation)

```bash
pip install git+https://github.com/darecophoenixx/wordroid.sblo.jp
```

## 🚀 クイックスタート (Quick Start)

上記gif画像を作成した[kaggle notebook](https://www.kaggle.com/code/wordroid/sample023-k-2-gif)

```python
from feature_eng.neg_smpl25 import WordAndDoc2vec, calc_gsim
from scipy.sparse import csr_matrix

# 1. 疎な行列データを用意します (例: ユーザー×アイテム行列)
wtsmart_col_csc_T_csr_prob = ...

# 2. WordAndDoc2vecインスタンスを作成します
wd2v = WordAndDoc2vec(wtsmart_csr_prob=wtsmart_col_csc_T_csr_prob, word_dic=word_dic, doc_dic=doc_dic,
                      idfs=None)

# 3. モデルを初期化します
num_features = 2
loss_wgt_neg = 0.05
models = wd2v.make_model(num_features=num_features,
                         num_neg=3, stack_size=100,
                         embeddings_val=0.1,
                         loss_wgt_neg=loss_wgt_neg)
# model = models['model']
# model.summary()

# 4. モデルを学習させます
wd2v.train(epochs=64, verbose=1,
           batch_size=128,
           use_multiprocessing=True,
           workers=8)

# 5. 学習済みの特徴ベクトルを取得します
row_vectors = wd2v.wgt_row  # 行（ユーザー）のベクトル
col_vectors = wd2v.wgt_col # 列（アイテム）のベクトル
```

## 📚 詳細な例とチュートリアル (Examples & Tutorials)

*   **手法の全体像と解説:** [WordAndDoc2vec：マーケティングのための効率的で理解可能な大規模データ分析](https://www.kaggle.com/code/wordroid/wordanddoc2vec-e9v3lz)
*   **Geminiとの対話による手法の深掘り:** [WordAndDoc2vec：Geminiからの質問01](https://www.kaggle.com/code/wordroid/wordanddoc2vec-gemini-01)
*   **クラスタリング結果の言語化詳細:** [WordAndDoc2vec：クラスタ Geminiによる言語化](https://www.kaggle.com/code/wordroid/wordanddoc2vec-gemini)

## 🆚 他の手法との比較 (Comparison)

WordAndDoc2vecは、特に **計算コスト、解釈性、クラスタリング親和性** の観点で、従来のSVDや複雑な深層学習モデルに対して優位性があります。詳細な比較は[こちらの kaggle notebook](https://www.kaggle.com/code/wordroid/wordanddoc2vec-gyh)をご覧ください。
