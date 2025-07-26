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

この手法の核心は、**「引力」**と**「斥力」**のバランスを取る学習メカニズムにあります。

1.  **引力 (Positive Sampling)**: 実際のデータ（例：顧客Aが商品Xを購入）に基づき、関連する行（顧客A）と列（商品X）のベクトルをベクトル空間上で**引き寄せます**。
2.  **斥力 (Negative Sampling)**: 独自のアプローチとして、ランダムに選んだ行ベクトル同士（例：顧客Aと顧客B）、および列ベクトル同士（例：商品Xと商品Y）を互いに**引き離します**。

このシンプルな力学により、ベクトルは過学習することなく、意味のある構造（クラスタ）を自律的に形成していきます。類似度の計算には、内積ではなくユークリッド距離に基づく**RBFカーネル**を採用しており、これがクラスタリングとの高い親和性を生み出しています。

## 🛠️ インストール (Installation)

```bash
pip install wordanddoc2vec
```
*(注: PyPIに登録されていない場合は、リポジトリからのインストール方法を記載)*
```bash
pip install git+https://github.com/your-username/WordAndDoc2vec.git
```

## 🚀 クイックスタート (Quick Start)

わずか数行のコードで、疎な行列から特徴ベクトルを学習できます。

```python
from wordanddoc2vec import WordAndDoc2vec
from scipy.sparse import csr_matrix
import numpy as np

# 1. 疎な行列データを用意します (例: ユーザー×アイテム行列)
data = np.array([[1, 1, 0, 0, 0],
                   [1, 1, 0, 0, 0],
                   [0, 0, 1, 1, 1],
                   [0, 0, 1, 1, 1],
                   [1, 0, 1, 0, 0]])
sparse_matrix = csr_matrix(data)

# 2. モデルを初期化し、学習させます
model = WordAndDoc2vec(n_components=2, n_epochs=100)
model.fit(sparse_matrix)

# 3. 学習済みの特徴ベクトルを取得します
doc_vectors = model.doc_embedding_  # 行（ユーザー）のベクトル
word_vectors = model.word_embedding_ # 列（アイテム）のベクトル

print("Document (Row) Vectors:\n", doc_vectors)
print("\nWord (Column) Vectors:\n", word_vectors)

# これで得られたベクトルをPCAやt-SNEで可視化したり、
# K-meansでクラスタリングしたりできます。
```

## 📚 詳細な例とチュートリアル (Examples & Tutorials)

より実践的な使い方は、以下のJupyter Notebookをご覧ください。

- **[人工データでのクラスタ形成過程の可視化](examples/01_synthetic_data_visualization.ipynb)**: 学習によってベクトルがどのようにクラスタを形成していくかを視覚的に解説します。
- **[Reutersニュースデータでのトピック分析とクラスタリング](examples/02_reuters_topic_modeling.ipynb)**: 実際のテキストデータを用いて、文書のトピック構造を抽出し、解釈するプロセスを紹介します。

## 🆚 他の手法との比較 (Comparison)

WordAndDoc2vecは、特に**計算コスト、解釈性、クラスタリング親和性**の観点で、従来のSVDや複雑な深層学習モデルに対して優位性があります。詳細な比較は[こちら](COMPARISON.md)をご覧ください。

## 🤝 貢献 (Contributing)

バグ報告、機能改善の提案、プルリクエストを歓迎します。詳細は `CONTRIBUTING.md` をご覧ください。

## 📜 ライセンス (License)

このプロジェクトは [MIT License](LICENSE) の下で公開されています。
