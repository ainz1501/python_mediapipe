# makeGaussianWeight 関数

Gaussian分布の標準偏差とパッチ半径から、局所的な鮮鋭度の集約に使用する2次元Gaussian重みを作成する。

配置ファイル名: `depthFromDefocus.py`
使用言語: Python

## 使用外部ライブラリ・モジュール

- NumPy: 座標行列、指数関数およびGaussian重みの配列表現に使用する。
  - 呼び出し方: `import numpy as np`

## 引数

|引数名|型|shape|要素の型|説明|
|---|---|---|---|---|
|mu|float|-|-|Gaussian分布の標準偏差|
|patchRadius|int|-|-|Gaussianパッチの中心から端までの画素数|

## 戻り値

|戻り値名|型|shape|要素の型|説明|
|---|---|---|---|---|
|gaussianWeight|np.ndarray|(patchSize, patchSize)|float|パッチ中心ほど大きく、全要素の総和が1となる2次元Gaussian重み|

`patchSize`は`2 * patchRadius + 1`とする。`mu = 13`、`patchRadius = 26`の場合、戻り値のshapeは`(53, 53)`となる。

## 計算式

パッチ中心を座標`(0, 0)`とし、水平方向の相対座標を`u`、垂直方向の相対座標を`v`とする。各座標の範囲は`-patchRadius`以上`patchRadius`以下とする。

正規化係数$\frac{1}{2\pi\mu^2}$を省いたGaussian関数を使用し、正規化前の重み$w$を計算する。

$$
w(v,u)=\exp\left(-\frac{u^2+v^2}{2\mu^2}\right)
$$

全要素の総和$W$を計算する。

$$
W=\sum_{v=-patchRadius}^{patchRadius}
\sum_{u=-patchRadius}^{patchRadius}w(v,u)
$$

各要素を$W$で割り、総和が1となるGaussian重み$G$を作成する。

$$
G(v,u)=\frac{w(v,u)}{W}
$$

## 処理フロー

1. `patchSize = 2 * patchRadius + 1`を計算する。
2. `-patchRadius`以上`patchRadius`以下の整数を並べた1次元座標を作成する。
3. 水平方向と垂直方向の座標からshape `(patchSize, patchSize)`の座標行列を作成する。
4. 正規化係数を省いたGaussian関数を全座標について計算し、正規化前の重みを作成する。
5. 正規化前の重みの全要素を合計し、重みの総和を求める。
6. 正規化前の重みの各要素を総和で割り、`gaussianWeight`を作成する。
7. shape `(patchSize, patchSize)`の`gaussianWeight`を返す。

## 前提条件・例外

- `mu`は`float`型であり、0より大きい。
- `patchRadius`は`int`型であり、0以上である。
- `patchSize`は正の奇数となる。
- `gaussianWeight`の全要素は有限かつ0より大きい。
- `gaussianWeight`は中心に対して上下対称かつ左右対称である。
- `gaussianWeight`の全要素の総和は、浮動小数点演算の許容誤差内で1となる。
- 入力型または各前提条件に違反した場合に送出する例外の型とメッセージ:

## テスト方法

### 個別テスト

- `mu = 1.0`、`patchRadius = 1`を入力し、shape `(3, 3)`の既知出力と比較する。
- 中心要素が最大値であることを確認する。
- 中心から等距離の要素が同じ値であることを確認する。
- 上下対称かつ左右対称であることを確認する。
- 出力の型、shape、要素の型、有限性および正値性を確認する。
- 全要素の総和が許容誤差内で1となることを確認する。

### 異常系テスト

- `None`を入力した場合に、仕様で定めた例外が発生することを確認する。
- 代表的な不適切な型を1種類入力した場合に、仕様で定めた例外が発生することを確認する。
- `mu`が0以下の場合に、仕様で定めた例外が発生することを確認する。
- `patchRadius`が0未満の場合に、仕様で定めた例外が発生することを確認する。

### 処理フロー目視チェックリスト

- [ ] `patchRadius`から奇数の`patchSize`を計算している。
- [ ] パッチ中心を`(0, 0)`とする相対座標を作成している。
- [ ] 正規化係数を省いたGaussian関数を全座標について計算している。
- [ ] 正規化前の重みの全要素を合計している。
- [ ] 各要素を総和で割って正規化している。
- [ ] shape `(patchSize, patchSize)`のGaussian重みを返している。
