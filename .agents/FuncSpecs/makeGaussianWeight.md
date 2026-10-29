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

- `mu`は`float`型の有限値であり、0より大きい。NaNと正負の無限大は許容しない。
- `patchRadius`は`int`型であり、0以上である。
- `patchSize`は正の奇数となる。
- `gaussianWeight`の全要素は有限かつ0以上である。指数計算や正規化における浮動小数点演算で一部の重みが0になることは許容する。
- `gaussianWeight`は中心に対して上下対称かつ左右対称である。
- `gaussianWeight`の全要素の総和は、浮動小数点演算の許容誤差内で1となる。
- 入力条件違反時の例外型と日本語メッセージは、`AGENTS.md`の異常系テスト共通規則に従う。型違反・None入力は`TypeError`、`mu`の非有限値・0以下および負の`patchRadius`は`ValueError`とする。

|条件|例外型|メッセージ|
|---|---|---|
|muがNone|TypeError|muにNoneは指定できません|
|muの型違反|TypeError|muはfloat型である必要があります|
|patchRadiusがNone|TypeError|patchRadiusにNoneは指定できません|
|patchRadiusの型違反（boolを含む）|TypeError|patchRadiusはint型である必要があります|
|muが0以下または非有限|ValueError|muは0より大きい有限値である必要があります|
|patchRadiusが負|ValueError|patchRadiusは0以上である必要があります|

式の評価時は`u / mu`と`v / mu`を先に計算し、極小の`mu`を二乗すると0へ丸まる問題を避ける。中心の正規化前重みは1であり、総和は0にならない。

## テスト方法

### 配置・共通規則

- テストコードは`src/other/test/makeGaussianWeightTest.py`へ記述し、全ケースを1回で実行する。
- 既知出力、対称性、全要素の総和が1であることの比較は、`AGENTS.md`の共通規則に従い`rtol=0.0`、`atol=1e-4`を使用する。
- 入力、期待出力、実際の出力、絶対誤差、許容誤差、合否を日本語で表示する。期待値と実際の値は比較前に丸めず、表示時も最大17桁の有効数字で全要素を省略しない。

### 個別テスト

- `mu = 1.0`、`patchRadius = 1`を入力し、shape `(3, 3)`の既知出力と比較する。
- 中心要素が最大値であることを確認する。
- 中心から等距離の要素が同じ値であることを確認する。
- 上下対称かつ左右対称であることを確認する。
- 出力の型、shape、浮動小数点要素、有限性および非負性を確認する。
- 全要素の総和が許容誤差内で1となることを確認する。
- `patchRadius = 0`を入力し、shape `(1, 1)`、値`[[1.0]]`となることを確認する。
- `mu = 0.01`、`patchRadius = 1`を入力し、中心以外の指数計算結果が0になる場合も正常終了することを確認する。期待値は`[[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]]`とする。
- `mu = 1e-200`、`patchRadius = 1`でも同じ中心のみ1の出力と比較する。
- `mu = 1e308`、`patchRadius = 1`では全要素`1 / 9`の既知出力と比較する。
- `mu = 1.0`の期待値は、実装と独立したDecimalの70桁精度計算から固定値として保持する。3×3の期待値は次のとおり。

```python
[[0.0751136079541115, 0.12384140315297397, 0.0751136079541115],
 [0.12384140315297397, 0.2041799555716581, 0.12384140315297397],
 [0.0751136079541115, 0.12384140315297397, 0.0751136079541115]]
```

### 統合テスト

- `calcGaussianWeightedSharpness(np.array([[1.0]]))`を直接実行する。既定の`mu = 13.0`、`patchRadius = 26`による中心重み`[[0.0010249605261629328]]`と比較し、画像外の寄与が0であることを確認する。

### 異常系テスト

- `None`を入力した場合に、仕様で定めた例外が発生することを確認する。
- 代表的な不適切な型を1種類入力した場合に、仕様で定めた例外が発生することを確認する。
- `mu`が0以下の場合に、仕様で定めた例外が発生することを確認する。
- `mu`がNaN、正の無限大、負の無限大の場合に、それぞれ`ValueError`が発生することを確認する。
- `patchRadius`が0未満の場合に、仕様で定めた例外が発生することを確認する。

### 処理フロー目視チェックリスト

- [ ] `patchRadius`から奇数の`patchSize`を計算している。
- [ ] パッチ中心を`(0, 0)`とする相対座標を作成している。
- [ ] 正規化係数を省いたGaussian関数を全座標について計算している。
- [ ] 正規化前の重みの全要素を合計している。
- [ ] 各要素を総和で割って正規化している。
- [ ] shape `(patchSize, patchSize)`のGaussian重みを返している。
