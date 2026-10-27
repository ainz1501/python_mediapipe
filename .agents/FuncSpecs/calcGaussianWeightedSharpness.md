# calcGaussianWeightedSharpness 関数

各画素を中心とするGaussian重み付き局所パッチ内の指数変換済み勾配値`exp(-S)`を集約し、画素ごとのデータコストを作成する。

配置ファイル名: `depthFromDefocus.py`
使用言語: Python

## 使用外部ライブラリ・モジュール

- NumPy: 指数変換済み勾配値、Gaussian重みおよび鮮鋭度の配列表現に使用する。
  - 呼び出し方: `import numpy as np`

## 引数

|引数名|型|shape|要素の型|説明|
|---|---|---|---|---|
|pixelGradientStrength|np.ndarray|(H, W)|float|画素ごとの指数変換済み勾配値`exp(-S)`|

## ハイパーパラメータ

記述箇所: `depthFromDefocus.py`

|パラメータ名|型|デフォルト値|説明|
|---|---|---|---|
|Gaussianパッチの標準偏差 `mu`|float|13|Gaussian重みの標準偏差|
|Gaussianパッチ半径 `patchRadius`|int|26|`2 * mu`で求めるパッチ半径|
|Gaussianパッチサイズ `patchSize`|int|53|`2 * patchRadius + 1`で求める一辺の長さ|

## 戻り値

|戻り値名|型|shape|要素の型|説明|
|---|---|---|---|---|
|sharpness|np.ndarray|(H, W)|float|Gaussian重み付き局所パッチで集約した画素ごとのデータコスト|

## 処理フロー

1. `makeGaussianWeight()`へ`mu`と`patchRadius`を渡し、shape `(patchSize, patchSize)`の`gaussianWeight`を取得する。
2. `pixelGradientStrength`の各画素をfor文で取り出す。
3. 画素を中心とする局所パッチについて、Gaussian重みの各相対座標をfor文で取り出す。
4. 参照座標が`pixelGradientStrength`の範囲内か判定する。
5. 範囲内の場合は指数変換済み勾配値へ対応するGaussian重みを掛け、範囲外の場合は0へGaussian重みを掛ける。
6. 全ての積を合計し、同じ画素位置の`sharpness`へ格納する。
7. 全画素の処理後、shape `(H, W)`の`sharpness`を返す。

## 使用関数の呼び出し

### `makeGaussianWeight`

標準偏差とパッチ半径から、局所的な鮮鋭度の集約に使用する2次元Gaussian重みを作成する。詳細は`makeGaussianWeight.md`を参照する。

記述ファイル名: `depthFromDefocus.py`
仕様書: `makeGaussianWeight.md`

#### 入力

|引数名|型|shape|要素の型|説明|
|---|---|---|---|---|
|mu|float|-|-|Gaussian分布の標準偏差。13を渡す|
|patchRadius|int|-|-|Gaussianパッチの半径。26を渡す|

#### 出力

|戻り値名|型|shape|要素の型|説明|
|---|---|---|---|---|
|gaussianWeight|np.ndarray|(patchSize, patchSize)|float|パッチ中心ほど大きく、全要素の総和が1となる2次元Gaussian重み|

```python
gaussianWeight = makeGaussianWeight(mu, patchRadius)
```

`patchSize`は`2 * patchRadius + 1`であり、デフォルト値では53となる。

## 前提条件・例外

- `pixelGradientStrength`はshape `(H, W)`の2次元`np.ndarray`である。
- 全要素は浮動小数点型、有限かつ0以上である。
- HとWは1以上である。
- 局所パッチが画像範囲外を含む場合、Gaussian重みへ指数変換済み勾配値の代わりに0を掛ける。
- ゼロパディングによって`pixelGradientStrength`を拡張した中間配列は作成しない。
- 入力型または各前提条件に違反した場合に送出する例外の型とメッセージ:

## テスト方法

### 個別テスト

- 行数・列数がともに4以下の既知行列を使用する。
- Gaussian重み付き局所集約を既知出力と比較する。
- 画像端の範囲外を0としたGaussian重み付き局所集約を既知出力と比較する。
- 出力の型、shape、有限性および非負性を確認する。
- `makeGaussianWeight`の個別テストは`makeGaussianWeight.md`に従って実行する。

### 処理フロー目視チェックリスト

- [ ] `makeGaussianWeight(mu, patchRadius)`を呼び出している。
- [ ] `makeGaussianWeight`の戻り値を`gaussianWeight`として受け取っている。
- [ ] 全画素をfor文で取り出している。
- [ ] Gaussian重みの各相対座標について、参照座標が画像範囲内か判定している。
- [ ] 範囲内では指数変換済み勾配値、範囲外では0をGaussian重みへ掛けている。
- [ ] ゼロパディングした中間配列を作成していない。
- [ ] 各画素について重み付きの積を合計している。
- [ ] 全画素の鮮鋭度を返している。
