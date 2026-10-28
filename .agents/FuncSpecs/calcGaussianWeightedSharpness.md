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
- 全要素は浮動小数点型、有限かつ0以上1以下である。0と1も許容する。
- HとWは1以上である。
- 局所パッチが画像範囲外を含む場合、Gaussian重みへ指数変換済み勾配値の代わりに0を掛ける。
- ゼロパディングによって`pixelGradientStrength`を拡張した中間配列は作成しない。
- 入力条件に違反した場合は`raise`で例外を送出し、日本語のメッセージを設定する。

|条件|例外|メッセージ|
|---|---|---|
|入力がNone|TypeError|`pixelGradientStrengthにNoneは指定できません`|
|入力がnp.ndarray以外|TypeError|`pixelGradientStrengthはnp.ndarray型である必要があります`|
|要素が浮動小数点型でない|TypeError|`pixelGradientStrengthの要素は浮動小数点型である必要があります`|
|入力が2次元でない|ValueError|`pixelGradientStrengthは(H, W)の形状である必要があります`|
|HまたはWが0|ValueError|`高さと幅はともに1以上である必要があります`|
|要素が0以上1以下の有限値でない|ValueError|`pixelGradientStrengthの値は0以上1以下の有限値である必要があります`|

## テスト方法

### 配置・比較・表示

- テストコードは`src/other/test/calcGaussianWeightedSharpnessTest.py`に記述し、全ケースを1回で実行する。
- 数値比較は`np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-4)`を使用し、全要素の絶対誤差が`1e-4`以下なら合格とする。
- 期待値は倍精度で計算・保持し、比較前に期待値と実際の値を丸めない。
- 入力、期待出力、実際の出力、要素ごとの絶対誤差、最大絶対誤差、許容誤差、合否を日本語で表示する。
- 期待値と実際の値は、許容誤差より小さい末尾も含め、最大17桁の有効数字で全要素を省略せず表示する。表示用の整形は比較用配列を変更しない。

### 段階的実装

- 今回は本関数の処理フローを実装し、`makeGaussianWeight()`は入出力の型とshapeだけを合わせたゼロ配列を返す仮置きとする。モックへの置き換えは行わない。
- 仮置き重みは正規化済みGaussian重みではなく、本関数の出力もゼロとなる。正しいGaussian重みによる数値検証は重み生成関数の本実装後に実行する。
- この段階ではゼロ入力、1画素の上限値1、0と1を含む非正方形のfloat32入力について、既知のゼロ出力、型・shape・有限性・非負性・入力保持を検証する。
- 本関数の範囲判定と積和の処理順は目視で確認する。ゼロ重みでのテスト合格を、重みの座標対応・非ゼロ重み付き集約・境界処理の数値精度の証明とみなさない。
- 重み生成の仮置きは`mu=1.0`、`patchRadius=1`で3×3の既知ゼロ出力と比較する。本関数では既定の`mu=13.0`、`patchRadius=26`を使用する。
- `calcDataCost()`へ実際の焦点スタックを入力する統合テストを行い、勾配本体・集約本体・重み仮置きを通した既知出力を確認する。

### 個別テスト

- 行数・列数がともに4以下の既知行列を使用する。
- Gaussian重み付き局所集約を既知出力と比較する。
- 画像端の範囲外を0としたGaussian重み付き局所集約を既知出力と比較する。
- 戻り値が`np.ndarray`、shape `(H, W)`、浮動小数点型の要素であり、全要素が有限かつ0以上であることを確認する。
- 0と1を含む正常入力を用意し、値域の境界を許容することを確認する。
- `makeGaussianWeight`の個別テストは`makeGaussianWeight.md`に従って実行する。

### 異常系テスト

- Noneと、代表的な不適切な型1種類を別々に入力する。
- 整数型要素、不正な次元、高さ0、幅0のケースをそれぞれ確認する。
- 負の値、1を超える値、NaN、正の無限大、負の無限大をそれぞれ含む入力を確認する。
- 各ケースでは確認する条件だけを不正にし、他の条件は正常に保つ。
- 例外の型と日本語メッセージが、上表の期待値に一致することを確認する。

### 処理フロー目視チェックリスト

- [ ] `makeGaussianWeight(mu, patchRadius)`を呼び出している。
- [ ] `makeGaussianWeight`の戻り値を`gaussianWeight`として受け取っている。
- [ ] 全画素をfor文で取り出している。
- [ ] Gaussian重みの各相対座標について、参照座標が画像範囲内か判定している。
- [ ] 範囲内では指数変換済み勾配値、範囲外では0をGaussian重みへ掛けている。
- [ ] ゼロパディングした中間配列を作成していない。
- [ ] 各画素について重み付きの積を合計している。
- [ ] 全画素のデータコストを`sharpness`として返している。
