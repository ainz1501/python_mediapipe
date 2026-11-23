# calcGaussianWeightedSharpness 関数

各画素を中心とするGaussian重み付き局所パッチ内の指数変換済み勾配値`exp(-S)`を集約し、画素ごとのデータコストを作成する。

配置ファイル名: `depthFromDefocus.py`
使用言語: Python

## C++版の入出力と検証（2026-11-23）

以下はC++版に適用する。本文のPython版の公開インターフェースは変更しない。

- 宣言: `src/convertC++/include/depthFromDefocus.hpp`
- 実装: `src/convertC++/modules/depthFromDefocus.cpp`
- 外部ライブラリ: Eigen（`Eigen::MatrixXd`）、標準ライブラリの`std::pair`。

```cpp
std::pair<Eigen::MatrixXd, Eigen::MatrixXd> calcGaussianWeightedSharpness(
    const Eigen::MatrixXd& pixelGradientStrength, double mu = depthFromDefocusDefaults::mu);
auto [sharpness, gaussianWeight] = calcGaussianWeightedSharpness(pixelGradientStrength, 0.5);
```

|引数名|型|shape|説明|
|---|---|---|---|
|pixelGradientStrength|const Eigen::MatrixXd&|(H, W)|H・Wは1以上、全要素は0以上1以下の有限なdouble値。入力を変更しない|
|mu|double|-|0より大きい有限値。省略時は13.0|

|返却順|戻り値名|型|shape|説明|
|---|---|---|---|---|
|1|sharpness|Eigen::MatrixXd|(H, W)|画像外の寄与を0としたデータコスト|
|2|gaussianWeight|Eigen::MatrixXd|(patchSize, patchSize)|makeGaussianWeight(mu)関数で生成した重み|

ユーザー指定により入力チェック・例外送出は実装しない。前提条件は呼び出し側が保証する。

C++版のデフォルト値はヘッダ上部の`depthFromDefocusDefaults`に集約する。`mu`の初期値は13.0、`smoothnessWeight`の初期値は0.04。inline double変数として実行中に別ファイルから代入でき、省略時には呼び出し時の値を使用する。明示的に渡されたmuはそのまま使用する。別翻訳単位からのmu変更はcalcDataCostTest.cppの個別3で確認する。

### C++版の処理フロー

1. `makeGaussianWeight(mu)`へmuのみを渡し、shape `(patchSize, patchSize)`のgaussianWeightを取得する。
2. pixelGradientStrengthの各画素をfor文で取り出す。
3. 画素を中心とする局所パッチについて、Gaussian重みの各相対座標をfor文で取り出す。
4. 参照座標がpixelGradientStrengthの範囲内か判定する。
5. 範囲内の場合は指数変換済み勾配値へ対応するGaussian重みを掛け、範囲外の場合は0へGaussian重みを掛ける。
6. 全ての積を合計し、同じ画素位置のsharpnessへ格納する。
7. 全画素の処理後、sharpness、gaussianWeightの順で返す。

### C++版の表示用コード

- ユーザー指定の`src/convertC++/test.cpp`で、mu=0.5と中心だけ1の3×3入力`[[0, 0, 0], [0, 1, 0], [0, 0, 0]]`をcalcGaussianWeightedSharpness()関数へ直接渡す。要素は整数値だが、行列の型はEigen::MatrixXdを使用する。
- sharpness、gaussianWeightの順で戻り値を受け取り、名前と行列を表示する。
- ユーザー指定により期待値比較・合否判定・集計は行わない。表示は数値精度の自動検証とは扱わない。
- 構文確認、ビルド、実行、2つの行列の表示を確認する。
- 既定mu=13.0や他の入力での数値結果、Python側との統合は今回の表示確認では検証しない。
- Python版のテスト要件は下記のままとする。

### C++版の処理フロー目視チェックリスト

- [ ] 受け取ったmuをmakeGaussianWeight()関数へ渡し、gaussianWeightとして受け取っている。
- [ ] 全画素と各相対座標をfor文で取り出し、画像範囲内か判定している。
- [ ] 画像外は0を重みへ掛け、画像内だけで再正規化していない。
- [ ] ゼロパディングした中間配列を作らず、積の総和を各画素へ格納している。
- [ ] sharpness、gaussianWeightの順で2つの行列を返している。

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
|Gaussianパッチ半径 `patchRadius`|int|26|`2 * mu`を切り上げて求める派生値。重み生成関数へは渡さない|
|Gaussianパッチサイズ `patchSize`|int|53|`2 * patchRadius + 1`で求める一辺の長さ|

## 戻り値

|戻り値名|型|shape|要素の型|説明|
|---|---|---|---|---|
|sharpness|np.ndarray|(H, W)|float|Gaussian重み付き局所パッチで集約した画素ごとのデータコスト|

## 処理フロー

1. `makeGaussianWeight(mu)`へ`mu`のみを渡し、shape `(patchSize, patchSize)`の`gaussianWeight`を取得する。
2. `pixelGradientStrength`の各画素をfor文で取り出す。
3. 画素を中心とする局所パッチについて、Gaussian重みの各相対座標をfor文で取り出す。
4. 参照座標が`pixelGradientStrength`の範囲内か判定する。
5. 範囲内の場合は指数変換済み勾配値へ対応するGaussian重みを掛け、範囲外の場合は0へGaussian重みを掛ける。
6. 全ての積を合計し、同じ画素位置の`sharpness`へ格納する。
7. 全画素の処理後、shape `(H, W)`の`sharpness`を返す。

## 使用関数の呼び出し

### `makeGaussianWeight`

標準偏差`mu`から、局所的な鮮鋭度の集約に使用する2次元Gaussian重みを作成する。半径は重み生成関数内で`2 * mu`を切り上げて求める。詳細は`makeGaussianWeight.md`を参照する。

記述ファイル名: `depthFromDefocus.py`
仕様書: `makeGaussianWeight.md`

#### 入力

|引数名|型|shape|要素の型|説明|
|---|---|---|---|---|
|mu|float|-|-|Gaussian分布の標準偏差。13.0を渡す|

#### 出力

|戻り値名|型|shape|要素の型|説明|
|---|---|---|---|---|
|gaussianWeight|np.ndarray|(patchSize, patchSize)|float|パッチ中心ほど大きく、全要素の総和が1となる2次元Gaussian重み|

```python
gaussianWeight = makeGaussianWeight(mu)
```

`patchRadius`は`2 * mu`を切り上げた整数、`patchSize`は`2 * patchRadius + 1`であり、デフォルト値では53となる。`2 * mu`が整数の場合は半径を増やさない。半径とサイズは独立に変更するハイパーパラメータではない。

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

### 実装済み関数との接続

- `makeGaussianWeight()`を含む実関数を使用し、モックへの置き換えは行わない。
- ゼロ入力、1画素の上限値1、0と1を含む非正方形のfloat32入力について、正規化Gaussian重みによる既知出力、型・shape・有限性・非負性・入力保持を検証する。
- 1画素入力`[[1.0]]`の期待値は`[[0.0010249605261629328]]`とする。画像外の寄与は0であり、画像内だけで重みを再正規化しない。
- `makeGaussianWeight(0.5)`の重みは3×3の既知出力と比較する。本関数では既定の`mu=13.0`のみを渡し、重み生成関数内で半径26を導出する。
- `calcDataCost()`へ実際の焦点スタックを入力する統合テストを行い、勾配計算・重み生成・集約を通した既知出力を確認する。
- 期待値は実装とは独立したDecimalの70桁精度計算から固定値としてテストコードへ記述する。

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

- [ ] `makeGaussianWeight(mu)`を呼び出し、半径を渡していない。
- [ ] `makeGaussianWeight`の戻り値を`gaussianWeight`として受け取っている。
- [ ] 全画素をfor文で取り出している。
- [ ] Gaussian重みの各相対座標について、参照座標が画像範囲内か判定している。
- [ ] 範囲内では指数変換済み勾配値、範囲外では0をGaussian重みへ掛けている。
- [ ] ゼロパディングした中間配列を作成していない。
- [ ] 各画素について重み付きの積を合計している。
- [ ] 全画素のデータコストを`sharpness`として返している。
