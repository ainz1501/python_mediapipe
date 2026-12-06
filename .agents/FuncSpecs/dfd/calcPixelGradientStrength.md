# calcPixelGradientStrength 関数

正規化画像の全チャネルへSobelフィルタを適用し、各チャネルの勾配強度をL2ノルムで統合したSから、画素ごとの値`exp(-S)`を作成する。

配置ファイル名: `depthFromDefocus.py`
使用言語: Python

## 使用外部ライブラリ・モジュール

- NumPy: 勾配と勾配強度の配列表現およびL2ノルムの計算に使用する。
  - 呼び出し方: `import numpy as np`

Sobelフィルタのカーネル生成、画像への適用および勾配強度の計算は、本関数内でNumPyを用いて行う。Sobelフィルタを適用する外部ライブラリは使用しない。

## 引数

|引数名|型|shape|要素の型|説明|
|---|---|---|---|---|
|normalizedImage|np.ndarray|(C, H, W)|float|画素値を0以上1以下へ正規化し、チャネルを先頭の軸へ配置した画像|

## 戻り値

|戻り値名|型|shape|要素の型|説明|
|---|---|---|---|---|
|pixelGradientStrength|np.ndarray|(H, W)|float|全チャネルの勾配強度を統合したSを`exp(-S)`へ変換した画素ごとの値|
|S|np.ndarray|(H, W)|float|指数変換前のチャネル統合後の勾配強度（テスト用）|
|channelGradientStrength|np.ndarray|(C, H, W)|float|チャネルごとの勾配強度g（テスト用）|
|gradientX|np.ndarray|(C, H, W)|float|各チャネルの水平勾配G_x（テスト用）|
|gradientY|np.ndarray|(C, H, W)|float|各チャネルの垂直勾配G_y（テスト用）|

テストで中間値を直接検証するため、上表の順に5要素のtupleを返す。通常の呼び出しでも同じ戻り値を使用する。

戻り値と数式中の変数の対応は、`S`が統合勾配S、`channelGradientStrength`がg、`gradientX`がG_x、`gradientY`がG_yである。中間値は指数変換前の値を保持し、`pixelGradientStrength`だけに`exp(-S)`を格納する。

```python
pixelGradientStrength, S, channelGradientStrength, gradientX, gradientY = (
    calcPixelGradientStrength(normalizedImage)
)
```

## 計算式

### Sobelカーネル

水平勾配を求める3×3カーネル`K_x`を次のように定義する。

$$
K_x=
\begin{bmatrix}
-1 & 0 & 1 \\
-2 & 0 & 2 \\
-1 & 0 & 1
\end{bmatrix}
$$

垂直勾配を求める3×3カーネル`K_y`を次のように定義する。

$$
K_y=
\begin{bmatrix}
-1 & -2 & -1 \\
0 & 0 & 0 \\
1 & 2 & 1
\end{bmatrix}
$$

カーネル係数を正規化する除算および追加のスケーリングは行わない。

### 水平・垂直勾配

入力は呼び出し元で`image.astype(float) / 255.0`として正規化済みである。本関数はその値へSobelフィルタを適用し、入力を再度255で割らない。

チャネル`c`の画素`(y, x)`を中心とする3×3領域と各カーネルの要素積の総和を求める。実装上はカーネルを反転しない相関演算として計算する。

$$
G_x(c,y,x)=\sum_{v=-1}^{1}\sum_{u=-1}^{1}
K_x(v+1,u+1)I(c,y+v,x+u)
$$

$$
G_y(c,y,x)=\sum_{v=-1}^{1}\sum_{u=-1}^{1}
K_y(v+1,u+1)I(c,y+v,x+u)
$$

`I`は`normalizedImage`を表す。
`y + v`または`x + u`が画像範囲内の場合は対応する画素値を使用し、画像範囲外の場合は画素値の代わりに0をカーネル係数へ掛ける。ゼロパディングした中間配列は作成しない。

### チャネルごとの勾配強度

水平勾配`G_x`と垂直勾配`G_y`から、チャネル`c`の勾配強度を計算する。

$$
g(c,y,x)=\sqrt{G_x(c,y,x)^2+G_y(c,y,x)^2}
$$

全Cチャネルの勾配強度のL2ノルムを画素`(x, y)`の勾配強度`S`とする。

$$
S(y,x)=\sqrt{\sum_{c=0}^{C-1}g(c,y,x)^2}
$$

上記2式をまとめると、最終的な画素勾配強度は次式となる。

$$
S(y,x)=\sqrt{\sum_{c=0}^{C-1}
\left(G_x(c,y,x)^2+G_y(c,y,x)^2\right)}
$$

### 勾配強度の指数変換

本関数内で`pixelGradientStrength[y, x] = exp(-S[y, x])`を計算する。この戻り値へGaussian重みを掛ける処理は`calcGaussianWeightedSharpness()`が行う。

## 処理フロー

1. 水平勾配用の3×3 Sobelカーネル`K_x`を作成する。
2. 垂直勾配用の3×3 Sobelカーネル`K_y`を作成する。
3. `normalizedImage`の先頭の軸から各チャネルをfor文で取り出す。
4. 取り出したチャネルの各画素について、3×3カーネルの各相対座標をfor文で取り出す。
5. 参照座標が画像範囲内か判定する。
6. 範囲内の場合は画素値へ`K_x`と`K_y`の対応する係数を掛け、範囲外の場合は0へ各係数を掛ける。
7. 各積の総和を水平勾配`G_x`と垂直勾配`G_y`へ格納する。
8. `G_x`と`G_y`から各チャネルの勾配強度を計算する。
9. 全チャネルの処理後、チャネル方向のL2ノルムを計算する。
10. 統合した勾配強度Sから`exp(-S)`を計算し、shape `(H, W)`の`pixelGradientStrength`へ格納する。
11. `pixelGradientStrength`、S、チャネルごとの勾配強度、水平勾配、垂直勾配をこの順に返す。

## 前提条件・例外

- `normalizedImage`はshape `(C, H, W)`の3次元`np.ndarray`である。
- 全要素は浮動小数点型かつ0以上1以下である。
- H、W、Cはすべて1以上である。
- 画像端で3×3領域の外側となる位置は、カーネル係数へ画素値の代わりに0を掛ける。
- ゼロパディングによって入力画像を拡張した中間配列は作成しない。
- 入力条件違反は`raise`で送出し、日本語メッセージを設定する。

|条件|例外|メッセージ|
|---|---|---|
|入力がNone|TypeError|`normalizedImageにNoneは指定できません`|
|入力がnp.ndarray以外|TypeError|`normalizedImageはnp.ndarray型である必要があります`|
|要素が浮動小数点型でない|TypeError|`normalizedImageの要素は浮動小数点型である必要があります`|
|入力が3次元でない|ValueError|`normalizedImageは(C, H, W)の形状である必要があります`|
|C、H、Wのいずれかが0|ValueError|`チャネル数、高さ、幅はすべて1以上である必要があります`|
|要素が0以上1以下の有限値でない|ValueError|`normalizedImageの画素値は0以上1以下の有限値である必要があります`|

## テスト方法

### 配置・比較・表示

- テストコードは`src/other/test/calcPixelGradientStrengthTest.py`に記述し、全ケースを1回で実行する。
- 実関数へ正規化済みの入力を直接渡し、戻り値が5要素のtupleであることと、各要素の順序、型、shape、浮動小数点要素、有限性を確認する。
- 呼び出しの前に正規化を完了させる。テスト対象の戻り値へ後から255による除算などを施して期待値に合わせない。
- 数値の正しさは指数変換前のSと、水平・垂直勾配およびチャネルごとの勾配強度を既知出力と比較して判定する。
- 比較は`np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-4)`とし、全要素の絶対誤差が`1e-4`以下なら合格とする。当面この許容誤差を使い、問題が生じた場合に見直す。
- `exp(-S)`の既知数値との比較や、float32へ丸めた値の完全一致を合格条件にはしない。`pixelGradientStrength`は型・shape・有限性・値域を検証し、指数変換の適用は処理フロー目視確認で確認する。
- Sとチャネル別勾配強度は0以上、`pixelGradientStrength`は0より大きく1以下であることを確認する。水平・垂直勾配は負の値も許容する。
- 期待値は倍精度で計算・保持し、比較前に期待値・実際の値を丸めない。入力画像、各中間値の期待出力・実際の出力・絶対誤差・許容誤差・各判定を日本語で表示する。
- 期待値と実際の値は、許容誤差より小さい末尾も含め、最大17桁の有効数字で全要素を省略せず表示する。表示用文字列への整形は、比較用の数値配列を変更しない。

### 個別テスト

- 行数・列数がともに4以下の既知画像を使用する。
- 全チャネルの水平・垂直Sobel勾配を既知出力と比較する。
- `K_x`と`K_y`が仕様に記載した係数と一致することを確認する。
- カーネル係数へ正規化やスケーリングが加えられていないことを既知出力で確認する。
- 画像端の範囲外を0とした水平・垂直勾配を既知出力と比較する。
- 各チャネルの勾配強度を既知出力と比較する。
- チャネル方向のL2ノルムを既知出力と比較する。
- ゼロ画像、画像端、複数チャネルを含む既知入力に対し、Sと各中間値を上記の絶対誤差で比較する。
- 高さ・幅が1の画像も扱い、1画素画像、1行2列の長方形画像、float32の2チャネル画像で境界処理・勾配符号・型・チャネル統合を検証する。
- 5つの戻り値をそれぞれ表示し、中間値4種類については期待出力、実際の出力、要素ごとの絶対誤差、最大絶対誤差、許容誤差、合否を表示する。指数変換値は実際の出力と型・shape・値域などの期待条件および判定を表示する。

### 3チャネル・3行・3列の既知入力

0〜255の整数から生成した以下の画像を固定データとして使用し、`normalizedImage = image.astype(float) / 255.0`を入力する。

```python
image = np.array([
    [[22, 198, 167], [112, 110, 219], [22, 178, 51]],
    [[24, 134, 249], [188, 194, 183], [201, 131, 32]],
    [[214, 115, 128], [94, 46, 237], [200, 164, 103]],
])
normalizedImage = image.astype(float) / 255.0
pixelGradientStrength, actualS, actualChannelGradientStrength, actualGradientX, actualGradientY = (
    calcPixelGradientStrength(normalizedImage)
)
```

水平・垂直勾配の期待値は、以下の既知整数配列をそれぞれ255で割って求める。

```python
expectedXNumerator = np.array([
    [[506, 397, -506], [596, 388, -596], [466, 165, -466]],
    [[462, 445, -462], [653, 46, -653], [456, -343, -456]],
    [[276, -29, -276], [371, 103, -371], [374, -51, -374]],
])
expectedYNumerator = np.array([
    [[334, 551, 548], [-20, -156, -252], [-334, -551, -548]],
    [[570, 759, 560], [351, -46, -437], [-570, -759, -560]],
    [[234, 423, 520], [21, 59, -1], [-234, -423, -520]],
])
expectedGradientX = expectedXNumerator / 255.0
expectedGradientY = expectedYNumerator / 255.0
expectedChannelGradientStrength = np.sqrt(
    expectedXNumerator**2 + expectedYNumerator**2
) / 255.0
expectedS = np.sqrt(np.array([
    [1036868, 1415086, 1429960],
    [1043308, 193202, 1173740],
    [1056180, 1206086, 1449272],
], dtype=float)) / 255.0
```

`expectedXNumerator`と`expectedYNumerator`は、正規化前の固定画像へ各Sobelカーネルを適用したときの既知の整数結果であり、期待値の分子を表す。Sobelの線形性により、これらを255で割った値は正規化後の画像にSobelを適用した期待値となる。この期待値の算出方法は、本関数の「正規化済み入力へSobelを適用する」という処理順序を変更するものではない。

上記は丸めた小数を転記せず、既知の整数分子から期待値の末尾まで計算するための定義である。中央画素の期待値は`S[1, 1] = sqrt(193202) / 255`となる。チャネル0の中央画素では水平勾配の分子は`(-22 + 167) + (-224 + 438) + (-22 + 51) = 388`、垂直勾配の分子は`(-22 - 396 - 167) + (22 + 356 + 51) = -156`となる。

```python
np.testing.assert_allclose(actualGradientX, expectedGradientX, rtol=0.0, atol=1e-4)
np.testing.assert_allclose(actualGradientY, expectedGradientY, rtol=0.0, atol=1e-4)
np.testing.assert_allclose(
    actualChannelGradientStrength, expectedChannelGradientStrength,
    rtol=0.0, atol=1e-4,
)
np.testing.assert_allclose(actualS, expectedS, rtol=0.0, atol=1e-4)
```

### 異常系テスト

- None、代表的な不適切な型1種類、整数型要素、不正な次元をそれぞれ入力する。
- C、H、Wの各次元が0であるケースを別々に作成する。
- 負の画素値、1を超える画素値、NaN、正負の無限大を含む入力を個別に確認する。
- 各ケースでは不正にする条件を1つに限定し、例外型と上表の日本語メッセージを比較する。

### 呼び出し元との統合テスト

- 実際の`calcDataCost()`へ既知画像の`FocalStack`を渡し、正規化後の画像を本関数が受け取る呼び出しフローを確認する。
- 実際のGaussian重み生成と集約を通したコストを、独立した高精度計算の既知出力と比較する。型・shape・有限性に加え、`rtol=0.0`、`atol=1e-4`で数値を確認する。

### 処理フロー目視チェックリスト

- [ ] `normalizedImage`の先頭の軸から全チャネルをfor文で取り出している。
- [ ] 呼び出し元が正規化を完了させた入力へSobelを適用し、本関数内では再正規化していない。
- [ ] 仕様どおりの3×3 Sobelカーネル`K_x`と`K_y`を作成している。
- [ ] 各チャネルの各画素について3×3カーネルの相対座標を取り出している。
- [ ] 各参照座標が画像範囲内か判定している。
- [ ] 範囲内では画素値、範囲外では0をカーネル係数へ掛けている。
- [ ] ゼロパディングした中間配列を作成していない。
- [ ] `K_x`、`K_y`との積の総和から水平・垂直勾配を計算している。
- [ ] 水平・垂直勾配から各チャネルの勾配強度を計算している。
- [ ] 全チャネルの勾配強度をL2ノルムで統合している。
- [ ] 統合した勾配強度Sに対して本関数内で`exp(-S)`を計算して返している。
- [ ] 指数変換値、S、チャネル別勾配強度、水平勾配、垂直勾配を仕様の順序で返している。

## C++版（2026-11-23）

Python版の公開インターフェースは変更しない。ユーザーが了承した以下の型でC++版を追加する。

- 宣言: `src/convertC++/include/depthFromDefocus.hpp`
- 実装: `src/convertC++/modules/depthFromDefocus.cpp`
- 使用ライブラリ: EigenのMatrix・Tensor、標準ライブラリのtuple・sqrt。
- Tensorのヘッダー: `<unsupported/Eigen/CXX11/Tensor>`。
- 入力は`const Eigen::Tensor<double, 3>& normalizedImage`。軸は`(C, H, W)`、既定のColMajor配置であり、全要素は有限かつ0以上1以下、各次元は1以上とする。
- ユーザー指定により引数チェックを省略し、入力条件は呼び出し側が保証する。不正入力の例外は保証しない。

### 戻り値と呼び出し

|返却順|名前|型|shape|
|---|---|---|---|
|1|pixelGradientStrength|Eigen::MatrixXd|(H, W)|
|2|S|Eigen::MatrixXd|(H, W)|
|3|channelGradientStrength|Eigen::Tensor<double, 3>|(C, H, W)|
|4|gradientX|Eigen::Tensor<double, 3>|(C, H, W)|
|5|gradientY|Eigen::Tensor<double, 3>|(C, H, W)|

```cpp
auto [pixelGradientStrength, S, channelGradientStrength, gradientX, gradientY] =
    calcPixelGradientStrength(normalizedImage);
```

上記の5要素を`std::tuple`で返す。入力と中間値の空間構造を保持し、平坦化しない。

### 処理フローと目視確認

本文の計算式、処理フロー1〜11と目視チェック12項目をC++版にも適用する。NumPyの配列を対応するEigenの型に置き換え、相関演算・チャネル別強度・L2統合を実装する。入力を再正規化せず、カーネルを反転・スケーリングせず、画像外の値は0とする。

### C++版のテスト

- テスト配置: `src/other/test/calcPixelGradientStrengthTest.cpp`。main()関数を入口に全ケースを1回で実行する。既存の`src/convertC++/test.cpp`は変更しない。
- 実関数をリンクし、中間値の数値比較は相対誤差0・絶対誤差1e-4以下とする。期待値は本文の整数分子または以下の小さな既知勾配から求める。比較前に丸めない。
- 個別テスト1: 本文の3チャネル3×3既知画像。勾配の符号・境界・係数・再正規化がないこと、Sの既知出力を確認する。
- 個別テスト2: `(2, 2, 3)`のゼロ画像。勾配、チャネル別強度、Sは0。
- 個別テスト3: `(1, 1, 1)`で値1の画像。勾配、チャネル別強度、Sは0。
- 個別テスト4: `(1, 1, 2)`で`[[[0, 1]]]`。G_xは`[[[2, 0]]]`、G_yは0、Sは`[[2, 0]]`。
- 個別テスト5: `(1, 2, 1)`で`[[[0], [1]]]`。G_xは0、G_yは`[[[2], [0]]]`、Sは`[[2], [0]]`。
- 個別テスト6: `(2, 1, 2)`で`[[[0, 1]], [[1, 0]]]`。G_xは`[[[2, 0]], [[0, -2]]]`、G_yは0、Sは`[[2, 2]]`。
- 各個別テストで5つの返却型・順序・shape・有限性、指数変換値が0より大きく1以下、Sとチャネル別強度の非負性、入力保持を確認する。指数変換値の既知数値比較は本文と同様に行わず、exp(-S)の適用は目視確認する。
- 統合テスト1: 値1の1画素画像をcalcPixelGradientStrength()関数へ入力し、そのpixelGradientStrengthをcalcGaussianWeightedSharpness()関数へ直接渡す。既定mu=13.0でsharpness=`[[0.0010249605261629328]]`、重み53×53と中心値を確認する。補助関数は置き換えない。
- C++版の入力はdoubleに固定されているため、Python版固有のfloat32入力のテストは適用しない。入力チェック省略の指定により異常系は対象外。
- 未検証: C++版calcDataCost()関数は未実装のため、FocalStack入力から正規化を含む一連の統合テストは、その実装後に行う。これは今回の直接接続テストとは区別する。
