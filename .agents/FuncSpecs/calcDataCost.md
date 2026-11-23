# calcDataCost 関数

焦点スタックの全画像を正規化して`calcPixelGradientStrength()`へ渡し、勾配強度Sを`exp(-S)`へ変換した値を取得する。`calcGaussianWeightedSharpness()`でGaussian重み付き集約を行った結果を、全画像の全画素に対応するデータコストとして格納する。

配置ファイル名: `depthFromDefocus.py`
使用言語: Python

## C++版（2026-11-23）

- 宣言: `src/convertC++/include/depthFromDefocus.hpp`
- 実装: `src/convertC++/modules/depthFromDefocus.cpp`
- 入力: `const FocalStack& focalStack`。C++版FocalStackのimgは`Eigen::Tensor<double, 4>`、shape `(K,C,H,W)`、値域0〜255。各次元は1以上。
- 出力: `std::pair<Eigen::Tensor<double, 3>, Eigen::MatrixXd>`。先頭は全画像のdataCost、shape `(K,H,W)`。2番目はテスト用の最後の画像のsharpness、shape `(H,W)`。両方の要素はdoubleで有限・非負。
- sharpnessは最後の画像（インデックスK-1）のGaussian集約結果であり、`dataCost(K-1,y,x)`と同じ値を返す。1枚の場合はその画像の結果を返す。
- Tensorは既存のC++版と同じColMajor型を用い、軸の意味は本文と同じとする。入力と各メンバーは変更しない。
- 入力チェックは既存のC++方針に従って省略する。前提条件は呼び出し側が保証し、不正入力の例外は保証しない。

```cpp
std::pair<Eigen::Tensor<double, 3>, Eigen::MatrixXd> calcDataCost(const FocalStack& focalStack);
auto [dataCost, sharpness] = calcDataCost(focalStack);
```

### C++版の処理フローと目視確認

本文の処理フロー1〜9と目視チェック10項目を適用する。配列の型をEigenへ置き換え、C++版の呼び出し先からは以下を受け取る。

- 処理フロー5: calcPixelGradientStrength()関数の5要素tupleの先頭をpixelGradientStrengthとして使用する。
- 処理フロー6: calcGaussianWeightedSharpness()関数の2要素pairの先頭をsharpnessとして使用する。Gaussian重みは本関数では使用しない。
- Gaussianの標準偏差は呼び出し先の既定値13.0とする。画像内だけで再正規化せず、集約結果をそのまま格納する。
- C++版の処理フロー9は「全画像の処理後、dataCost、最後の画像のsharpnessの順で返す」とする。目視チェックの最終項目でもこの返却順と、ループ内でsharpnessを更新していることを確認する。

### C++版のテスト

- 専用テスト: `src/other/test/calcDataCostTest.cpp`。main()関数から全ケースを一括実行し、最初の不合格で後続を停止する。既存のtest.cppは変更しない。
- 実際のFocalStackと全ての補助関数をそのまま使用する。入力・戻り値の差し替えは行わない。
- 個別テスト1: 0の1画素画像`(1,1,1,1)`。期待値は`[[[0.0010249605261629328]]]`。
- 個別テスト2: `(1,1,2,2)`の画像`[[[[0,255],[51,204]]]]`。既存のPythonテストが保持する高精度計算の固定期待値と比較する。
- 個別テスト3: 別ファイルからdepthFromDefocusDefaults::muへ0.5を代入し、ゼロの1画素画像で既知Gaussian中心重み0.6193470305571773を返すことを確認する。実補助関数をそのまま使用し、実行後に設定を戻す。既定値を参照するモジュールが別翻訳単位でも同じ変数を共有することを検証する。
- 統合テスト1: `(2,2,2,3)`の複数画像・複数チャネル・長方形入力。既存Pythonテストの高精度計算による固定期待値と比較し、正規化からSobel・指数変換・Gaussian集約・格納までの接続を確認する。
- 個別テスト1〜2と統合テスト1では、返却型、shape、全要素の有限性・非負性、FocalStackの全メンバー保持を確認する。数値比較は相対誤差0、絶対誤差1e-4以下。期待値も実際の値も比較前に丸めない。
- 追加の戻り値sharpnessも型・shape・有限性・非負性と最後の画像の固定期待値を確認する。またdataCostの最後の画像と完全一致することを検証する。複数画像のケースでは先頭と末尾の既知コストが異なる入力を使い、末尾が返ることを確認する。
- 正規化による値の伝達を既知コストで検証し、255で割る処理が勾配計算より前にあることも目視確認する。内部のnormalizedImageだけを取り出すためのAPI・差し替えは追加しない。
- 関連するcalcPixelGradientStrength()関数の専用C++テストも実行し、中間値とGaussian集約への直接接続を確認する。
- 型固定・入力チェック省略のC++契約では、本文のPython固有の異常系テストを適用しない。

## 使用外部ライブラリ・モジュール

- NumPy: 画像、鮮鋭度およびデータコストの配列表現に使用する。
  - 呼び出し方: `import numpy as np`

## 使用独自クラス

- クラス名: `FocalStack`
- 仕様書: `myUniqueClass.md`
- 用途: データコストを計算するK枚の焦点スタック画像を保持する。

## 引数

|引数名|型|shape|要素の型|説明|
|---|---|---|---|---|
|focalStack|FocalStack|-|-|焦点設定の異なるK枚の画像と撮影時の光学パラメータ|

## 戻り値

|戻り値名|型|shape|要素の型|説明|
|---|---|---|---|---|
|dataCost|np.ndarray|(K, H, W)|float|K枚の各画像について、全画素のデータコストを格納した配列|

`dataCost[k, y, x]`は、画像座標`(x, y)`へ焦点スタック画像`k`のラベルを割り当てる場合のデータコストを表す。

## 処理フロー

1. `focalStack.img`からshape `(K, C, H, W)`の焦点スタック画像を取得し、そのshapeからK、C、H、Wを取得する。
2. shape `(K, H, W)`の`dataCost`を作成する。
3. 各画像を格納順にfor文で取り出す。
4. 取り出したshape `(C, H, W)`の画像を255で割り、同じshapeの`normalizedImage`を作成する。
5. `calcPixelGradientStrength()`へ`normalizedImage`を渡し、5要素の戻り値の先頭から、勾配強度Sを`exp(-S)`へ変換したshape `(H, W)`の`pixelGradientStrength`を取得する。残りの中間値は本関数では使用しない。
6. `calcGaussianWeightedSharpness()`へ`pixelGradientStrength`を渡し、shape `(H, W)`のGaussian重み付き集約結果`sharpness`を取得する。
7. `sharpness`を追加変換せず、画像`k`のデータコストとして`dataCost[k, :, :]`へ格納する。
8. 次の画像について処理フロー3から7を繰り返す。
9. 全画像の処理後、`dataCost`を返す。

## 使用関数の呼び出し

### `calcPixelGradientStrength`

正規化画像の全チャネルへSobelフィルタを適用し、チャネルごとの勾配強度をL2ノルムで統合したSから`exp(-S)`を求める。指数変換は本呼び出し先の内部で行う。詳細は`calcPixelGradientStrength.md`を参照する。

記述ファイル名: `depthFromDefocus.py`
仕様書: `calcPixelGradientStrength.md`

#### 入力

|引数名|型|shape|要素の型|説明|
|---|---|---|---|---|
|normalizedImage|np.ndarray|(C, H, W)|float|画素値を0以上1以下へ正規化し、チャネルを先頭の軸へ配置した画像|

#### 出力

|戻り値名|型|shape|要素の型|説明|
|---|---|---|---|---|
|pixelGradientStrength|np.ndarray|(H, W)|float|勾配強度Sを`exp(-S)`へ変換した画素ごとの値|
|S|np.ndarray|(H, W)|float|指数変換前の統合勾配強度。テスト確認用|
|channelGradientStrength|np.ndarray|(C, H, W)|float|チャネル別勾配強度。テスト確認用|
|gradientX|np.ndarray|(C, H, W)|float|水平勾配。テスト確認用|
|gradientY|np.ndarray|(C, H, W)|float|垂直勾配。テスト確認用|

```python
pixelGradientStrength, _, _, _, _ = calcPixelGradientStrength(normalizedImage)
```

5要素の戻り値のうち、後続のGaussian集約には先頭の`pixelGradientStrength`だけを使用する。中間値の詳細は`calcPixelGradientStrength.md`を参照する。

### `calcGaussianWeightedSharpness`

各画素を中心とするGaussian重み付き局所パッチ内の指数変換済み勾配値`exp(-S)`を集約し、画素ごとのデータコストを求める。詳細は`calcGaussianWeightedSharpness.md`を参照する。

記述ファイル名: `depthFromDefocus.py`
仕様書: `calcGaussianWeightedSharpness.md`

#### 入力

|引数名|型|shape|要素の型|説明|
|---|---|---|---|---|
|pixelGradientStrength|np.ndarray|(H, W)|float|画素ごとの指数変換済み勾配値`exp(-S)`|

#### 出力

|戻り値名|型|shape|要素の型|説明|
|---|---|---|---|---|
|sharpness|np.ndarray|(H, W)|float|指数変換済み勾配値をGaussian重み付き集約した画素ごとのデータコスト|

```python
sharpness = calcGaussianWeightedSharpness(pixelGradientStrength)
```

## 前提条件・例外

- `focalStack`は`FocalStack`のインスタンスである。
- 焦点スタックには1枚以上の画像が含まれる。
- `focalStack.img`はshape `(K, C, H, W)`の4次元配列である。
- K、C、H、Wはすべて1以上である。
- 全画像は同じ高さH、幅Wおよびチャネル数Cを持つ。
- 入力画像の画素値は0以上255以下である。
- `dataCost`の全要素は有限の数値である。
- 入力条件違反は`raise`で送出し、日本語メッセージを設定する。

|条件|例外|メッセージ|
|---|---|---|
|`focalStack`が`None`|`TypeError`|`focalStackにNoneは指定できません`|
|`focalStack`が`FocalStack`以外|`TypeError`|`focalStackはFocalStack型である必要があります`|
|`img`が4次元でない|`ValueError`|`focalStack.imgは(K, C, H, W)の形状である必要があります`|
|Kが0|`ValueError`|`焦点スタックには1枚以上の画像が必要です`|
|Kは1以上で、C、H、Wのいずれかが0|`ValueError`|`画像枚数、チャネル数、高さ、幅はすべて1以上である必要があります`|
|画素値が0未満または255超過|`ValueError`|`画像の画素値は0以上255以下である必要があります`|

## テスト方法

### 配置・段階的実装

- `src/other/test/calcDataCostTest.py`を作成し、`.venv/bin/python src/other/test/calcDataCostTest.py`で一括実行する。
- `calcDataCost()`、`calcPixelGradientStrength()`、`calcGaussianWeightedSharpness()`、`makeGaussianWeight()`は本実装を使用する。テスト中にモックへ置き換えない。
- 1枚・複数枚・複数チャネル・長方形入力に対する、独立した高精度計算で算出した既知コスト、入力保持、日本語例外を検証する。コストの比較は`rtol=0.0`、`atol=1e-4`とする。
- `calcPixelGradientStrength()`の戻り値を5要素のtupleとして受け取る仕様に合わせ、先頭の(H,W)配列2つと、後続の(C,H,W)配列3つを個別に確認する。ゼロ画像ではSと中間値4種類が0となることを確認し、指数変換値は型・shape・有限性・値域を検証する。
- 中間値の数値比較は`calcPixelGradientStrengthTest.py`で行う。`calcDataCost()`では5要素の先頭だけをGaussian集約へ渡す流れを確認する。
- 正規化とSobel・統合勾配の数値は勾配関数の専用テストで検証する。本関数からの数値的な伝達とGaussian集約の最終値は重み生成関数の本実装後に検証し、この段階では呼び出し順と255による除算を目視確認する。

### 個別テスト

- 行数・列数がともに4以下の既知画像を使用する。
- 画素値を255で割った正規化結果を既知出力と比較する。
- 最終的な`dataCost`を既知出力と比較する。
- `calcPixelGradientStrength`と`calcGaussianWeightedSharpness`の個別テストは、それぞれの仕様書に従って実行する。

### 異常系テスト

- `None`と代表的な不適切な型を入力し、仕様で定めた例外を確認する。
- 空の焦点スタック、shapeが一致しない画像、範囲外の画素値について、仕様で定めた例外を確認する。

### 処理フロー目視チェックリスト

- [ ] `focalStack.img`のshapeからK、C、H、Wを取得している。
- [ ] shape `(K, H, W)`の`dataCost`を作成している。
- [ ] 焦点スタック画像を格納順にfor文で取り出している。
- [ ] `calcPixelGradientStrength`の呼び出し前に、画像の全画素・全チャネルを255で割っている。
- [ ] `calcPixelGradientStrength(normalizedImage)`の5要素の戻り値から先頭だけを`pixelGradientStrength`として受け取っている。
- [ ] `calcPixelGradientStrength`の完了後に`calcGaussianWeightedSharpness(pixelGradientStrength)`を呼び出している。
- [ ] `calcGaussianWeightedSharpness`の戻り値を`sharpness`として受け取っている。
- [ ] `sharpness`へ追加の指数変換や符号反転を行わず、データコストとして格納している。
- [ ] 画像`k`のデータコストを`dataCost[k, :, :]`へ格納している。
- [ ] 全画像の全画素のデータコストを返している。

## 参考資料

- Holly Jackson et al., “Depth from Defocus via Direct Optimization,” 3.2節 Initialization。
- Supasorn Suwajanakorn et al., “Depth from Focus with Your Mobile Phone,” CVPR 2015, 5節 All-in-Focus Image Stitching。
