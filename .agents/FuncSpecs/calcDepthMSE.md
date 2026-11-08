# calcDepthMSE 関数

## 目的と責務

候補深度を1つ受け取り、その深度から生成した対象1画素の値と焦点スタックの同じ画素を比較し、全K画像・全CチャネルのMSEを返す。深度探索や区間更新は行わない。

[goldenSectionSearch.md](goldenSectionSearch.md)の旧処理フロー6-1から6-5を分離した仕様である。現在の黄金分割探索の処理フロー6・7から呼び出す。計算方法は[gridSearch.md](gridSearch.md)の対象画素のMSE評価と同様とする。

## 配置ファイル名

`depthFromDefocus.py`（`src/modules/`配下）

## 使用言語

Python

## 実装段階

goldenSectionSearch()との接続用に、指定された引数を受け取りPython floatの0.0を返す最小限の仮置きを配置する。以下の画素生成・MSE計算・詳細な入力検証は未実装であり、別途この関数が指定されたときに実装する。仮の0.0を実際のMSEとは扱わない。

## 使用外部ライブラリ・モジュール

- NumPy: `import numpy as np`。画素配列の準備と転置に使用する。

## 使用独自クラス

- FocalStack: 焦点スタック画像と光学パラメータを保持する。直接の呼び出し元と同じインスタンスを受け取る。

## 引数

|引数名|型|shape|要素の型|単位|説明|
|---|---|---|---|---|---|
|depth|浮動小数点スカラー|-|-|m|評価する候補深度。有限かつ0より大きい|
|AIFImage|np.ndarray|(C, H, W)|float|画素値|周辺画素を含むAIF画像全体。全要素有限かつ0以上255以下|
|focalStack|FocalStack|-|-|属性による|画像imgと撮影時の光学パラメータ|
|y|int|-|-|pixel|対象画素の行。0以上H未満|
|x|int|-|-|pixel|対象画素の列。0以上W未満|

引数順は表の順とする。focalStack.imgは(K, C, H, W)の浮動小数点配列で、全要素有限かつ0以上255以下。画像の各軸は1以上とし、AIFImageとC・H・Wを一致させる。

## ハイパーパラメータ

maxKernelSize・minBlurRadiusは、makeGaussianBlurKernel()側でハイパーパラメータの定数により決まるデフォルト値を使用する。本関数からは両引数を省略し、17・2などの数値を直接指定しない。本関数内に同じ設定の定数を重複して定義せず、公開引数にも追加しない。

定数の管理箇所はdepthFromDefocus.pyのmakeGaussianBlurKernel()側とする。定数名は現時点の仕様書・保存済みコードから確認できないため、推測して記述しない。現在想定されている設定値はカーネルサイズ17・最小ボケ半径閾値2であり、この値を本関数で固定する意味ではない。

## 戻り値

|戻り値名|型|shape|単位|説明|
|---|---|---|---|---|
|MSE|Python float|-|画素値の二乗|対象画素の全K画像・全Cチャネルについて平均した二乗誤差。有限かつ0以上|

戻り値はMSE1つ。深度や生成画像は返さない。

## 処理フロー

1. 入力からK・Cを取得し、元の画素値と生成画素値の格納用にshape (K, C)の浮動小数点配列focalPixels・blurPixelsを用意する。
2. for文でfocalStack.imgの各画像をインデックスkとともに取り出し、`focalPixels[k] = focalStack.img[k, :, y, x]`として対象画素の全チャネル値を格納する。各画像について処理フロー3・4を行う。
3. `makeGaussianBlurKernel()`へdepth、focalStack.focalLength、focalStack.focusDistance[k]、focalStack.apertureDiameter、focalStack.pixelSizeの順に渡し、blurKernelを取得する。maxKernelSize・minBlurRadiusは省略し、呼び出し先の定数に基づくデフォルト値を使用する。
4. `calcBlurPixel(AIFImage, blurKernel, x, y)`を呼び出し、返された(C,)の全チャネル値をblurPixels[k]へ格納する。
5. 全K画像の画素値が揃った後、`MSE = calcMSE(blurPixels.T, focalPixels.T)`を呼び出す。両入力のshapeは(C, K)、画像順・チャネル順を一致させる。
6. 取得したMSEを返す。

画像全体のボケ画像や平坦化画像は作成しない。focalPixels・blurPixelsは、複数画像の同一座標の値をまとめる内部行列である。

### 内部変数

|変数名|型・shape|説明|
|---|---|---|
|K・C|整数|画像枚数・チャネル数|
|k|整数インデックス|焦点スタック画像の位置|
|focalPixels|浮動小数点配列(K, C)|元の対象画素値|
|blurPixels|浮動小数点配列(K, C)|候補深度から生成した対象画素値|
|blurKernel|浮動小数点配列(maxKernelSize, maxKernelSize)|呼び出し先のデフォルト設定に対応する局所カーネル。現在想定されている設定では(17, 17)|

## 使用関数の呼び出し

- [makeGaussianBlurKernel()](makeGaussianBlurKernel.md): 光学パラメータと候補深度から局所カーネルを取得する。詳細な計算・条件は同仕様書へ分離する。
- [calcBlurPixel()](calcBlurPixel.md): AIF画像全体とカーネルから対象画素の全チャネル値を取得する。座標引数は本関数のy・xと異なり、x・yの順とする。
- [calcMSE()](calcMSE.md): (C, K)の生成値と元の値を比較し、MSEを返す。全要素数はC×Kである。

```python
blurKernel = makeGaussianBlurKernel(
    depth,
    focalStack.focalLength,
    focalStack.focusDistance[k],
    focalStack.apertureDiameter,
    focalStack.pixelSize,
)
```

## 呼び出し元での使用例

```python
e3 = calcDepthMSE(Z3, AIFImage, focalStack, y, x)
e4 = calcDepthMSE(Z4, AIFImage, focalStack, y, x)
```

## 前提条件・例外

- 入力の画像・光学条件は呼び出し元と各補助関数の仕様に従う。光学値は有限かつ正、各画像の合焦距離は焦点距離より大きいものを渡す。
- 入力配列は変更しない。
- 型違反・NoneはTypeError、shape・数値条件違反はValueErrorを日本語メッセージ付きで送出する。
- 本関数固有の例外メッセージと、どのチェックを本関数で行うかは未確定。

## テスト方法

現在はgoldenSectionSearchTest.pyで仮置きの入出力だけを直接確認する。以下の専用テストは本実装後の検証であり、今回の段階の合格として報告しない。

`src/other/test/calcDepthMSETest.py`へ分離する。実関数へ入力を直接渡し、呼び出し先をモックへ置き換えない。既知計算に使う画像・行列の高さ・幅は4以下とし、近似比較はrtol=0.0・atol=1e-4とする。

### 個別テスト（正常系）

- MSEがPython float1つで、有限かつ非負であることを確認する。
- 複数画像・複数チャネルについて、画像順・チャネル順と同じ座標の対応を確認する。
- 同じ候補深度の手計算による期待MSEと比較する。具体的な既知入力は別途整理する。カーネルは呼び出し先の定数由来のデフォルトサイズを使用し、テスト実行時の設定値を記録する。入力画像・MSE比較用の行列を高さ・幅4以下とする。
- 入力配列が保持されることを確認する。

### 異常系テスト

None・代表的な型違反、確定した画像・座標・候補深度・光学条件への違反を1項目ずつ確認する。固有の例外メッセージは確定後に反映する。

### 統合テスト

実際のカーネル生成・画素畳み込み・MSE計算へ接続して既知出力と比較する。黄金分割探索との接続ではZ3・Z4に対応するMSEとして使用されることを確認する。

## 処理フロー目視チェックリスト

- [ ] 配列を用意してから各画像の処理を開始している。
- [ ] 画像kの元の対象画素値を格納し、同じ画像kの光学パラメータでカーネルを生成している。
- [ ] カーネル生成時にmaxKernelSize・minBlurRadiusを省略し、呼び出し先の定数由来のデフォルト値を使用している。
- [ ] カーネル生成の後にcalcBlurPixel()を座標x・yの順で呼び出している。
- [ ] 全画像の画素値を格納してから両配列を転置してcalcMSE()へ渡している。
- [ ] 探索や区間更新を行わず、取得したMSE1つを返している。

## 未確定事項

1. 本関数固有の入力チェックと例外メッセージ、作業配列の要素型。
2. 具体的な既知入力・期待出力。

## 保存済みコードとの確認結果

今回の確認時点では、makeGaussianBlurKernel()の保存済みコードは`maxKernelSize: int = 17, minBlurRadius: int = 2`と直接記述され、同関数の仕様書も数値のデフォルト値のみを記載している。ユーザー指定の定数管理方針を本仕様へ反映し、calcDepthMSE()からは設定引数を省略する。本依頼ではmakeGaussianBlurKernel()のコード・仕様書は変更しない。
