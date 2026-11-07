# makeGaussianBlurKernel 関数

1画像の撮影時の光学パラメータと候補深度からボケ半径を計算し、正規化した局所Gaussianカーネルを返す。ボケ半径が0または最小ボケ半径閾値未満の場合は、中心だけ1のカーネルを返す。

配置ファイル名: `depthFromDefocus.py`
使用言語: Python

## 実装段階

現在のコードはgridSearch()の接続用の仮置きであり、shape (maxKernelSize,maxKernelSize)の浮動小数点ゼロ配列を返す。以下の半径計算・閾値判定・Gaussian計算・正規化・入力検証は未実装である。

仮置きのゼロ配列を、正規化済みのカーネルやボケなしのカーネルとして扱わない。呼び出し契約は[gridSearch.md](gridSearch.md)に合わせる。

## 使用外部ライブラリ・モジュール

- NumPy: カーネル配列、指数関数、要素の合計に使用する。
  - 呼び出し方: `import numpy as np`

## 使用独自クラス

なし。本関数はFocalStackや画像を直接受け取らず、呼び出し元が取り出した光学パラメータを受け取る。

## 引数

引数は次の表の順で渡す。末尾の設定引数はmaxKernelSize=17、minBlurRadius=2とし、デフォルト値を設定する。

|引数名|型|shape|要素の型|単位|説明|
|---|---|---|---|---|---|
|depth|float（浮動小数点スカラー）|-|-|m|候補深度。有限かつ0より大きい|
|focalLength|float|-|-|m|焦点距離。有限かつ0より大きい|
|focusDistance|float（浮動小数点スカラー）|-|-|m|合焦距離。有限かつfocalLengthより大きい|
|apertureDiameter|float|-|-|m|レンズ開口径。有限かつ0より大きい|
|pixelSize|float|-|-|m/pixel|1ピクセルの実寸幅。有限かつ0より大きい|
|maxKernelSize|int|-|-|pixel|カーネルの一辺の長さ。1以上の奇数。デフォルト17|
|minBlurRadius|int|-|-|pixel|最小ボケ半径閾値。0以上。デフォルト2|

浮動小数点スカラーには、呼び出し元のNumPy配列から取り出すdepthやfocusDistanceも含む。入力や出力にfloat64の精度を必須とはしない。

## ハイパーパラメータ

必須のdepth・focalLength・focusDistance・apertureDiameter・pixelSizeの後に、以下の順で末尾へまとめる。

|パラメータ名|型|デフォルト値|単位|説明|
|---|---|---|---|---|
|maxKernelSize|int|17|pixel|局所Gaussianカーネルの一辺の長さ|
|minBlurRadius|int|2|pixel|ボケ半径がこの値未満の場合に、ボケなしとして扱う閾値|

minBlurRadiusと等しい半径は閾値によるボケなし判定に含めない。ただし、半径0は閾値が0でも必ずボケなしとして扱う。

## 戻り値

|戻り値名|型|shape|要素の型|説明|
|---|---|---|---|---|
|blurKernel|np.ndarray|(maxKernelSize, maxKernelSize)|float|全要素が0以上、総和1の局所Gaussianカーネル。デフォルトのshapeは(17,17)|

戻り値はカーネル配列1つ。画像・画素・深度区間は返さない。要素型は浮動小数点型とし、float32またはfloat64などの精度を固定しない。

## 処理フロー

1. 次の式で錯乱円の実直径bと、pixel単位のボケ半径sigmaを計算する。
   - `b = apertureDiameter * abs(depth - focusDistance) / depth * focalLength / (focusDistance - focalLength)`
   - `sigma = b / (2 * pixelSize)`
2. `r = maxKernelSize // 2`を求め、shape (maxKernelSize,maxKernelSize)のblurKernelを用意する。
3. sigmaが0、またはsigma < minBlurRadiusの場合は、blurKernelの中心[r,r]を1、その他を0にして返す。
4. u・vをそれぞれ-rからrまで取り出し、`exp(-(u**2 + v**2) / (2 * sigma**2))`をblurKernel[v+r,u+r]へ格納する。
5. blurKernelの全要素の合計で各要素を割り、総和1へ正規化する。
6. 正規化したblurKernelを返す。

ここでは指定されたボケ半径をGaussian式のsigmaとして使用する。閾値以上の半径を整数へ丸めたり、カーネル半径rへ切り詰めたりする処理は追加しない。

### 内部変数

|変数名|型|shape|要素の型|単位|説明|
|---|---|---|---|---|---|
|b|浮動小数点スカラー|-|-|m|錯乱円の実直径|
|sigma|浮動小数点スカラー|-|-|pixel|錯乱円のpixel単位の半径。Gaussian式にも使用する|
|r|int|-|-|pixel|maxKernelSize // 2|
|u|int|-|-|pixel|中心からの横方向の相対座標。-rからr|
|v|int|-|-|pixel|中心からの縦方向の相対座標。-rからr|
|blurKernel|np.ndarray|(maxKernelSize, maxKernelSize)|float|-|局所カーネル|

17×17の場合、r=8、u・vは-8から8、中心の配列位置は[8,8]となる。

## 使用関数の呼び出し

- `np.exp()`: Gaussian式の指数関数を計算する。
- `np.sum(blurKernel)`: カーネル全要素の合計を取得する。

本仕様の処理フローでは、他の独自関数を呼び出すことは定めない。画像との畳み込みやMSE計算は本関数の責務に含めない。

## 呼び出し元での使用例

gridSearch()の候補深度depth、画像インデックスkに対応する光学値を渡す。

```python
blurKernel = makeGaussianBlurKernel(
    depth,
    focalStack.focalLength,
    focalStack.focusDistance[k],
    focalStack.apertureDiameter,
    focalStack.pixelSize,
    maxKernelSize=maxKernelSize,
    minBlurRadius=2,
)
```

## 前提条件・例外

- depth・focalLength・focusDistance・apertureDiameter・pixelSizeは浮動小数点スカラーで、全て有限かつ0より大きい。
- focusDistance > focalLengthを満たす。等しい場合と小さい場合は拒否する。
- maxKernelSizeは1以上の奇数の整数、minBlurRadiusは0以上の整数とする。
- 型違反・NoneはTypeError、数値条件違反はValueErrorを日本語メッセージ付きのraiseで送出する。個別の例外メッセージは本実装時に整理する。
- 本関数は入力画像を受け取らないため、画像境界や0パディングを扱わない。画像範囲外の扱いはcalcBlurPixel()側の仕様とする。
- 仮置きには上記の本計算や詳細な検証を追加していない。

## テスト方法

- 本実装のテストはsrc/other/test/makeGaussianBlurKernelTest.pyへ分離する。実関数へ入力を直接渡し、モックへ置き換えない。
- 日本語で各ケースの概要・入力・実行コード・期待条件・期待出力・実際の出力・比較・合否と分類別集計を表示する。
- 既知の数値比較には3×3など行数・列数ともに4以下のカーネルを使用する。既定17の確認はshape確認として区別し、17×17の手計算を要求しない。
- 近似比較はrtol=0.0、atol=1e-4とし、比較前に値を丸めない。要素型は浮動小数点型であることを確認し、float64一致を必須としない。
- 正常系ではsigma=0、0 < sigma < minBlurRadius、sigma=minBlurRadius、sigma>minBlurRadius、minBlurRadius=0、maxKernelSize=1を確認する。
- sigma=0ではminBlurRadius=0でも中心だけ1であることを確認する。sigmaが正で閾値と等しい場合は通常のGaussian計算へ進むことを確認する。
- 通常のGaussianでは全要素の非負・総和1・中心位置・上下左右の対称性と既知値を確認する。ボケなしでは中心1・他0の全要素の一致を確認する。
- 異常系では各引数のNoneと不適切な型の代表1種類、光学値と深度の0・負値・NaN・正負の無限大、focusDistanceとfocalLengthの等値・大小逆転、カーネルサイズの0・負値・偶数、minBlurRadiusの負値を独立に確認する。
- 既存のgridSearchTest.pyでは接続用ゼロカーネルのみ検証している。本実装時はその期待値と親の入力例も見直し、仮置きの合格をGaussian計算の合格と扱わない。

## 処理フロー目視チェックリスト

- [ ] 入力検証の後に、錯乱円の実直径とpixel単位の半径を計算している。
- [ ] カーネル半径と配列を用意してから閾値判定を行っている。
- [ ] 半径0・閾値未満の場合に中心だけ1を返し、その後のGaussian計算へ進まない。
- [ ] 通常経路では各相対座標のGaussian値を格納した後で正規化している。
- [ ] カーネル配列1つだけを返している。

## 残る整理事項

- 旧optimizeAIFImage.mdには巨大行列を返す同名関数の記述がある。本仕様はgridSearch()が呼び出す局所カーネル生成を対象とし、旧記述との統一は別作業とする。
- floatは精度固定を要求しない指定として記載した。Pythonのfloatに限定してNumPy浮動小数点スカラーを拒否する指定とは解釈していない。
