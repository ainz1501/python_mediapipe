# calcDepthMSE 関数

## 目的と責務

候補深度を1つ受け取り、その深度から生成した対象1画素の値と焦点スタックの同じ画素を比較し、全K画像・全CチャネルのMSEを返す。深度探索や区間更新は行わない。

[goldenSectionSearch.md](goldenSectionSearch.md)の旧処理フロー6-1から6-5を分離した仕様である。現在の黄金分割探索の処理フロー6・7から呼び出す。計算方法は[gridSearch.md](gridSearch.md)の対象画素のMSE評価と同様とする。

## 配置ファイル名

`depthFromDefocus.py`（`src/modules/`配下）

## 使用言語

Python

## C++版（2026-11-26）

- 宣言: `src/convertC++/include/depthFromDefocus.hpp`、実装: `src/convertC++/modules/depthFromDefocus.cpp`。
- `double calcDepthMSE(double depth, const Eigen::Tensor<double,3>& AIFImage, const FocalStack& focalStack, Eigen::Index y, Eigen::Index x);`
- 本文の引数順・単位・前提条件を適用し、doubleのMSE1つを返す。入力チェックは継続中のC++変換方針で省略し、呼び出し側が条件を保証する。Python固有の型・None・異常系ケースは適用しない。
- 処理フロー1〜6と目視チェック6項目を適用する。内部行列はMatrixXdのK×C。カーネル生成の第1戻り値だけを取得し、calcBlurPixelへx・yの順で渡す。両行列を転置したC×KをcalcMSEへ渡し、tupleの第1要素だけを返す。
- makeGaussianBlurKernelへは必須5引数だけを渡し、サイズ・閾値は省略する。ヘッダ上部の変更可能なdepthFromDefocusDefaults::maxKernelSize（初期17）・minBlurRadius（初期2）を呼び出し時に使用する。本関数に同じ設定を重複定義しない。

### C++版のテスト

- `src/other/test/calcDepthMSETest.cpp`で実関数と実補助関数を一括実行する。test.cppは変更しない。
- 個別1〜4: 本文の2画像・2チャネル・2×2共通入力を使用し、AIFそのまま32、AIF+1で25、別座標32、ゼロAIFで84を確認する。
- 個別5〜6: 合焦1画素9で0、入力255・生成0で65025を確認する。
- 個別7: 2画像・2チャネル・2×3入力で軸順を確認する。画像0はチャネルごとに1〜6・7〜12、画像1は(y,x)=(0,1)の2チャネルだけ20・40で他0、AIFは画像0。画素サイズ1の実恒等カーネルで期待MSE337。
- 統合1: 本文のsigma=2・既定17×17カーネルの既知入力で期待MSE0.12824364321614135。
- 統合2〜3: 同じ入力で公開設定をサイズ3・閾値2へ変更すると期待MSE1.3858249257145004（独立Decimal精度60桁）、次に閾値3へ変更すると恒等カーネルになり期待MSE81。実行後に元の設定へ戻し、関数の差し替えは行わない。
- 各ケースでdouble型・有限・非負・65025以下、固定期待値との一致（rtol=0、atol=1e-4）、入力画像・FocalStack全プロパティ保持、実行時のカーネル設定値を確認・表示する。
- C++では内部観測のためのAPIや関数置換を追加せず、固定期待MSEと目視の行列生成・転置順で接続を確認する。関連するカーネル生成・画素積和・MSEの専用C++テストも実行する。
- goldenSectionSearchのC++版からの呼び出しはgoldenSectionSearchTest.cppで、Z3・Z4の実MSEによる左右の選択・3回反復・上限停止・本文の終了深度を確認する。未検証: 実画像の最終深度推定精度。

## 実装段階

入力検証と処理フロー1〜6を実装する。既存のmakeGaussianBlurKernel()・calcBlurPixel()・calcMSE()をそのまま使用し、候補深度の実MSEを返す。既存の補助関数の処理は変更しない。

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

1. 入力からK・Cを取得し、元の画素値と生成画素値の格納用にshape (K, C)の配列focalPixels・blurPixelsをdtype=floatで用意する。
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
- 画像・光学値・座標はgoldenSectionSearch()と同じ条件・日本語例外メッセージで本関数自身が検証する。配列の型・浮動小数点要素・次元・空軸・有限性・画像値0〜255・C/H/W一致、光学値のfloat型・有限性・正値、合焦距離の型・shape・有限性・正値・焦点距離との関係を確認する。座標のboolを拒否する。
- depthはPythonのfloatまたはNumPyの浮動小数点スカラーとし、整数・boolを拒否する。精度を明示する型は使用しない。

|depthの違反条件|例外|メッセージ|
|---|---|---|
|None|TypeError|depthにNoneは指定できません|
|型違反|TypeError|depthは浮動小数点スカラーである必要があります|
|非有限値|ValueError|depthは有限値である必要があります|
|0以下|ValueError|depthは0より大きい必要があります|

## テスト方法

専用テストで実際の画素生成とMSE集約を確認する。goldenSectionSearchTest.pyでは実MSEによる左右の選択・3回反復・反復上限単独での停止を確認する。

`src/other/test/calcDepthMSETest.py`へ分離する。実関数へ入力を直接渡し、呼び出し先をモックへ置き換えない。既知計算に使う画像・行列の高さ・幅は4以下とし、近似比較はrtol=0.0・atol=1e-4とする。

### 個別テスト（正常系）

- MSEがPython float1つで、有限かつ非負であることを確認する。
- 複数画像・複数チャネルについて、画像順・チャネル順と同じ座標の対応を確認する。
- 同じ候補深度の独立計算による期待MSEと比較する。カーネルは呼び出し先のデフォルトサイズを使用し、テスト実行時の設定値を記録する。入力画像・MSE比較用の行列を高さ・幅4以下とする。
- 入力配列が保持されることを確認する。

### 異常系テスト

None・代表的な型違反、画像・座標・候補深度・光学条件への違反を1項目ずつ確認し、例外の型と日本語メッセージを比較する。整数深度・bool深度・bool座標も確認する。

### 統合テスト

実際のカーネル生成・画素畳み込み・MSE計算へ接続して既知出力と比較する。黄金分割探索との接続ではZ3・Z4に対応するMSEとして使用されることを確認する。

### 既知入力・期待出力

共通入力はshape (2,2,2,2)に1〜16を順に格納した焦点スタック、AIFはその先頭画像、depth=1.5、focalLength=0.05、focusDistance=[1,2]、apertureDiameter=0.01、pixelSize=1とする。画素値はdtype=floatで作成する。半径は閾値未満となり、実際の恒等カーネルが生成される。

|ケース|生成画素(C,K)|元画素(C,K)|期待MSE|
|---|---|---|---|
|y=0,x=1|[[2,2],[6,6]]|[[2,10],[6,14]]|32.0|
|同じ座標、AIF+1|[[3,3],[7,7]]|[[2,10],[6,14]]|25.0|
|y=1,x=0|[[3,3],[7,7]]|[[3,11],[7,15]]|32.0|
|y=0,x=1、AIF全要素0|[[0,0],[0,0]]|[[2,10],[6,14]]|84.0|

- 合焦する1画素9と同じAIFはMSE=0、入力255と生成0はMSE=65025を期待する。
- sys.settrace()でcalcMSE()へ渡る両行列を読み取り専用で観測し、shape・dtype・全値を上表と比較する。関数・引数・戻り値は差し替えず、元のトレース設定はfinallyで復元する。
- 非自明なGaussianの統合例は、焦点スタック1画素0、AIF1画素9、depth=4、focalLength=1、focusDistance=[2]、apertureDiameter=2、pixelSize=0.25とする。現在のデフォルト17・2ではsigma=2となる。中心重みは`1 / (sum(exp(-i*i/8), i=-8..8))**2`で、生成画素0.35811121626687616、期待MSE0.12824364321614135とする。Decimalの精度60桁で独立計算した値を固定する。
- 同一の2画像と同じAIF・画素サイズ1をgoldenSectionSearch()へ渡し、実MSE=0による初回左点1.381966011250105を確認する。

## 処理フロー目視チェックリスト

- [ ] 配列を用意してから各画像の処理を開始している。
- [ ] 画像kの元の対象画素値を格納し、同じ画像kの光学パラメータでカーネルを生成している。
- [ ] カーネル生成時にmaxKernelSize・minBlurRadiusを省略し、呼び出し先の定数由来のデフォルト値を使用している。
- [ ] カーネル生成の後にcalcBlurPixel()を座標x・yの順で呼び出している。
- [ ] 全画像の画素値を格納してから両配列を転置してcalcMSE()へ渡している。
- [ ] 探索や区間更新を行わず、取得したMSE1つを返している。

## 未確定事項

今回の実装に必要な未確定事項はない。入力検証・作業配列のdtype=float・既知値テストの作成方針はユーザー承認済み。

## 保存済みコードとの確認結果

今回の確認時点では、makeGaussianBlurKernel()の保存済みコードは`maxKernelSize: int = 17, minBlurRadius: int = 2`と直接記述され、同関数の仕様書も数値のデフォルト値のみを記載している。ユーザー指定の定数管理方針を本仕様へ反映し、calcDepthMSE()からは設定引数を省略する。本依頼ではmakeGaussianBlurKernel()のコード・仕様書は変更しない。
