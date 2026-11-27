# gridSearch 関数

nearからfarまで等間隔に並べた深度候補について、対象画素(y, x)の生成ボケ画像と入力焦点スタックのMSEを比較する。MSEが最小の候補を選び、黄金分割探索へ渡す近側・遠側の候補深度を返す。

配置ファイル名: `depthFromDefocus.py`
使用言語: Python

## C++版（2026-11-25）

- 宣言: `src/convertC++/include/depthFromDefocus.hpp`、実装: `src/convertC++/modules/depthFromDefocus.cpp`。
- `std::tuple<double,double,Eigen::MatrixXd,Eigen::MatrixXd,Eigen::VectorXd,Eigen::VectorXd> gridSearch(const Eigen::Tensor<double,3>& AIFImage, const FocalStack& focalStack, Eigen::Index y, Eigen::Index x, int maxKernelSize = depthFromDefocusDefaults::maxKernelSize, double near = depthFromDefocusDefaults::nearDepth, double far = depthFromDefocusDefaults::farDepth, int SamplingNum = depthFromDefocusDefaults::depthSamplingNum);`
- CHWのTensor画像と実FocalStackを受け取り、optNear、optFar、focalPixels、blurPixels、候補順のMSEResult、候補深度配列depthSamplesの順で返す。追加行列はMatrixXdの(K,C)で、最後に評価した候補（depth=far）の値を返す。最小候補の行列ではない。両候補配列はSamplingNum要素のVectorXdで、同じインデックスが対応する。座標はy・xの順。画像・スタックの全プロパティを変更しない。
- 入力チェックは既存C++方針で省略し、本文の前提条件を呼び出し側が保証する。Python固有の型・None・異常系ケースは適用しない。
- 本文の処理フロー1〜10と目視チェック8項目を適用する。linspaceはVectorXd::LinSpaced、argminは昇順走査して厳密な減少時だけインデックスを更新する処理へ置き換え、同点時は先頭を保つ。フロー3では行列をループ外で用意し、候補ごとに全要素を上書きする。フロー10と最後の目視項目はoptNear、optFar、focalPixels、blurPixels、MSEResult、depthSamplesの順に返すことを確認する。Python版の戻り値は変更しない。
- カーネル生成とMSEの補助出力は使用せず、どちらもtupleの第1要素だけを取得する。focalPixels・blurPixelsはK×C、calcMSEへは両方を転置したC×Kを渡す。calcBlurPixelへはx・yの順に渡す。
- ヘッダ上部へ変更可能なinline変数nearDepth=0.1、farDepth=10.0、depthSamplingNum=100を追加する。サイズは既存のmaxKernelSize=17を参照する。カーネル生成へのminBlurRadiusは本文どおり2を明示指定する。

### C++版のテスト

- `src/other/test/gridSearchTest.cpp`で実関数と実補助関数を一括実行する。
- ユーザー指定の表示プログラムは`src/convertC++/test.cpp`へ配置する。AIF画像`(2,3,3)`、焦点スタック`(2,2,3,3)`、座標`y=1,x=1`、`maxKernelSize=3`、`near=1.0,far=5.0,SamplingNum=5`を使用する。画像値は0〜20の固定整数、光学値はfocalLength=0.05、focusDistance=[1.0,2.0]、apertureDiameter=0.01、pixelSize=0.000005とする。用意済みの入力を実gridSearchへ渡し、optNear、optFar、focalPixels、blurPixels、MSEResult、depthSamplesだけを表示する。追加行列は最終候補5mの値で、focalPixels=[[5,15],[6,16]]、blurPixelsは両画像とも[5,15]を期待する。画像が各チャネルの中央に対して線形に並び、対称カーネルでは中央値が保持されるため、数学上のMSEは全候補0.5、候補深度は[1,2,3,4,5]。実計算では丸め誤差によりMSEに微小差が生じるため、区間は返却MSEを厳密比較した最小候補の隣接深度と照合する。今回の実行では3mと5mが0.49999999999999911で最小となり、先頭の3mによる区間(2,4)を返した。
- 個別1〜4: 2画像・2チャネル・2×2の1〜16と先頭画像のAIF、画素サイズ1、y=0・x=1。既定省略・既定明示ではMSE全100要素32と区間(0.1,0.2)、候補[1,2,3]は(1,2)、2候補・サイズ1は(1,3)を確認する。
- 個別5: 2画像・2チャネル・2×3画像を用い、y=0・x=1でMSE全3要素337を確認する。AIFは先頭画像、画像0はC=0が1〜6、C=1が7〜12。画像1は対象画素だけC=0が20、C=1が40、その他0。座標順・画像順・チャネル対応を確認する。
- 個別6〜8: 本文の1画素9の合焦候補が先頭・内部・末尾となる3ケース。独立Decimal計算（60桁）の全候補MSEと区間を比較する。
- 個別9: 公開設定をサイズ1・near=1・far=3・候補数2へ変更し、省略呼び出しがMSE[32,32]・区間(1,3)を返すことを確認し、設定を戻す。
- 統合1: makeGaussianBlurKernel仕様の既知入力と候補[1,2,3]でMSE[10,2.2035441384018838,2.2453635274327951]・区間(1,3)を確認する。
- 統合2〜4: 本文の3×3インパルス画像と独立計算した1・3・5mのボケ画像を用い、候補5要素すべてのMSE、先頭・内部・末尾の唯一の最小候補と期待区間を確認する。
- 6戻り値の型、MSE配列の要素数・有限・非負、探索範囲内の区間、固定期待値、全入力保持を検証する。depthSamplesも全ケースで型・要素数・有限・昇順・両端を確認し、固定候補配列（既定は0.1,0.2,...,10.0、2候補は[1,3]、3候補は[1,2,3]、5候補は[1,2,3,4,5]）と比較する。MSE配列との要素数・インデックスの対応も確認する。浮動小数点比較はrtol=0、atol=1e-4、型・要素数は完全一致。
- 関連するmakeGaussianBlurKernel・calcBlurPixel・calcMSEの専用C++テストも実行する。C++では内部変数を観測するためのAPIや関数置換を追加せず、全候補MSEの既知値と目視の行列生成・転置順で接続を確認する。
- 追加2行列は全ケースで型MatrixXd・shape(K,C)・有限・値域0〜255・固定期待値を確認する。共通入力はfocalPixels=[[2,6],[10,14]]、blurPixels=[[2,6],[2,6]]。長方形は[[2,8],[20,40]]と[[2,8],[2,8]]。個別6〜8の最終生成画素は独立Decimal計算の1.0058722558643327、1.023643889457404、9。統合1は元画素[[2],[4]]、生成画素[[1.2994808675949028],[6]]。統合2〜4は最終候補5mの生成画素1.1208086804222452を返すことを確認する。表示プログラムも既存入力を保持して6出力を受け取り、追加行列を表示する。
- 取得区間のC++版goldenSectionSearchへの受け渡しと、同点入力の終了深度はgoldenSectionSearchTest.cppの統合1〜2で確認する。optimizeDepthMapのC++版からの呼び出し・深度マップへの接続はoptimizeDepthMapTest.cppの6ケースで確認する。未検証: 実画像の最終深度精度。

## 実装段階

本関数、makeGaussianBlurKernel()、calcBlurPixel()、calcMSE()は実装済み。呼び出し契約は[optimizeDepthMap.md](optimizeDepthMap.md)に合わせる。

カーネル生成は光学値・閾値に応じた正規化カーネルを返す。画素畳み込みは画像外を0として局所積和を計算し、入力AIF画像の要素型を保持したshape (C,)の配列を返す。詳細は[calcBlurPixel.md](calcBlurPixel.md)を参照する。

実MSEが最小になる候補を選ぶ。同点時は先頭を優先する。専用テストの共通入力では画素サイズを1とし、全候補で同じ恒等カーネルになるため同点となる。唯一の最小候補が先頭・内部・末尾になるケースも実入力で検証する。黄金分割探索を含む最終深度の精度とは分けて扱う。

## 使用外部ライブラリ・モジュール

- NumPy: 深度サンプル、画像、候補ごとのMSEの配列に使用する。
  - 呼び出し方: `import numpy as np`

## 使用独自クラス

- `FocalStack`: K枚の焦点スタック画像と撮影時の光学パラメータを保持する。
- 仕様書: [myUniqueClass.md](myUniqueClass.md)

## 引数

|引数名|型|shape|要素の型|説明|
|---|---|---|---|---|
|AIFImage|np.ndarray|(C, H, W)|float|現在のAIF画像全体。周辺画素を含む畳み込みに用いる|
|focalStack|FocalStack|-|-|画像imgと撮影時の光学パラメータを保持する焦点スタック|
|y|int|-|-|対象画素の行。0以上H未満|
|x|int|-|-|対象画素の列。0以上W未満|
|maxKernelSize|int|-|-|局所Gaussianカーネルの一辺の長さ。1以上の奇数。デフォルト17|
|near|float|-|-|有限かつ0より大きい最小候補深度。単位m。デフォルト0.1|
|far|float|-|-|有限かつnearより大きい最大候補深度。単位m。デフォルト10.0|
|SamplingNum|int|-|-|2以上の深度サンプル数。デフォルト100|

Kは画像枚数、Cはチャネル数、H・Wは高さ・幅。`focalStack.img`はshape `(K, C, H, W)`とし、AIF画像とC・H・Wを対応させる。画像全体とFocalStackを渡し、対象画素の値だけを切り出して入力しない。

## ハイパーパラメータ

本関数の引数の末尾へまとめ、必須のAIFImage・focalStack・y・xの後へ以下の順で配置する。各引数にデフォルト値を設定し、省略時にも単独で呼び出せるようにする。

|パラメータ名|型|デフォルト値|単位|説明|
|---|---|---|---|---|
|maxKernelSize|int|17|pixel|局所Gaussianカーネルの一辺の長さ|
|near|float|0.1|m|深度サンプルの始点。親のNEAR_DEPTHに対応|
|far|float|10.0|m|深度サンプルの終点。親のFAR_DEPTHに対応|
|SamplingNum|int|100|-|両端を含む等間隔サンプルの総数。親のDEPTH_SAMPLING_NUMに対応|

黄金分割探索の最大反復回数・許容誤差は本関数の引数ではない。

## 戻り値

|戻り値名|型|shape|要素の型|単位|説明|
|---|---|---|---|---|---|
|optNear|float|-|-|m|黄金分割探索へ渡す近側の候補深度|
|optFar|float|-|-|m|黄金分割探索へ渡す遠側の候補深度|
|MSEResult|np.ndarray|(SamplingNum,)|float|-|昇順の各深度候補に対応するMSE。テスト確認用|

戻り値は`optNear, optFar, MSEResult`の順の3つ。MSEResult[i]はnp.linspace(near, far, SamplingNum)[i]のMSEに対応する。深度マップや最適候補そのものの深度は返さない。

- 最適候補が内部の場合: 直前と直後のサンプルを返す。
- 最適候補が先頭の場合: 先頭とその直後のサンプルを返す。
- 最適候補が末尾の場合: その直前と末尾のサンプルを返す。

## 処理フロー

1. `np.linspace(near, far, SamplingNum)`を呼び出し、両端を含む昇順の候補配列depthSamplesを作成する。
2. 候補数に対応するMSE保存用配列MSEResultを用意する。
3. for文でdepthSamplesから候補インデックスiと候補深度depthを取り出し、処理フロー4から7を繰り返す。候補ごとに各画像の画素値を格納するfocalPixels・blurPixelsを用意する。
4. for文で焦点スタックの各画像をインデックスkとともに取り出す。対象座標(y, x)の全チャネル値をfocalPixels[k]へ格納し、その画像について処理フロー5から6を行う。
5. `makeGaussianBlurKernel()`へ候補深度depth、焦点距離、画像kの合焦距離、レンズ開口径、ピクセルサイズの順に渡し、末尾に`maxKernelSize=maxKernelSize`と`minBlurRadius=2`を指定してblurKernelを取得する。
6. `calcBlurPixel(AIFImage, blurKernel, x, y)`を呼び出し、返された全チャネルの画素値をblurPixels[k]へ格納する。
7. 全K画像の画素値が揃った後、`calcMSE(blurPixels.T, focalPixels.T)`を呼び出し、返されたMSEをMSEResult[i]へ格納する。
8. `np.argmin(MSEResult)`を呼び出し、最小MSEの候補インデックスoptMSEIdxを取得する。同点の場合は最初のインデックスとなる。
9. optMSEIdxが先頭・末尾・内部のどれかを判定し、戻り値の規則に従ってoptNear・optFarを取得する。
10. optNear・optFarをPythonのfloat値とし、optNear・optFar・MSEResultの順に返す。

Gaussianボケ半径・カーネル生成の詳細はmakeGaussianBlurKernel()へ、対象画素の畳み込みはcalcBlurPixel()へ分離する。MSE計算は既存のcalcMSE()へ任せる。ここでは概要と入出力・呼び出しのみを定め、未確定の補助関数のアルゴリズムは補完しない。

### 内部変数

|変数名|型|shape|要素の型|説明|
|---|---|---|---|---|
|depthSamples|np.ndarray|(SamplingNum,)|float|両端を含む昇順の候補深度|
|i|整数インデックス|-|-|現在の候補の位置|
|depth|浮動小数点スカラー|-|-|現在の候補深度。単位m|
|k|整数インデックス|-|-|焦点スタック内の画像の位置|
|focalPixels|np.ndarray|(K, C)|float|各画像の対象座標の元の画素値|
|blurPixels|np.ndarray|(K, C)|float|各画像の条件で生成した対象座標のボケ画素値|
|blurKernel|np.ndarray|(maxKernelSize, maxKernelSize)|float|現在の候補深度と画像の光学パラメータに対応する局所カーネル。デフォルトは(17, 17)|
|MSE|float|-|-|対象画素について全K画像・全Cチャネルで平均した二乗誤差|
|MSEResult|np.ndarray|(SamplingNum,)|float|各候補に対応するMSE|

focalPixels・blurPixelsは、どちらも画像順を第1軸、チャネル順を第2軸に揃える。これらは画像全体ではなく、K画像の同一座標の値をまとめた内部行列である。calcMSE()には転置してshape (C, K)で渡す。補助関数間の座標引数順に注意し、gridSearch()の入力はy・x、calcBlurPixel()の呼び出しは指定されたx・yとする。

## 使用関数の呼び出し

### makeGaussianBlurKernel()

1画像の撮影時の光学パラメータと候補深度から、対象画素のボケ生成に用いる局所Gaussianカーネルを取得する。

専用仕様書: [makeGaussianBlurKernel.md](makeGaussianBlurKernel.md)。既存optimizeAIFImage.mdの同名関数は巨大なカーネル行列を返す旧仕様であり、この局所カーネル生成と同じ契約とはみなさない。名称を統一するか変更するかは別途確認する。

#### 入力

引数は次の表の順で渡す。末尾の設定引数は`maxKernelSize=17`、`minBlurRadius=2`とし、デフォルト値を設定する。

|引数名|型|shape|要素の型|単位|説明|
|---|---|---|---|---|---|
|depth|浮動小数点スカラー|-|-|m|現在の候補深度|
|focalLength|float|-|-|m|focalStack.focalLength|
|focusDistance|浮動小数点スカラー|-|-|m|focalStack.focusDistance[k]|
|apertureDiameter|float|-|-|m|focalStack.apertureDiameter|
|pixelSize|float|-|-|m/pixel|focalStack.pixelSize|
|maxKernelSize|int|-|-|pixel|末尾の設定引数。カーネルの一辺の長さ。デフォルト17|
|minBlurRadius|int|-|-|pixel|最小ボケ半径閾値。錯乱円の半径がこの値未満であれば0にクリッピングする。デフォルト2|

minBlurRadiusは0以上のint型で、makeGaussianBlurKernel()への入力に限る。gridSearch()の公開引数には追加しない。半径0またはminBlurRadius未満の場合は中心だけ1のカーネルを返し、正の半径が閾値と等しい場合は通常のGaussian計算を行う。閾値へ切り上げる処理ではない。光学値は有限かつ正、focusDistance > focalLengthを満たすことも専用仕様に定める。

gridSearch()で受け取ったmaxKernelSizeを、同名のキーワード引数で渡す。固定値17を常に渡して呼び出し元の指定を無視しない。補助関数を単独で呼び出して末尾の設定引数を省略した場合は、カーネルサイズ17、最小ボケ半径閾値2pixelを使用する。

#### 出力

|戻り値名|型|shape|要素の型|説明|
|---|---|---|---|---|
|blurKernel|np.ndarray|(maxKernelSize, maxKernelSize)|float|1画像・1候補深度に対応する局所Gaussianカーネル。デフォルトは(17, 17)|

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

カーネルの正規化・半径0のカーネル構成・画像境界などの詳細は別仕様書で定める。

### calcBlurPixel()

AIF画像全体と局所カーネルを使用し、対象座標の全チャネルの畳み込み結果だけを返す。画像全体のボケ画像は返さない。

専用仕様書: 未作成。詳細な畳み込み方法・境界条件は別仕様書で定める。

#### 入力

|引数名|型|shape|要素の型|説明|
|---|---|---|---|---|
|AIFImage|np.ndarray|(C, H, W)|float|畳み込みに必要な周辺画素を含む画像全体|
|blurKernel|np.ndarray|(maxKernelSize, maxKernelSize)|float|makeGaussianBlurKernel()から取得した局所カーネル|
|x|int|-|-|対象画素の列|
|y|int|-|-|対象画素の行|

#### 出力

|出力名|型|shape|要素の型|説明|
|---|---|---|---|---|
|blurPixel|np.ndarray|(C,)|float|対象座標の全チャネルのボケ画素値。blurPixels[k]へ格納する|

```python
blurPixels[k] = calcBlurPixel(AIFImage, blurKernel, x, y)
```

### calcMSE()

生成画素と元の画素の対応要素を比較し、全K画像・全Cチャネルについて平均した二乗誤差を返す。詳細は[calcMSE.md](calcMSE.md)を参照する。

#### 入力

|引数名|型|shape|要素の型|説明|
|---|---|---|---|---|
|blurStack|np.ndarray|(C, K)|float|blurPixels.T。対象画素の生成値。全要素は有限かつ0以上255以下|
|allImg|np.ndarray|(C, K)|float|focalPixels.T。入力焦点スタックの対象画素の値。画像順とチャネル順を生成値と一致させる|

#### 出力

|戻り値名|型|shape|要素の型|説明|
|---|---|---|---|---|
|MSE|float|-|-|対応要素の二乗誤差の総和をC×Kで割ったPython float値|

```python
MSE = calcMSE(blurPixels.T, focalPixels.T)
MSEResult[i] = MSE
```

calcMSE()は全要素の平均二乗誤差を計算する。計算式と入力検証の詳細は[calcMSE.md](calcMSE.md)を参照する。

## 呼び出し元での使用例

`optimizeDepthMap()`の各画素の処理で、次のように呼び出す。

```python
optNear, optFar, _ = gridSearch(
    AIFImage, focalStack, y, x,
    maxKernelSize=17, near=NEAR_DEPTH, far=FAR_DEPTH,
    SamplingNum=DEPTH_SAMPLING_NUM,
)
```

末尾4引数は省略可能であり、その場合は本仕様のデフォルト値を使用する。

## 前提条件・例外

- 画像の型・shape・値域とFocalStackの光学パラメータは`optimizeDepthMap.md`および`myUniqueClass.md`の条件を参照する。
- y・xはint型で、それぞれ画像内の行・列を指す。画像を変更しない。
- near・farは有限値であり、`0 < near < far`を満たす。near=0、near=far、near>farは許容しない。
- SamplingNumは2以上の整数とする。2候補の場合は先頭・末尾のどちらが最適でも、その2候補を近側・遠側の順に返す。
- maxKernelSizeは1以上の奇数の整数とする。0以下・偶数は許容しない。
- 型違反・None入力はTypeError、shape・値域・座標範囲・数値条件違反はValueErrorを、日本語メッセージ付きのraiseで送出する。個別のメッセージは下表とoptimizeDepthMap.mdに従う。
- 指定外の補助関数の仮置きには詳細な入力検証やアルゴリズムを追加しない。本関数は画像と光学パラメータをoptimizeDepthMap.mdと同じ条件で検証する。
- y・x・maxKernelSize・SamplingNumのbool値は整数引数として受け付けず、TypeErrorとする。

### 本関数固有の例外メッセージ

画像・光学値のメッセージはoptimizeDepthMap.mdに従う。nameは対象の引数名に置き換える。

|条件|例外|メッセージ|
|---|---|---|
|整数引数の型違反・None・bool|TypeError|nameはint型である必要があります|
|near・farの型違反・None|TypeError|nameはfloat型である必要があります|
|yが範囲外|ValueError|yは0以上画像の高さH未満である必要があります|
|xが範囲外|ValueError|xは0以上画像の幅W未満である必要があります|
|maxKernelSizeが0以下または偶数|ValueError|maxKernelSizeは1以上の奇数である必要があります|
|SamplingNumが2未満|ValueError|SamplingNumは2以上である必要があります|
|near・farが非有限値|ValueError|nameは有限値である必要があります|
|深度範囲が不正|ValueError|深度範囲は0 < near < farを満たす必要があります|

## テスト方法

### 配置・共通規則

- 本実装の専用テストは`src/other/test/gridSearchTest.py`へ配置し、全ケースを1回で実行する。
- 実関数へ入力を直接渡し、モックや仮置きの差し替えは行わない。
- 既知計算に用いる画像・行列は行数・列数ともに4以下とし、近似比較はrtol=0.0、atol=1e-4を使用する。
- 入力全要素、実行コード、期待条件・期待出力・実際の出力、比較、合否と分類別集計を日本語で表示する。

### 現在の接続テストの確認範囲

- `optimizeDepthMapTest.py`の個別テスト5・6は、末尾引数を省略した場合と同値を明示した場合の(0.1,0.2)、Python float型2つ、入力保持を比較する。
- 専用テストでは候補[1,2,3]での(1,2)、2候補時の(1,3)、最小カーネル1、dtype=floatの2画像・2チャネルと別座標を入力する。補助関数へも直接入力し、型・shape・既知の積和を確認する。
- sys.settrace()による読み取り専用観測で、calcMSE()へ渡す行列(C,K)の型・要素型・全値と、候補数分の評価を確認する。入力・戻り値・ローカル変数・呼び出し先は変更せず、元のトレースをfinallyで復元する。
- 2画像・2チャネル・2×2画像の1〜16をdtype=floatで入力し、画素サイズ1、他の光学値は専用テストの正常値を使用する。全候補が閾値未満のカーネルとなり、(y,x)=(0,1)でのfocalPixels.Tの期待値は[[2,10],[6,14]]、blurPixels.Tの期待値は[[2,2],[6,6]]とする。候補数3ならこのMSE入力が3回観測される。
- 同点の確認用の共通入力は画素サイズ1とする。MSEの計算自体はcalcMSETest.pyの固定期待値で確認する。
- 個別テスト8〜10では1画像・1チャネル・1画素の値9、深度候補[1,2,3]、カーネルサイズ3、開口径8、画素サイズ0.25を使用する。合焦距離と焦点距離の組は(1,0.5)、(2,1)、(3,1)とする。合焦候補のみMSE=0で、それ以外は半径が閾値以上となり、画像外の0の寄与で生成画素が9未満となる。先頭・内部・末尾の期待区間はそれぞれ(1,2)、(1,3)、(2,3)とする。モックは使用しない。

### 3×3画像で探索経過を表示する小規模テスト

- ユーザー指定により`src/other/test.py`で3×3画像・カーネルサイズ3・焦点スタック1枚を使用する。
- AIF画像は1チャネルの中央画素だけ9、他は0。焦点スタックは中央3×3へ光が広がった異なる画像とする。
- 焦点距離1m、合焦距離6m、開口径30m、画素サイズ0.25m/pixel、候補深度[1,2,3,4,5]mではsigmaは[60,24,12,6,2.4]pixelとなる。計算確認用の値であり、実カメラの設定とは区別する。
- 各sigmaについてa=exp(-1/(2*sigma**2))とし、9倍した正規化Gaussianの角・辺・中央を9*[a*a,a,1]/(1+2*a)**2で独立に計算し、固定値のボケ画像を入力する。対象関数の出力を期待値生成へ流用しない。
- 呼び出しは中央座標y=1・x=1、maxKernelSize=3、near=1.0、far=5.0、SamplingNum=5として実関数へ直接渡す。near・farは既存APIの型条件に合わせてfloatで指定する。
- 3ケースとも入力画像が異なること、全候補の評価、唯一の最良候補がそれぞれ1・3・5mであること、そのMSEがatol=1e-4以内で0、区間が(1,2)・(2,4)・(4,5)であること、戻り値の型と入力保持を検証する。
- 小規模テストは3戻り値を直接受け取り、np.linspace(1.0,5.0,5)とMSEResultを同順で一覧表示する。最良候補は返却されたMSE配列のargminから求める。トレースによる内部観測は使用しない。
- 候補の中央画素の固定期待値[1.0001851980454657,1.0011579098027854,1.0046376702720943,1.0186473152595836,1.1208086804222452]と入力中央画素との差の二乗を期待MSEとし、全5要素をrtol=0.0、atol=1e-4で比較する。配列の型・shape・有限性・非負も検証する。
- 目視では入力作成→実関数実行→3戻り値の受け取り→深度順の一覧表示→期待値との比較の順を確認する。画像更新の反復や最終的な深度精度の評価は対象外。

### 本実装で確認する項目

- 個別テスト: Python float値2つをoptNear・optFarの順、その後にMSE配列を返し、near <= optNear < optFar <= farを満たすことを確認する。専用テストとoptimizeDepthMapTest.pyの直接呼び出しも3戻り値、MSE配列の型・shape・有限性・非負を確認する。
- 正常系: 画像の同じ座標を対象に、末尾条件を省略した場合と同値を明示した場合の出力が一致することを確認する。
- 端点: 最小MSEの候補が先頭・末尾の場合に、指定された隣接2サンプルを返すことを確認する。内部の最小候補では直前・直後を返すことを確認する。
- 統合テスト: `optimizeDepthMap()`から呼び出し、取得区間が`goldenSectionSearch()`へ渡ることを確認する。
- 専用の統合テスト1では画素サイズ1の共通入力で正の実MSEが全候補で同点となる。区間[0.1,0.2]を黄金分割で100反復した深度が下限0.1へ近づくことをrtol=0、atol=1e-4で確認する。実画像の精度評価とは区別する。
- 補助関数との接続: focalPixels・blurPixelsのshape (K,C)、calcBlurPixel()の出力(C,)、calcMSE()へ渡す転置行列(C,K)の型・shape・画像順・チャネル順と、MSEの保存先を自動検証する。calcMSE()の計算精度は同関数の専用テストで検証する。
- 異常系: None、不適切な型の代表1種類、型・shape・座標・候補数・探索範囲など確定した条件に違反する入力を、1項目ずつ検証する。
- 探索条件の境界: SamplingNum=2とmaxKernelSize=1を正常系に含める。SamplingNumの1・0・負値、maxKernelSizeの0・負値・正の偶数、nearの0・負値、near=far、near>far、near・farそれぞれのNaN・正負の無限大を異常系で個別に確認する。
- 既知の深度真値や画素MSE、端点が最小になる具体的な入力は、ボケ生成条件と補助関数の仕様を確定してから作成する。未確定の画像を真値が分かる入力として扱わない。

## 処理フロー目視チェックリスト

- [ ] 全深度候補とMSE保存用配列を用意してから候補ごとの反復を開始している。
- [ ] 候補ごとに対象画素のMSE計算を呼び出し、対応するインデックスへ格納している。
- [ ] 各画像についてカーネル生成の後にcalcBlurPixel()を呼び出し、画像順に画素値を格納している。
- [ ] カーネル生成へ候補深度・焦点距離・合焦距離・開口径・ピクセルサイズの順に渡し、末尾へmaxKernelSizeとminBlurRadiusを指定している。
- [ ] 全画像の画素値を格納した後、元の画素値と生成画素値をともに転置してcalcMSE()へ渡している。
- [ ] 全候補を評価した後に最小MSEのインデックスを取得している。
- [ ] 最小候補の先頭・末尾・内部に応じて、指定された隣接候補を取り出している。
- [ ] optNear、optFar、MSEResultをこの順に返している。

## 未確定事項

1. 局所カーネル生成makeGaussianBlurKernel()と、旧仕様の巨大行列を返す同名関数との名称・役割の整理。
2. calcBlurPixel()の専用仕様書と画像境界・畳み込みの詳細。カーネル生成の半径・閾値・正規化・座標はmakeGaussianBlurKernel.mdへ記載した。
3. 補助関数固有の例外メッセージ。minBlurRadiusは0以上のint型、デフォルト2pixelで確定済み。calcMSE()の型・値域・数値精度は同関数の仕様に従う。
4. 補助関数の詳細を踏まえた具体的な既知入力・出力。本関数の呼び出しコードと数値条件、同点時の先頭候補選択は確定済み。

## 参考内容

根拠は`optimizeDepthMap.md`の「使用関数の呼び出し / gridSearch()」と、参考内容の「gridSearch関数」。そこにあるボケ半径・Gaussian・画素MSEの数式は、補助関数の詳細仕様へ引き継ぐ資料とする。旧FocalStack配列・平坦化画像・カーネルサイズの不整合を、そのまま本仕様の入出力へ持ち込まない。
