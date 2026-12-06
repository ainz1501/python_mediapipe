# alternatingMinimization  関数
各画素の深度をまとめた深度マップと全ての画素が合焦しているAIF画像を交互に最適化していく

配置ファイル名: depthFromDefocus.py
使用言語: python

## C++版（2026-11-29）

- 宣言: `src/convertC++/include/depthFromDefocus.hpp`、実装: `src/convertC++/modules/depthFromDefocus.cpp`。
- `std::tuple<Eigen::MatrixXd,Eigen::Tensor<double,3>,Eigen::MatrixXd,Eigen::MatrixXd,double,Eigen::MatrixXd> _alternatingMinimization(const Eigen::Tensor<double,3>& initialAIFImage, const FocalStack& focalStack);`。入力はCHW TensorとKCHW FocalStack。ユーザー指定により返却順は最終深度(H,W)、画像(C,H,W)、I(C,HW)、blurStack(C,KHW)、MSE、GSSiterationMap(H,W)の6要素とする。全入力は変更しない。
- I・blurStack・MSE・GSSiterationMapを反復外で保持し、フロー7・8で同じ変数へ代入する。フロー9と目視の返却項目はこの6要素の順に読み替える。Iは最終更新後画像を平坦化した行列、blurStackとMSEは終了判定に実際に使用した最終周回の値。Pythonの2出力は変更しない。
- 本文の処理フロー1〜9と目視10項目を適用する。目視4項目目の旧「更新画像1つ」は、iterationTimesを第4引数で渡してoptimizeAIFImageの5要素tupleから先頭画像と第2要素の次回回数を取得することに読み替える。optimizeDepthMapの第1要素をdepthMap、第5要素をGSSiterationMapへ格納し、calcMSEはtuple先頭だけを使用する。
- 既存の変更可能なヘッダ上部の設定へ`fistaInitialIterationTimes=200`、`goalMSE=0.01`、`epoch=40`を追加する。epochは1以上、goalMSEは有限非負を呼び出し側が保証する。公開引数に追加せず、反復内で回数を初期化・二重増加しない。
- 入力チェックは従来のC++方針で省略し、本文の前提条件を呼び出し側が保証する。計算不能例外は実補助関数のstd::domain_errorをそのまま伝播する。モックや仮置きは使用しない。
- `src/other/test/alternatingMinimizationTest.cpp`で個別1〜6に2画像2チャネル横長平均、1画像の0/255境界、別初期画像、縦長、1画像2×2、ゼロ1画素を入力する。深度の型・shape・有限性・既定探索範囲と、画像の型・shape・値域・固定期待値・入力保持を確認する（rtol=0、atol=1e-4）。
- ユーザー指定の形状確認用入力は`src/convertC++/test.cpp`へ配置する。initialAIFImageは`(2,2,3)`でチャネル0が行優先21〜26、チャネル1が31〜36。スタックは`(2,2,2,3)`で画像0が1〜6・11〜16、画像1が101〜106・111〜116とする。光学値はfocalLength=0.05、focusDistance=[1,2]、apertureDiameter=0.01、pixelSize=1.0とし、既定探索範囲内でボケなしのカーネルを使って配置順を追いやすくする。内部Iは(C,HW)、J・blurStackは(C,KHW)とする。対象関数を呼び出し、depthMap、AIFImage（チャネル別）、I、blurStackの形状と要素、およびMSEを表示する。余分な入力表示や合否表示は追加しない。更新画像の期待値はチャネル0が51〜56、チャネル1が61〜66で、Iは同じ行優先順、blurStackは各行を2枚分連結した値、MSEは2500となる。
- 各正常系で実際に返されたI・blurStack・MSEの型・shape・有限性と固定期待値を直接比較する。さらに最終深度から実カーネルを再取得し、返却画像を画素順y*W+xで並べたI・実行列積blurStack・実MSEとの一致も比較する。周回ごとの状態の自動観測とは区別する。
- 個別5は初回の不一致入力に対する深度0.1と更新後MSE=0、個別6は深度0.13819660112501053とMSE=0を確認する。個別7は本文の非自明なカーネルを実optimizeAIFImageへ直接渡し、正規方程式の固定解と次回210を確認する。統合1は実initAIFImageの画像を本関数へ直接渡し、0/255の2画像の平均127.5を確認する。
- Python固有の入力異常とsys.settraceは適用しない。40周回の上限、MSE条件、初回200・次回回数の引き継ぎと内部の呼び出し順はソース目視で確認する。上限までの実行回数や周回ごとの内部状態を自動観測したとは報告しない。テストでは設定を変更しない。
- 関連するoptimizeAIFImage・makeGaussianFullKernel・calcMSEの専用C++テストも実行する。depthFromDefocusからの実統合はdepthFromDefocusTest.cppで確認する。任意の実画像での深度精度・最適化収束は未検証。

### 第6戻り値GSSiterationMap（2026-12-06確定）

- 型はEigen::MatrixXd、shapeは(H,W)。各要素は最後に実行した_optimizeDepthMap()の黄金分割探索の完了反復回数であり、周回をまたいだ累積値ではない。最終AIF更新後の画像で再探索した値でもない。
- 処理フロー1で(H,W)の行列を用意し、処理フロー4で_optimizeDepthMap()の第1・第5戻り値をdepthMap・GSSiterationMapとして取得する。処理フロー9で既存5要素の末尾へ追加して返す。
- 専用C++テストの個別1・3・4・5および統合1では全要素100、個別2・6では全要素1の固定期待行列と完全一致を確認する。第6要素の型、shape、有限性、全整数値も確認する。個別7は_optimizeAIFImage()の専用ケースのため対象外。
- Python拡張の_alternatingMinimization()も6要素tupleを返し、型スタブを同じ順序へ更新する。Pythonで実装されたsrc/modules/depthFromDefocus.pyの公開契約は変更しない。
- 目視では深度更新の戻り値を同じ周回で取得し、最終周回の行列を末尾へ返す呼び出し順を確認する。
- 完了確認: 既存5戻り値との不一致を解消し、C++専用8ケース、Pythonの6出力接続ケースが合格した。従来のC++版目視10項目に加えて、反復回数行列を同じ深度更新から取得し末尾へ返す順を確認済み。

## 使用外部ライブラリ・モジュール
- NumPy: AIF画像の変形とボケ画像の行列積に使用する。
    - 呼び出し方: `import numpy as np`

## 使用独自クラス
- FocalStack: 焦点スタックを保存する変数に使用

## 引数
|引数名|型|shape|要素の型|説明|
|---|---|---|---|---|
|initialAIFImage|np.ndarray|(C, H, W)|float|`initAIFImage`により作成したAIF画像|
|focalStack|dfd.FocalStack|-|-|焦点スタックに含まれる複数枚の画像と光学パラメータ|

## ハイパーパラメータ
記述箇所: `depthFromDefocus.py`の`GOAL_MSE`と`EPOCH`。この段階では既定値0.01、40を使用し、引数には追加しない。
|パラメータ名|型|デフォルト値|説明|
|---|---|---|---|
|goalMSE|float|0.01|反復の終了条件として使用する平均二乗誤差距離|
|epoch|int|40|交互最小化の反復回数の上限|

## 戻り値
|戻り値名|型|shape|要素の型|説明|
|---|---|---|---|---|
|depthMap|np.ndarray|(H, W)|float|各シーンの画素におけるカメラ中心（レンズ）からの深度情報|
|AIFImage|np.ndarray|(C, H, W)|float|全画素が合焦しているAIF (All-In-Focus) 画像|

## 処理フロー

今回の反復回数受け渡しの変更は仕様のみ。保存済みコードと既存テストの旧契約は、実装時に更新する。初期化はこの関数の呼び出しごとに1度行い、次回用回数は同じ交互最適化の周回間で保持する。
1. `AIFImage`に`initialAIFImage`を代入し、`focalStack.img.shape`からK、C、H、Wを取得する。
2. `J`にshape `(C, KHW)`の`focalStack.allImg`を代入し、`iterationTimes = FISTA_INITIAL_ITERATION_TIMES`として初回のFISTA反復回数を1度だけ初期化する。
3. 処理フロー4から8を最大`epoch`回繰り返す。
4. `optimizeDepthMap(AIFImage, focalStack)`を呼び出し、`depthMap`を取得する。
5. `makeGaussianFullKernel(depthMap, focalStack)`を呼び出し、`gaussianFullKernel`を取得する。
6. `AIFImage, iterationTimes = optimizeAIFImage(gaussianFullKernel, focalStack, AIFImage, iterationTimes)`を呼び出し、更新画像と次回用反復回数を受け取る。iterationTimesは次の周回へ保持し、毎回初期化しない。倍率の適用はFISTA()内だけで行い、ここでは重複して増やさない。
7. 更新後の`AIFImage`を`reshape(C, H * W)`で内部行列`I`へ変形し、`A = gaussianFullKernel`とする。shape `(C, KHW)`の`blurStack`を作成し、各チャネル`c`について`blurStack[c] = A @ I[c]`を計算する。
8. `calcMSE(blurStack, J)`を呼び出して`MSE`を取得し、`MSE <= goalMSE`の場合は繰り返しを終了する。
9. 終了条件を満たした場合または反復上限に達した場合に、最後に取得した`depthMap`と`AIFImage`をこの順に返す。

`I`はshape `(C, HW)`、`A`はshape `(KHW, HW)`、`blurStack`はshape `(C, KHW)`とする。`I`はボケ画像生成に限って使用する内部行列であり、最適化関数の入出力と本関数の戻り値の`AIFImage`はshape `(C, H, W)`を維持する。

`I[c]`はshape `(HW,)`、`A @ I[c]`はshape `(KHW,)`の1次元配列とする。同じチャネルの結果を`blurStack[c]`へ格納し、チャネル間の値を加算・混在させない。

## 使用関数の呼び出し

### `optimizeDepthMap`

現在のAIF画像と焦点スタックから深度マップを更新する。詳細な計算と最適化方法は`optimizeDepthMap.md`を参照する。

記述ファイル名: `depthFromDefocus.py`
仕様書: `optimizeDepthMap.md`

#### 入力

|引数名|型|shape|要素の型|説明|
|---|---|---|---|---|
|AIFImage|np.ndarray|(C, H, W)|float|現在のAIF画像。最初の反復ではinitialAIFImageを渡す|
|focalStack|FocalStack|-|-|入力画像と撮影時の光学パラメータを保持する焦点スタック|

#### 出力

|戻り値名|型|shape|要素の型|説明|
|---|---|---|---|---|
|depthMap|np.ndarray|(H, W)|float|更新後の画素ごとの深度|

```python
depthMap = optimizeDepthMap(AIFImage, focalStack)
```

戻り値は深度マップ1つ。本関数で受け取り、次の`makeGaussianFullKernel()`へ渡す。探索範囲や反復回数などのハイパーパラメータは呼び出し先の仕様に従い、引数へ追加しない。

### `makeGaussianFullKernel`

更新した深度マップと焦点スタックから、各画素の局所Gaussianカーネルをまとめた行列を生成する。詳細な処理・条件は専用仕様書で別途定める（現在は未作成）。

#### 入力

|引数名|型|shape|要素の型|説明|
|---|---|---|---|---|
|depthMap|np.ndarray|(H, W)|float|直前のoptimizeDepthMap()で得た深度マップ|
|focalStack|FocalStack|-|-|入力画像と撮影時の光学パラメータを保持する焦点スタック|

#### 出力

|戻り値名|型|shape|要素の型|説明|
|---|---|---|---|---|
|gaussianFullKernel|np.ndarray|(KHW, HW)|float|各画素の局所Gaussianカーネルをまとめた行列。範囲外の0も全て配列要素として保持する|

```python
gaussianFullKernel = makeGaussianFullKernel(depthMap, focalStack)
```

戻り値はカーネル行列1つ。次の`optimizeAIFImage()`へ渡し、その後のボケ画像生成にも同じ行列を使用する。

### `optimizeAIFImage`

生成済みGaussianカーネル行列、焦点スタック、更新前のAIF画像、今回のFISTA反復回数を渡す。更新画像と倍率適用後の次回用回数を受け取る。カーネル生成は呼び出し前に行う。

記述ファイル名: `depthFromDefocus.py`
仕様書: `optimizeAIFImage.md`

#### 入力

|引数名|型|shape|要素の型|説明|
|---|---|---|---|---|
|gaussianFullKernel|np.ndarray|(KHW, HW)|float|直前のmakeGaussianFullKernel()で生成したカーネル行列|
|focalStack|FocalStack|-|-|入力画像と撮影時の光学パラメータを保持する焦点スタック|
|AIFImage|np.ndarray|(C, H, W)|float|更新前のAIF画像|
|iterationTimes|int|-|-|今回FISTA()で実行する反復回数|

#### 出力

|戻り値名|型|shape|要素の型|説明|
|---|---|---|---|---|
|AIFImage|np.ndarray|(C, H, W)|float|更新後のAIF画像|
|nextIterationTimes|int|-|-|倍率を1度適用して切り捨てた次回用回数|

```python
AIFImage, iterationTimes = optimizeAIFImage(
    gaussianFullKernel, focalStack, AIFImage, iterationTimes
)
```

戻り値は更新画像・次回用回数の順の2つ。次回用回数をiterationTimesへ保存し、次の周回の入力に使用する。初期回数はFISTA_INITIAL_ITERATION_TIMES、倍率はFISTA_ITERATION_MAGNIFICATIONで管理する。カーネルとJは従来どおり使用する。alternatingMinimization()の公開戻り値は深度マップ・AIF画像の2つのままとし、内部で保持する回数は含めない。

受け取り後のボケ画像生成は次のように行う。

```python
I = AIFImage.reshape(C, H * W)
A = gaussianFullKernel
blurStack = np.empty((C, K * H * W), dtype=float)
for c in range(C):
    blurStack[c] = A @ I[c]
```

### `calcMSE`

生成ボケ画像の連結行列`blurStack`と、入力焦点スタックの連結行列`J`の全要素の平均二乗誤差を返す。詳細な計算式、前提条件、例外、テスト方法は`calcMSE.md`を参照する。

記述ファイル名: `depthFromDefocus.py`
仕様書: `calcMSE.md`

#### 入力

|引数名|型|shape|要素の型|説明|
|---|---|---|---|---|
|blurStack|np.ndarray|(C, KHW)|float|生成ボケ画像を連結した行列。全要素は有限かつ0以上255以下|
|allImg|np.ndarray|(C, KHW)|float|`J = focalStack.allImg`を渡す。全要素は有限であり、blurStackと同じshape・並び順・画像値スケールとする|

#### 出力

|戻り値名|型|shape|要素の型|説明|
|---|---|---|---|---|
|MSE|float|-|-|全画像・全チャネル・全画素の平均二乗誤差|

```python
MSE = calcMSE(blurStack, J)
```

戻り値はMSEのスカラー1つ。反復終了の判断は本関数側で行う。`calcMSE()`は画像生成・連結・追加の正規化を行わない。

## テスト方法

- `src/other/test/alternatingMinimizationTest.py`へ配置し、全ケースを1回で実行する。
- 画像と既知行列の行数・列数は4以下とし、実関数へ入力を直接渡す。モック置換やテストのためのモジュール定数の変更はしない。
- 日本語の概要・入力全要素・実行コード・期待条件・期待出力・実際の出力・比較・合否と分類別集計を表示する。

### 段階的実装と検証範囲

本関数の接続フローを実装する。カーネル行列生成・optimizeAIFImage()・calcLipschitz()・FISTA()・calcFISTAUpdate()は実装済みで、実際の勾配更新を使用する。

- 本関数の反復・呼び出し・NumPy行列との積・MSE判定を実装している。FISTA()は指定回数の実勾配更新と次回用回数の計算を行う。小規模な既知解を確認し、任意の画像での精度・収束とは区別する。
- 深度更新は実MSEによる黄金分割探索の結果を返す。AIF更新は入力検証・行列化・L取得・FISTA呼び出し・画像復元を行う。単位カーネルの既知条件で、2画像なら対応画素の平均、1画像ならその画像自身を復元する。実画像の真値は未評価である。
- カーネルの既知値はmakeGaussianFullKernelTest.pyで確認し、親テストでは画像ごとの単位行列になる条件で接続を確認する。撮影条件は焦点距離0.05、開口径0.01、画素幅1.0、合焦距離は画像順に1,2,...とする。
- 個別7はMSE=4が閾値0.01を超え、反復上限40回まで進むことを読み取り専用で観測する。初回200、次回210、その次220、231の引き継ぎと、その後もfloor(前回数*1.05)となることを確認する。個別8は1画像の既知解からMSE=0となり初回終了、個別10は全要素0の1画素画像で初回終了を確認する。定数や入出力は差し替えない。
- Python本体は`A = gaussianFullKernel`とチャネルごとの`blurStack[c] = A @ I[c]`を使用する。公開戻り値の確認に加え、非ゼロ行列とボケ生成値も直接検証する。

### 個別テスト

- `optimizeDepthMap()`へ正常入力を直接渡し、深度の型・shape・全要素の有限性と0.1以上10以下の探索範囲を確認する。
- `makeGaussianFullKernel()`へ正の深度マップと正常な焦点スタックを直接渡し、戻り値が`np.ndarray`、shape `(KHW, HW)`、浮動小数点要素であり、2画像分の単位行列と一致することを確認する。
- 個別9では`optimizeAIFImage()`へカーネル`[[1,0],[0,1],[0.5,0.5],[0.25,0.75]]`、正常な焦点スタック、AIF画像、反復回数200を直接渡す。A.T @ A=`[[21,7],[7,29]]/16`、A.T @ Jの各チャネルは[5,9]・[8.5,13.5]となる。正規方程式の既知解から画像`[[[82/35,154/35]],[[152/35,224/35]]]`と次回210を期待する。小規模な既知出力であり、実画像の精度保証とは区別する。
- `calcMSE()`へゼロの生成行列と入力値1〜8を渡し、二乗和204/8=25.5とPythonのfloat型を確認する。詳細な既知値と例外はcalcMSETest.pyで検証する。
- 焦点スタック画像を`[[[[1.0,2.0]],[[3.0,4.0]]],[[[5.0,6.0]],[[7.0,8.0]]]]`、初期AIFを`[[[9.0,10.0]],[[11.0,12.0]]]`とする。深度は型・shape・有限性と探索範囲で検証し、AIFは平均画像`[[[3,4]],[[5,6]]]`と比較する。戻り値の順序と入力保持も確認する。
- 単一画像・単一チャネルの`[[[0.0, 255.0]]]`、dtype=floatの初期AIFでも契約を満たすことを確認する。

### IとblurStackの検証条件

- 更新後のAIF画像をチャネルごとに平坦化した`I`の型が`np.ndarray`、shapeが`(C, HW)`、要素が浮動小数点型であることを自動テストで確認する。
- 各`I[c]`のshapeが`(HW,)`、対応する積のshapeが`(KHW,)`、完成した`blurStack`のshapeが`(C, KHW)`であることを確認する。
- チャネルごとの値が下記の既知出力と一致し、画素順序やチャネルが入れ替わらないことを確認する。浮動小数点比較は`rtol=0.0`、`atol=1e-4`とし、期待値・実際の値を丸めず表示する。
- `AIFImage`・`I`・`A`がボケ生成によって変更されないことを確認する。
- `calcMSE()`へ渡す`blurStack`と`J`の型・shapeが一致することを確認する。MSEの計算自体は`calcMSE.md`の専用テストで検証する。

K=2、C=2、H=1、W=2の現在の実計算の既知値は次のとおり。カーネルと更新後画像の両方が非ゼロとなる。全ての行列は行数・列数ともに4以下とする。

```python
AIFImage = np.array([[[3.0, 4.0]], [[5.0, 6.0]]])
expectedI = np.array([[3.0, 4.0], [5.0, 6.0]])
A = np.array([
    [1.0, 0.0],
    [0.0, 1.0],
    [1.0, 0.0],
    [0.0, 1.0],
])
expectedBlurStack = np.array([
    [3.0, 4.0, 3.0, 4.0],
    [5.0, 6.0, 5.0, 6.0],
])
```

|対象|期待shape|期待値|
|---|---|---|
|I[0]|(2,)|`[3.0, 4.0]`|
|I[1]|(2,)|`[5.0, 6.0]`|
|A @ I[0]|(4,)|`[3.0, 4.0, 3.0, 4.0]`|
|A @ I[1]|(4,)|`[5.0, 6.0, 5.0, 6.0]`|
|blurStack|(2, 4)|`expectedBlurStack`|

この非ゼロ行列は上記撮影条件で実際のmakeGaussianFullKernel()が返す既知値である。補助関数の差し替えは行わない。Gaussianの非自明な重み・境界の検証は専用テストで別途行う。

`I`・`blurStack`は公開戻り値へ追加せず、専用テストの個別テスト7・8で`sys.settrace()`を使用して実関数のローカル変数を読み取り専用で観測する。`makeGaussianFullKernel()`の返却直後のカーネルと`optimizeAIFImage()`の返却直後の画像、`calcMSE()`へ渡す時点の`I`・`A`・`blurStack`・`J`・`AIFImage`をコピーして比較し、入力や戻り値、呼び出し先関数を差し替えない。AIF更新へ渡すカーネルとボケ生成に使うAが同じ配列であることも確認する。観測前のトレース設定は`finally`で復元する。

- 個別テスト7は上記の既知値を比較する。`A`が転置されずshape `(4, 2)`であること、各チャネルのshapeと値、MSEへ実際に渡す行列との対応を確認する。
- 個別8はK=1、C=2、H=W=2とし、初期AIFを`[[[9,10],[11,12]],[[13,14],[15,16]]]`とする。期待するIとblurStackは`[[1,2,3,4],[5,6,7,8]]`、Aは4×4の単位行列とする。非ゼロの画素順序、チャネル保持、MSE=0による初回終了を確認する。

### 統合テスト

- 画像`[[[[0.0,0.0]]],[[[255.0,255.0]]]]`の実際のFocalStackをdepthFromDefocus()へ渡す。深度は型・shape・有限性と0.1以上10以下で検証し、AIF画像は既知の平均画像`[[[127.5,127.5]]]`と比較する。
- 初期AIF作成・ラベル決定から本関数への接続を確認するが、深度推定・AIF最適化の精度検証とは区別する。

### 異常系テスト

- 両引数それぞれのNoneと代表的な不適切型1種を確認する。
- 初期AIFの整数要素、不正次元、C・H・Wがそれぞれ0、NaN・正負の無限大、負値、255超過、焦点スタックとのC・H・Wの不一致を個別に確認する。
- `FocalStack`の内部画像だけを不正型・整数要素・不正次元・各空軸・非有限値・範囲外値に変えて直接入力する。
- 連結行列だけを不正型・整数要素・不正次元・行数不一致・列数不一致・非有限値・範囲外値に変えて直接入力する。
- 各ケースで不正にする条件は1つだけとし、例外型と日本語メッセージを比較する。

## 前提条件・例外

- `initialAIFImage`は空でない3次元の浮動小数点`np.ndarray`であり、有限かつ0以上255以下とする。`initAIFImage()`の画像出力条件を引き継ぐ。
- `focalStack`は初期化済みの`FocalStack`である。`img`は空でないshape `(K, C, H, W)`の浮動小数点配列、`allImg`はshape `(C, KHW)`の浮動小数点配列とし、両配列の値は有限かつ0以上255以下とする。
- 初期AIF画像のshapeは`focalStack.img.shape[1:]`と一致する。
- `allImg`の連結順と光学パラメータは`FocalStack`の仕様に従う。本関数内では画像を再連結しない。
- 入力配列は変更しない。返す深度は0以上、画像値は0以上255以下とする。小規模な既知条件の出力値は上記の実計算の仕様に従う。
- 型・Noneは`TypeError`、shape・値域・有限性は`ValueError`とし、日本語のメッセージを使用する。

|条件|例外型|メッセージ|
|---|---|---|
|initialAIFImageがNone|TypeError|initialAIFImageにNoneは指定できません|
|initialAIFImageが配列以外|TypeError|initialAIFImageはnp.ndarray型である必要があります|
|初期画像の要素が浮動小数点でない|TypeError|initialAIFImageの要素は浮動小数点型である必要があります|
|初期画像が3次元でない|ValueError|initialAIFImageは(C, H, W)の形状である必要があります|
|初期画像に空の軸がある|ValueError|initialAIFImageの各軸は1以上である必要があります|
|初期画像に非有限値がある|ValueError|initialAIFImageの要素は有限値である必要があります|
|初期画像に範囲外の値がある|ValueError|initialAIFImageの値は0以上255以下である必要があります|
|focalStackがNone|TypeError|focalStackにNoneは指定できません|
|focalStackの型が異なる|TypeError|focalStackはFocalStack型である必要があります|
|内部画像が配列以外|TypeError|focalStack.imgはnp.ndarray型である必要があります|
|内部画像の要素が浮動小数点でない|TypeError|focalStack.imgの要素は浮動小数点型である必要があります|
|内部画像が4次元でない|ValueError|focalStack.imgは(K, C, H, W)の形状である必要があります|
|内部画像に空の軸がある|ValueError|focalStack.imgの各軸は1以上である必要があります|
|内部画像に非有限値がある|ValueError|focalStack.imgの要素は有限値である必要があります|
|内部画像に範囲外の値がある|ValueError|focalStack.imgの値は0以上255以下である必要があります|
|初期画像のshapeが一致しない|ValueError|initialAIFImageのshapeはfocalStack.imgの(C, H, W)と一致する必要があります|
|連結行列が配列以外|TypeError|focalStack.allImgはnp.ndarray型である必要があります|
|連結行列の要素が浮動小数点でない|TypeError|focalStack.allImgの要素は浮動小数点型である必要があります|
|連結行列のshapeが異なる|ValueError|focalStack.allImgは(C, KHW)の形状である必要があります|
|連結行列に非有限値がある|ValueError|focalStack.allImgの要素は有限値である必要があります|
|連結行列に範囲外の値がある|ValueError|focalStack.allImgの値は0以上255以下である必要があります|

## 処理フロー目視チェックリスト

- [ ] 初期AIF画像と焦点スタックの連結行列を取得してから反復を開始している。
- [ ] 深度更新の後にAIF更新を呼び出している。
- [ ] 深度更新とAIF更新の間でmakeGaussianFullKernel()を呼び出し、カーネル行列を取得している。
- [ ] optimizeAIFImage()へカーネル行列、焦点スタック、更新前AIF画像の順に渡し、更新後AIF画像1つを受け取っている。
- [ ] ボケ画像生成ではmakeGaussianFullKernel()から取得したカーネル行列を使用している。
- [ ] 更新後のAIF画像を内部行列Iへ変形した後、blurStackを作成している。
- [ ] チャネルをfor文で取り出し、`A @ I[c]`を対応する`blurStack[c]`へ格納している。
- [ ] ボケ画像生成の後でcalcMSE()を呼び出している。
- [ ] MSEの閾値による終了と反復回数上限を確認している。
- [ ] 最後の深度マップとAIF画像をこの順に返している。

## 関連仕様・実装への反映事項

- `optimizeAIFImage.md`には深度マップ入力・2戻り値・内部カーネル生成の旧契約が残っている。今回は本仕様書内の呼び出しを更新し、同ファイルの詳細仕様は変更しない。
- `makeGaussianFullKernel()`の専用仕様を参照する。旧巨大行列生成の記述はoptimizeAIFImage.mdの別途整理対象とし、局所カーネル生成とは区別する。
- カーネルの既知値は専用テストで確認する。`optimizeAIFImage()`のテストは入力の型・shapeと更新画像1つの返却を検証するが、補助関数の最適化精度・反復は本実装後の検証対象である。
- 読み取り専用観測は、`makeGaussianFullKernel()`の返却直後にカーネルを、`optimizeAIFImage()`の返却直後に更新画像を取得し、MSE計算に渡る内部行列との対応を検証する。

## カーネル行列の表現

`gaussianFullKernel`は0を多く含む数学的に疎な行列であり、`np.ndarray`で0も含めた全要素を保持して受け渡す。各行は焦点スタックの1画像の1画素に対応し、局所カーネルの範囲外は0である。ボケ画像生成はチャネルごとのNumPy行列積`blurStack[c] = A @ I[c]`で行う。

数学的な疎性とプログラム上の保存形式を区別する。本仕様ではSciPyのCSR・CSCなどの圧縮格納は使用しない。全要素を保持するため、カーネルのメモリ使用量は概ね`K * (H * W) ** 2 * 1要素のバイト数`となる。

---- [参考内容] ----

以下は旧参考内容であり、終了判定を`bFinishUpdate()`へまとめる案を含む。現在の主処理フローでは`calcMSE()`で誤差を取得し、本関数で終了判定する。旧案を追加の呼び出しとして実装しない。

# 目的
モジュールdepthFromDefocus.py内に、AIF画像と深度マップの最適化を交互に行う`alternatingMinimization`関数を作成する

# 関数のツリー構造図
() はその関数を定義しているモジュール名を示す
```
.
└── myExtrinsicParameterCalibration (triangulate3DHPE)
    ├── eightPointAlgorithm (eightPointAlgorithm)
    ├── depthFromDefocus (depthFromDefocus)
    │   ├── initAIFImage (depthFromDefocus)
    │   └── alternatingMinimization (depthFromDefocus)
    │       ├── optimizeDepthMap (depthFromDefocus)
    │       ├── optimizeAIFImage (depthFromDefocus)
    │       └── bFinishUpdate (depthFromDefocus)
    └── recoverRealScaleTranslation (triangulate3DHPE)
```
<!-- 構造図一時保存用
# myExtrinsicParameterCalibration (triangulate3DHPE)
## eightPointAlgorithm (eightPointAlgorithm)
## depthFromDefocus (depthFromDefocus)
### initAIFImage (depthFromDefocus)
### alternatingMinimization (depthFromDefocus)
#### optimizeDepthMap (depthFromDefocus)
#### optimizeAIFImage (depthFromDefocus)
#### bFinishUpdate (depthFromDefocus)
## recoverRealScaleTranslation (triangulate3DHPE)
 -->

# alternatingMinimization関数
初期AIF画像をもとに、深度マップとAIF画像を交互に最適化していく

## 入力・出力
- 初期AIF画像
- 焦点スタック
    - 撮影時のパラメータが異なる画像
    - 撮影時のカメラのパラメータ
- 深度マップ*
- AIF画像*

## ハイパーパラメータ （depthFromDefocusモジュール内で定義）
以下のパラメータはモジュール内部で設定する。引数には含めない
- 反復の終了条件パラメータ
    - 目標MSE値
    - エポック数（反復回数の上限）
- グリッドサーチでのパラメータ
    - 想定される深度範囲
        - 写っている物体がカメラから見てどの深度にありうるかを設定する値
        - 最小深度、最大深度の2つ
            - 単位はm
    - 深度サンプリング数
        - 深度範囲の中から等間隔に取得するサンプリングの数を決定する
- 黄金分割探索でのパラメータ
    - 最大反復回数（本誌では100回）
    - 許容誤差（本誌では $10^{-2}$ ）
- FISTAのパラメータ
    - べき乗法の反復回数（今回は100回と設定）
    - 初期反復回数 $ T_0 $ 
    - 反復回数増加倍率 $\alpha$

## 処理フロー
（*は関数の出力を示す）
- 以下の処理をループ
    - 深度マップの最適化
        - 関数名: optimizeDepthMap
        - 入力・出力
            - AIF画像（最初のループでは初期AIF画像を入力）
            - 焦点スタック
            - グリッドサーチでのパラメータ
            - 黄金分割探索でのパラメータ
            - 深度マップ*
    - AIF画像の最適化
        - 関数名: optimizeAIFImage
        - 入力・出力
            - 深度マップ
            - 焦点スタック
            - AIF画像
            - FISTAのパラメータ
            - AIF画像*
            - ガウスぼかしカーネル行列*
                現在の深度マップから求めた各画素に適応するガウスぼかしカーネルをまとめた巨大な疎行列
            - 焦点スタック行列*
    - ループ終了判定
        - 関数: bFinishUpdate
        - 入力・出力
            - 反復の終了条件パラメータ
            - AIF画像
            - 焦点スタック行列
            - ガウスぼかしカーネル行列
            - 反復終了判定ブール値* `flag`
    - もし、`flag = true` なら `break` してループを脱出
- ループ終了後、深度マップ* とAIF画像* を返す

## optimizeDepthMap関数
初期AIF画像または更新されたAIF画像にガウスぼかしカーネルをかけて作成したぼけスタック（blur stacks）と入力された焦点スタック（focal stacks）とでMSEを計算し、画素ごとに並列で深度を最適化する
深度が決まれば順モデル（forward model）からぼかしカーネルが求められるため、グリッドサーチと黄金分割探索を用いて最適化可能
詳細は`optimizeDepthMap.md`を参照

## optimizeAIFImage関数
各画素のぼかしカーネルをまとめた巨大な疎行列 $A$ とチャネル優先のAIF画像 $I$ の線形な関係式 $IA^T=J$ から、FISTAを用いてAIF画像を最適化する
詳細は`optimizeAIFImage.md`を参照

## bFinishUpdate関数
AIF画像と深度マップの最適化はそれぞれ交互に反復しながら最適化される
この関数は終了条件を満たしているかを判定し、その判定に応じたブール値を返す関数

### 入力・出力
（*は関数の出力を示す）
- 反復の終了条件パラメータ
    - 目標MSE値 `MSEThreshold`
    - エポック数（反復回数の上限） `epoch`
- 現在のループ回数 `nowEpoch`
- AIF画像 `I`
- ガウスぼかしカーネル行列 `A`
- 焦点スタック行列 `J`
- 反復終了判定ブール値* `flag`

### 処理フロー
- もし `nowEpoch > epoch` なら `flag = true` として返す
- 各ぼけスタック `B = I @ A.T` を計算する
- 各画素の誤差をまとめた `errorMat = J - B` を計算
- 全画素、全チャネルの誤差を2乗した後合計し、 $1/KHWC$ で割った値を `MSE`（MSEを求める）
- もし、`MSE <= MSEThreshold` であれば、`flag = true` として返す
- 上記全てに当てはまらない場合は、`flag = false` として返す


