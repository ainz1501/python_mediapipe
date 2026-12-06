# optimizeDepthMap 関数

現在のAIF画像から生成するボケ画像と入力焦点スタックの画素ごとのMSEを用い、グリッドサーチと黄金分割探索で深度マップを更新する。

配置ファイル名: `depthFromDefocus.py`
使用言語: Python

## C++版（2026-11-27）

- 宣言: `src/convertC++/include/depthFromDefocus.hpp`、実装: `src/convertC++/modules/depthFromDefocus.cpp`。
- 現在のC++公開名は`DfD::_optimizeDepthMap()`。宣言は `std::tuple<Eigen::MatrixXd, double, double, double, Eigen::MatrixXd> _optimizeDepthMap(const Eigen::Tensor<double, 3>& AIFImage, const FocalStack& focalStack);`。
- 入力はCHW Tensor画像と実FocalStack。現在の実コードに合わせ、深度マップ(H,W)、optNear、optFar、MSE、iterationMat(H,W)の5要素tupleを返す。最初の3要素は単位m。optNear・optFarは座標(y=H-1,x=W-1)で`_gridSearch()`から取得した区間であり、黄金分割後の区間や全画素分の配列ではない。MSEは同じ画素の黄金分割探索が返すe3・e4の最小値（画素値の二乗）であり、画像全体のMSEではない。iterationMatは各画素の黄金分割探索の反復回数を格納するMatrixXd。入力画像・FocalStack全プロパティは変更しない。
- C++版の処理フローは下記「C++版の画素p単位の並列処理」に従う。返却用スカラーはループ外、探索中のスカラーは画素ループ内へ分け、フロー6で全画素の完了後に5要素を返す。Python版の公開引数・戻り値は変更しない。
- 入力チェックは継続中のC++変換方針で省略し、本文の画像・光学値と補助関数の前提条件を呼び出し側が保証する。Python固有の型・None・異常系ケースは適用しない。
- 本文の処理フロー1〜6を下記のC++版へ読み替える。各画素で`_gridSearch()`の6要素tupleの先頭2つを黄金分割の区間として渡し、`_goldenSectionSearch()`の9要素tupleの第1要素である深度を格納する。第7・第8要素はe3・e4、第9要素は反復回数であり、深度として使用しない。
- 両補助関数へ探索条件を明示して渡す。値はヘッダ上部のDfDDefaults（maxKernelSize、nearDepth、farDepth、depthSamplingNum、goldenSectionMaxIteration、goldenSectionTolerance）を参照する。公開引数や重複する設定定義は追加しない。

### C++版の画素p単位の並列処理（2026-12-06）

各画素の探索を `cv::parallel_for_()` へ渡す。行番号ではなく、全画素の通し番号pを処理対象とする。1画素につき1スレッドを作るのではなく、OpenCVが分割した範囲内の画素を各呼び出しが処理する。

- 画素数は `pixelCount = H * W`、pは0以上pixelCount未満。
- 座標への変換は `y = p / W`、`x = p % W`。整数演算で行優先の番号へ対応させる。
- `cv::parallel_for_(cv::Range(0, pixelCount), ...)` のラムダ式は `const cv::Range& range` を受け取り、`range.start <= p < range.end` の範囲だけを処理する。
- cv::Rangeの端点はintであるため、H・Wが正で、積がintの最大値以下であることをこの方式の前提とする。積のオーバーフローや縮小変換を起こさないように確認してからintへ変換する。この範囲を超える画像の分割方式は今回の仕様に含めない。
- 分割数、処理順、担当スレッドは固定しない。バックエンドによって逐次実行される場合も、同じ画素対応・結果を維持する。スレッド数や分割数の新しい公開引数は追加しない。

#### 処理フロー

1. H・W・pixelCountを取得し、depthMapとiterationMatを(H,W)で事前確保する。返却用optNear・optFar・MSEを初期化し、両探索へ明示する既存設定を読み取る。
2. `cv::parallel_for_()`を呼び出し、各ラムダ呼び出し内のfor文で担当範囲のpを取り出す。`y = p / W`、`x = p % W`へ変換して処理フロー3〜5を行う。
3. `_gridSearch()`へ同じAIF画像全体・focalStack・y・x・既存探索条件を渡し、この画素専用のlocalOptNear・localOptFarを取得する。
4. `_goldenSectionSearch()`へlocalOptNear・localOptFar・同じ画像とスタック・y・x・既存反復条件を渡し、この画素専用のsearchResultを取得する。
5. depthMap(y,x)へ深度を、iterationMat(y,x)へ反復回数を格納する。pがpixelCount-1の場合だけ、返却用optNear・optFar・MSEへこの画素の探索区間と最終2評価点の最小MSEを保存する。
6. `cv::parallel_for_()`が全範囲の処理を完了してから、depthMap・optNear・optFar・MSE・iterationMatの順で返す。

#### 共有データの扱い

- AIFImageとfocalStackは読み取り専用で共有する。他画素の推定深度を探索の入力へ使わない。
- gridResult、searchResult、localOptNear・localOptFar、画素ごとのMSEなどの作業変数は画素ループ内で作成し、他画素と共有しない。補助関数内の作業配列も呼び出しごとのローカルなものを使用し、共有の作業バッファへ変更しない。
- depthMapとiterationMatは各画素の担当だけが対応要素へ書き込み、並列処理中にリサイズ・再確保しない。
- 「最後の画素」は最後に処理が終わった画素ではなく、常にp=pixelCount-1、すなわち(y=H-1,x=W-1)を指す。返却用スカラーへの書き込みはこの画素を担当する処理だけが行う。全処理の完了前にそれらを読み取らない。
- DfDDefaultsは処理中に変更しない。明示的に渡す設定を先に読み取る場合も、補助関数内部が直接参照する既存公開設定を含めて変更禁止とする。
- depthFromDefocus()の交互最適化の周回自体や、同じ画素内のグリッドサーチと黄金分割探索の順序は並列化・変更しない。

上記に従い、C++コードの二重for文を画素番号p単位のcv::parallel_for_()へ変更した。並列化は別工程のGaussian全体行列によるメモリ使用量を解消するものではない。

### cv::Range用の寸法検証と追加テスト

- H・Wが正でない場合、またはHが`std::numeric_limits<int>::max() / W`を超える場合は、積を計算する前に`std::invalid_argument("画像の高さと幅は正で、画素数はintの最大値以下である必要があります")`を送出する。PythonバインディングではValueErrorとなる。その他の従来の入力前提を検証する処理は追加しない。
- `optimizeDepthMapTest.cpp`の個別5として4×1の入力を追加する。AIFは0、焦点画像は縦に[0,1,1,0]、画素幅1とし、深度は[0.13819660112501053,0.1,0.1,0.13819660112501053]、反復回数は[1,100,100,1]、右下画素のMSEは0を期待する。
- 同テストは引数なしでも既知値7ケースを実行できる。変更前の実逐次版へリンクした実行ファイルに`--snapshot パス`を渡して全5出力を保存し、並列版へリンクした実行ファイルへ`--reference 同じパス`を渡して比較する。逐次版をテスト内に再実装しない。
- 性能・実バックエンド検証は`src/other/test/optimizeDepthMapParallelTest.cpp`、Python拡張の5戻り値・None・代表的な辞書型入力・高さ0・幅0の検証は`src/other/test/optimizeDepthMapBindingsTest.py`へ分離する。異常系の入力準備以外は実装を差し替えない。
- int上限を超える実Tensorの確保は大量のメモリを要するため未実施。積の前に除算で上限を確認する順を目視確認する。

### C++版のテスト

- `src/other/test/optimizeDepthMapTest.cpp`で実関数と実補助関数を一括実行する。
- 専用テストは5要素tupleを受け取り、depthMap・iterationMatを行列、optNear・optFar・MSEをスカラーで表示する。デモのtest.cppは今回のテスト修正対象外。
- 個別1: 本文の1×2 AIF=[0,255]、2画像の焦点スタック=[0,255]と[255,0]、画素サイズ1。正の実MSEが同点で、既定100反復の出力は両画素0.1と許容誤差内で一致する。
- 個別2〜4: 同じ画像の2チャネル2×2、ゼロの1チャネル3×2、合焦値9の1画素。実MSE0で、既定区間の初回評価点0.13819660112501053を全画素に返す。
- 統合1: 1画像・1チャネル・2×3、AIF全0、焦点画像[[0,1,0],[1,0,1]]、画素サイズ1。期待深度は[[0.13819660112501053,0.1,0.13819660112501053],[0.1,0.13819660112501053,0.1]]。各画素の異なるMSEによる停止・格納位置と実探索接続を確認する。
- 統合2: 同じ入力で公開設定をサイズ1・near=1・far=3・候補数3・反復上限3・MSE閾値0へ変更。期待深度はMSE0の画素が1.381966011250105、MSE1の画素が1.1458980337503155。変更した条件を両探索へ渡すことを確認し、設定を戻す。
- 全ケースで5要素tuple型・先頭MatrixXdの画像対応shape・有限・現在の探索範囲内・固定期待値との一致（rtol=0、atol=1e-4）、全入力保持を確認する。3つのdoubleも同じ許容誤差で確認し、既知の同点入力では既定区間(0.1,0.2)、設定変更では(1,2)を期待する。MSEの固定期待値は個別1が32512.5、個別2〜4が0、統合1〜2が1。MSEの有限性・[0,65025]も確認する。iterationMatは(H,W)のMatrixXdで、各画素の反復回数に一致する有限の非負整数値を保持する。これらは画素幅1またはサイズ1の単位カーネルで、最後の画素の既知の差分二乗から得る。既知深度はアルゴリズムの計算確認用であり、実写の真値とみなさない。
- 関連するgridSearch・goldenSectionSearchの専用C++テストも実行する。
- C++版makeGaussianFullKernelへの深度マップの受け渡しはmakeGaussianFullKernelTest.cppの統合3、alternatingMinimizationからの実接続はalternatingMinimizationTest.cppで確認する。実画像の真の深度・最適化全体の精度は今回保証しない。

#### 並列化後に追加する検証

- 2×3など非正方形の小規模入力で、p=0〜HW-1が各(y,x)へ1対1に対応し、画素位置に応じた既知深度とiterationMatの期待値を全要素比較する。1×1・1×W・H×1の境界形状も確認する。
- 変更前の実逐次版の結果と、同じ入力・同じ設定の並列版の全5出力を比較する。テスト内に逐次版を模倣する置換関数を作らない。深度・探索区間・MSEの比較はrtol=0、atol=1e-4、反復回数・shapeは完全一致とする。
- OpenCVの実スレッド数設定を使い、1スレッドと複数スレッドで実関数を実行する。複数回繰り返して出力が一致し、特に返却スカラーが座標(H-1,W-1)の既知結果となることを確認する。設定はテスト後に戻し、実装や補助関数の差し替えはしない。
- 並列バックエンドが使用可能かを記録する。複数スレッドで実際に実行できない環境では並列実行・速度評価を未検証とし、機能テストの合格で代用しない。
- 時間計測は同じ入力・設定で深度最適化処理を対象とし、画像読み書きやビルド時間を含めない。実測前に高速化率を保証しない。画素数・スレッド設定・実行環境と計測条件を記録する。

#### 並列処理の目視チェックリスト

- [x] 全画素の番号範囲をparallel_for_()へ渡し、ラムダが受け取った範囲のpだけを反復している。
- [x] pからy・xを復元した後、同じ画素のグリッドサーチ、黄金分割探索、対応要素への格納の順で処理している。
- [x] 探索用変数を画素ループ内へ置き、出力配列を事前確保して担当要素だけへ書き込んでいる。
- [x] 返却スカラーの保存をp=HW-1の担当だけが行い、全範囲の完了後に5出力を返している。
- [x] 入力・公開設定を変更せず、交互最適化の周回順を維持している。

並列化の実装と上記5項目の目視確認を完了。変更前の実逐次版を別ビルドし、専用7ケースおよび64×96・5枚・3チャネルの性能入力について全5出力の一致を確認した。OpenCV 4.9.0のTBBバックエンドで実4スレッドを観測した。1・4スレッドの各3回測定（-O2、カーネル5、深度候補12、黄金分割上限6、ウォームアップ後、処理時間のみ）の最終中央値は0.2484795秒・0.083977916秒（約2.96倍）。初回測定は約1.62倍であり、実行時の負荷等で変動する。1280×1920実画像での性能と実深度精度は未検証。ユーザー確認によりalternatingMinimizationの仕様・テストを6戻り値へ合わせ、専用8ケースも合格した。関連81ケース、コミット対象のPythonバインディング31ケースが合格。

## 実装段階

主関数、gridSearch()、goldenSectionSearch()、calcDepthMSE()、局所カーネル生成・画素畳み込み・calcMSE()は実装済み。実画像の深度推定精度の評価は未完了である。

gridSearch()は実MSEで最小となる候補の前後の深度を返し、goldenSectionSearch()は実MSEで比較・反復した最終評価点の深度を返す。型・shape・有限性・探索範囲を確認し、真の深度との一致は別途評価する。

## 使用外部ライブラリ・モジュール

- NumPy: 画像と深度マップの配列を扱う。
  - 呼び出し方: `import numpy as np`

## 使用独自クラス

- `FocalStack`: K枚の焦点スタック画像と撮影時の光学パラメータを保持する。
- 仕様書: [myUniqueClass.md](myUniqueClass.md)

## 引数

|引数名|型|shape|要素の型|説明|
|---|---|---|---|---|
|AIFImage|np.ndarray|(C, H, W)|float|現在のAIF画像。最初の反復では初期AIF画像|
|focalStack|FocalStack|-|-|画像imgと撮影時の光学パラメータを保持する焦点スタック|

Kは画像枚数、Cはチャネル数、H・Wは画像の高さ・幅を表す。`focalStack.img`はshape `(K, C, H, W)`とする。画像と光学パラメータは別々の引数にせず、既存の呼び出しと同じく1つの`FocalStack`から取得する。

## ハイパーパラメータ

記述箇所: `depthFromDefocus.py`のモジュール定数と補助関数の末尾のデフォルト引数。本関数optimizeDepthMap()の公開2引数は変更しない。探索条件は親から補助関数へ引数として渡し、補助関数では省略時に下表の値を使用する。

|パラメータ名|型|値|単位|説明|
|---|---|---|---|---|
|maxKernelSize|int|17|pixel|局所Gaussianカーネルの一辺の長さ（17×17）。ユーザー指定値。対応する定数は未定義|
|near|float|0.1|m|`NEAR_DEPTH`。探索する最小深度|
|far|float|10.0|m|`FAR_DEPTH`。探索する最大深度|
|SamplingNum|int|100|-|`DEPTH_SAMPLING_NUM`。等間隔の深度サンプル数|
|maxIteretionLim|int|100|回|`GOLDEN_SECTION_MAX_ITERATION`。黄金分割探索の最大反復回数|
|comvergenceTolerance|float|0.01|画素値の二乗|`GOLDEN_SECTION_TOLERANCE`。対象画素のMSEに対する閾値|

maxKernelSizeはユーザー指定値、それ以外の数値は既存コードの定数で確認できる値を記載した。`SamplingNum`、`maxIteretionLim`、`comvergenceTolerance`は元の仕様書の綴りを使用する。必須引数を先に並べ、探索条件を末尾へまとめて全てにデフォルト値を設定する。

## 戻り値

|戻り値名|型|shape|要素の型|単位|説明|
|---|---|---|---|---|---|
|depthMap|np.ndarray|(H, W)|float|m|カメラ中心（レンズ）から各画素の対象までの深度|

戻り値は深度マップ1つ。親関数ではこの結果を`makeGaussianFullKernel()`へ渡す。実画像の真の深度との精度評価は別途行う。

## 処理フロー

1. `focalStack.img.shape`からH、Wを取得し、shape `(H, W)`の`depthMap`を0で初期化する。
2. 画像内の各画素位置`(y, x)`を取り出し、処理フロー3から5を行う。Python版は逐次反復とし、C++版は上記の画素番号pを使う`cv::parallel_for_()`へ読み替える。
3. `gridSearch()`へAIF画像全体、focalStack、画素座標y・x、末尾の探索条件を渡し、最適な深度サンプルの前後にある深度`optNear`、`optFar`を取得する。
4. `goldenSectionSearch()`へoptNear・optFar、AIF画像全体、focalStack、画素座標y・x、末尾の反復条件を渡し、さらに細かく最適化した1画素の深度を取得する。
5. 取得した深度を`depthMap[y, x]`へ格納する。
6. 全画素の処理後、`depthMap`を返す。

補助関数の引数順序・デフォルト値・呼び出しコードは以下に示す。画像を1画素だけに切り出さず、全体と対象座標を渡す。探索・カーネル生成・MSE計算の詳細は親フローへ展開しない。

## 使用関数の呼び出し

### gridSearch()

等間隔の深度候補から画素のMSEが最小になる候補を探し、その前後の深度を返す。

サンプルにはnear・farを含める。最適候補が先頭の場合は先頭とその直後、末尾の場合はその直前と末尾の2サンプルを、近い深度、遠い深度の順に返す。同点時の選択規則は補助関数の仕様で別途定める。

記述ファイル名: `depthFromDefocus.py`
専用仕様書: [gridSearch.md](gridSearch.md)。既存の詳細記述は下部の参考内容に保存する。

#### 入力

|入力項目|型|shape|要素の型|説明|
|---|---|---|---|---|
|AIF画像|np.ndarray|(C, H, W)|float|AIFImage|
|焦点スタック|FocalStack|-|-|focalStack。画像と撮影時の光学パラメータを取得する|
|y|int|-|-|対象画素の行。0以上H未満|
|x|int|-|-|対象画素の列。0以上W未満|
|最大カーネルサイズ|int|-|-|maxKernelSize。デフォルト17|
|最小深度・最大深度|float|-|-|near、far。単位はm。デフォルト0.1、10.0|
|深度サンプル数|int|-|-|SamplingNum。デフォルト100|

定義時の引数順序とデフォルト値（仕様を示す例であり、実装ではない）:

```python
def gridSearch(
    AIFImage, focalStack, y, x,
    maxKernelSize=17, near=0.1, far=10.0, SamplingNum=100,
):
    ...
```

#### 出力

|出力項目|型|shape|要素の型|単位|説明|
|---|---|---|---|---|---|
|optNear|float|-|-|m|最適な深度サンプルの直前の候補深度|
|optFar|float|-|-|m|最適な深度サンプルの直後の候補深度|

呼び出しコード:

```python
optNear, optFar = gridSearch(
    AIFImage, focalStack, y, x,
    maxKernelSize=17, near=NEAR_DEPTH, far=FAR_DEPTH,
    SamplingNum=DEPTH_SAMPLING_NUM,
)
```

### goldenSectionSearch()

グリッドサーチで取得した区間を黄金分割探索し、1画素の深度を求める。元の詳細見出しには`goldSectionSearch`の表記もあるが、本仕様の呼び出し名は親フローに合わせて`goldenSectionSearch()`とする。

記述ファイル名: `depthFromDefocus.py`
専用仕様書: 未作成。既存の詳細記述は下部の参考内容に保存する。

#### 入力

|入力項目|型|shape|要素の型|説明|
|---|---|---|---|---|
|探索区間の下限・上限|float|-|-|optNear、optFar。単位はm|
|AIF画像|np.ndarray|(C, H, W)|float|AIFImage全体|
|焦点スタック|FocalStack|-|-|focalStack|
|y|int|-|-|対象画素の行。0以上H未満|
|x|int|-|-|対象画素の列。0以上W未満|
|最大反復回数|int|-|-|maxIteretionLim。デフォルト100|
|許容誤差|float|-|-|comvergenceTolerance。デフォルト0.01|

定義時の引数順序とデフォルト値（仕様を示す例であり、実装ではない）:

```python
def goldenSectionSearch(
    optNear, optFar, AIFImage, focalStack, y, x,
    maxIteretionLim=100, comvergenceTolerance=0.01,
):
    ...
```

#### 出力

|出力項目|型|shape|要素の型|単位|説明|
|---|---|---|---|---|---|
|1画素の深度|float|-|-|m|探索結果の深度。MSEそのものではない|

呼び出しコード:

```python
depth = goldenSectionSearch(
    optNear, optFar, AIFImage, focalStack, y, x,
    maxIteretionLim=GOLDEN_SECTION_MAX_ITERATION,
    comvergenceTolerance=GOLDEN_SECTION_TOLERANCE,
)
```

## 呼び出し元での使用例

`alternatingMinimization()`から次のように呼び出す。

```python
depthMap = optimizeDepthMap(AIFImage, focalStack)
```

## 前提条件・例外

- 画像の型・shapeは引数表および`FocalStack.md`に従い、AIF画像と焦点スタックのC、H、Wを対応させる。
- 深度と光学パラメータの長さの単位はmとする。
- 本実装の型違反・None入力は`TypeError`、shape・数値条件違反は`ValueError`を、日本語メッセージ付きの`raise`で送出する。
- ユーザーから決定を委任された親関数の入力チェックを以下に定める。AIF画像は浮動小数点配列、shape (C,H,W)、各軸1以上、全要素有限かつ0以上255以下とする。focalStackはFocalStackとし、内部画像にも同じ画像条件とshape (K,C,H,W)、各軸1以上を適用する。光学パラメータはFocalStack.mdの条件に従う。
- チェックの順序はNone、型・要素型、次元・空軸、有限値、値域、画像サイズの対応とする。入力配列は変更しない。
- 接続用の仮置きには、最適化や詳細な入力検証を追加しない。

### 本実装時の例外メッセージ

下表のnameは該当する入力名に置き換える。画像条件ではAIFImageまたはfocalStack.img、NoneチェックではAIFImageまたはfocalStackとする。focalStack自体のチェックは内部属性を参照する前に行う。

|条件|例外|メッセージ|
|---|---|---|
|AIFImageまたはfocalStackがNone|TypeError|nameにNoneは指定できません|
|focalStackがFocalStackでない|TypeError|focalStackはFocalStack型である必要があります|
|画像が配列でない|TypeError|nameはnp.ndarray型である必要があります|
|画像要素が浮動小数点でない|TypeError|nameの要素は浮動小数点型である必要があります|
|AIF画像が3次元でない|ValueError|AIFImageは(C, H, W)の形状である必要があります|
|焦点スタック画像が4次元でない|ValueError|focalStack.imgは(K, C, H, W)の形状である必要があります|
|画像のいずれかの軸が空|ValueError|nameの各軸は1以上である必要があります|
|画像にNaN・正負の無限大がある|ValueError|nameの要素は有限値である必要があります|
|画像値が0未満または255超過|ValueError|nameの値は0以上255以下である必要があります|
|C・H・Wが対応しない|ValueError|AIFImageのshapeはfocalStack.imgの(C, H, W)と一致する必要があります|

光学パラメータは以下の条件を再検証する。ユーザーから委任された入力チェック方針として非有限値も拒否する。スカラー名はfocalLength、apertureDiameter、pixelSize、nameはfocalStack.にその属性名を続けたものとする。

|条件|例外|メッセージ|
|---|---|---|
|光学スカラーがfloat以外（Noneを含む）|TypeError|nameはfloat型である必要があります|
|光学スカラーが非有限値|ValueError|nameは有限値である必要があります|
|光学スカラーが0以下|ValueError|nameは0より大きい必要があります|
|focusDistanceが配列以外（Noneを含む）|TypeError|focalStack.focusDistanceはnp.ndarray型である必要があります|
|focusDistanceの要素が浮動小数点以外|TypeError|focalStack.focusDistanceの要素は浮動小数点型である必要があります|
|focusDistanceが(K,)以外・画像枚数と不一致|ValueError|focalStack.focusDistanceは画像枚数Kに一致する(K,)の形状である必要があります|
|focusDistanceが非有限値を含む|ValueError|focalStack.focusDistanceの要素は有限値である必要があります|
|focusDistanceが0以下を含む|ValueError|focalStack.focusDistanceの要素は0より大きい必要があります|

## テスト方法

### 配置・共通規則

- 本実装の専用テストは`src/other/test/optimizeDepthMapTest.py`へ分離し、全ケースを1回で実行する。
- 実関数へ正常入力を直接渡す。呼び出し先のモック置換やテストのための入出力加工は行わない。
- 各テストの概要・入力全要素・実行コード・期待条件・期待出力・実際の出力・比較・合否を日本語で表示する。
- 既知計算の行列は行数・列数ともに4以下とし、近似比較は共通規則の`rtol=0.0`、`atol=1e-4`を用いる。

### 現在の仮置きを含む主関数の検証範囲

- 専用テストと`alternatingMinimizationTest.py`で本関数へ直接入力し、浮動小数点配列、shape `(H, W)`、全要素が有限かつ0.1以上10以下であることを確認する。具体的な真の深度は未検証とする。
- この合格をグリッドサーチ・黄金分割探索・深度精度の合格とはみなさない。
- 専用の個別テスト1〜4は1×2・2×2（2チャネル）・3×2・1×1画像を直接渡し、深度の型・shape・有限性・探索範囲と入力保持を確認する。
- 個別テスト5・6は画素サイズ1の正常入力で全候補のカーネルが同じとなる条件でgridSearch()を呼び、先頭区間(0.1,0.2)を比較する。個別テスト7・8は正の実MSEが全候補で同点となり、100反復後に区間下限0.1へ近づくことをrtol=0、atol=1e-4で確認する。実画像の精度評価とは区別する。
- 統合テスト1はalternatingMinimization()へ空でない画像を入力し、深度とAIF画像の戻り値を確認する。calcFISTAUpdate()の本実装後は仮置きのゼロ画像を期待せず、AIFの浮動小数点要素・shape (1,1,2)・有限性・全値0以上255以下を確認する。深度の型・shape・有限性・探索範囲の検証は維持する。実際の画素値も省略せず表示し、未知の最適解の真値を推測しない。
- 異常系は画像のNone・代表的な型1種・要素型・次元・各空軸・非有限値・値域・C/H/Wの対応に加え、各光学値の型・非有限値・正値、合焦距離のshape・個数を独立に検証する。入力保持も確認する。

### 本実装時に確認する内容

- 個別テスト: 戻り値が画像と対応するshape `(H, W)`の浮動小数点配列1つで、全深度が0以上であることを確認する。最適化の既知出力を推測で定めない。
- 統合テスト: 空でない正常な焦点スタックとAIF画像を入力し、`alternatingMinimization()`が返却深度をカーネル生成へ渡せることを確認する。
- 異常系テスト: None、不適切な型の代表1種類、shape・数値条件の違反を1項目ずつ入力し、確定した例外と比較する。
- 本実装の正常入力例はAIFImageが`[[[0.0, 255.0]]]`、焦点スタック画像が`[[[[0.0, 255.0]]], [[[255.0, 0.0]]]]`とし、光学パラメータにはクラスの条件を満たす値を設定する。深度出力はshape (1,2)と全深度0以上を検証し、真値は推測しない。
- 異常系は上表の各条件を独立に検証する。NaN・正負の無限大、負値・255超過、各空軸、C・H・Wの不一致は個別ケースとする。近似比較では丸めずrtol=0.0、atol=1e-4を用いる。
- 探索端点・同点・黄金分割の停止条件・ボケ生成の境界処理は補助関数の専用仕様とテストへ分離し、本関数の実装前にアルゴリズム詳細の確定を必須とはしない。

## 処理フロー目視チェックリスト

- [ ] 深度マップを画素ごとの反復より前に1回初期化している。
- [ ] 各画素を取り出し、グリッドサーチの後で黄金分割探索を呼び出している。
- [ ] グリッドサーチの前後の候補深度を、黄金分割探索の区間として渡している。
- [ ] 両補助関数へ同じAIF画像全体・focalStack・対象座標y・xを渡している。
- [ ] 必須引数の後に探索条件を渡し、補助関数の定義でも末尾にデフォルト付きで並べている。
- [ ] 黄金分割探索から受け取った深度を対応する画素位置へ代入している。
- [ ] 全画素の処理後に深度マップ1つを返している。

## 回答により確定した内容

- maxKernelSizeはint型の17であり、一辺の長さを表す。
- 補助関数の引数順序は参考内容を基本とし、optNear・optFarと1画素の深度はfloat型とする。
- near・farを深度サンプルに含める。最適候補が端点の場合は、その端点と直近の内側の候補で区間を作る。
- 黄金分割探索からは、さらに細かく最適化した1画素の深度を取得する。MSEを深度として返さない。
- 黄金分割探索の更新式・終了条件・目的関数の性質は補助関数の責務であり、親関数の作成とは分離する。
- ボケ半径0、画像境界、局所カーネル、画像値スケールの詳細は補助関数の専用仕様で確定する。
- 親関数の入力チェック・例外・テスト条件の決定はユーザーから委任された。今回定めた条件は上記の前提条件・例外とテスト方法に記載した。

## 呼び出し契約の確定事項

- AIF画像は全体を渡し、焦点スタックはFocalStackのまま渡す。対象座標はy、xの順に別引数で渡す。
- グリッドサーチの探索条件と黄金分割探索の反復条件は、必須引数の後、末尾のデフォルト付き引数にまとめる。親関数からはキーワード引数で明示的に渡す。
- 補助関数を単独で呼ぶ場合は探索条件を省略でき、上記のデフォルト値を使う。専用テストでは条件を省略した場合と明示的に同じ値を渡した場合の一致、および条件を変更した場合の扱いを補助関数の仕様に従って確認する。
- 黄金分割探索の許容誤差はMSE閾値とし、探索式・同点処理はgoldenSectionSearch.md、MSE評価はcalcDepthMSE.mdに従う。画像境界・半径0は各画像処理の仕様を参照する。実画像の精度は別途評価する。

## 参考内容（変更前の記述）

以下は変更前の記述を保存したものであり、旧クラス構造・旧ツリー・未確定の数式を含む。現在の実装指示としてそのまま採用しない。補助関数の詳細は専用仕様書へ分離する際の資料とし、本文の未確定事項を先に解消する。

## 目的
モジュール`depthFromDefocus.py`内に`optimizeDepthMap()`関数を作成する

## 関数のツリー構造図
() はその関数を定義しているモジュール名を示す
```
.
└── myExtrinsicParameterCalibration (triangulate3DHPE)
    ├── eightPointAlgorithm (eightPointAlgorithm)
    ├── depthFromDefocus (depthFromDefocus)
    │   ├── initAIFImage (depthFromDefocus)
    │   └── alternatingMinimization (depthFromDefocus)
    │       ├── optimizeDepthMap (depthFromDefocus)
    │       │   ├── gridSearch (depthFromDefocus)
    │       │   └── goldenSectionSearch (depthFromdefocus)
    │       ├── optimizeAIFImage (depthFromDefocus)
    │       └── bFinishUpdate (depthFromDefocus)
    └── recoverRealScaleTranslation (triangulate3DHPE)
```
<!-- 構造図一時保存用
## myExtrinsicParameterCalibration (triangulate3DHPE)
### eightPointAlgorithm (eightPointAlgorithm)
### depthFromDefocus (depthFromDefocus)
#### initAIFImage (depthFromDefocus)
#### alternatingMinimization (depthFromDefocus)
##### optimizeDepthMap (depthFromDefocus)
###### gridSearch (depthFromDefocus)
###### goldenSectionSearch (depthFromdefocus)
##### optimizeAIFImage (depthFromDefocus)
##### bFinishUpdate (depthFromDefocus)
### recoverRealScaleTranslation (triangulate3DHPE)
 -->

## optimizeDepthMap 関数
現在のコードは`alternatingMinimization()`の接続用の仮置きであり、shape `(H, W)`の浮動小数点ゼロ配列だけを返す。以下の深度最適化アルゴリズムと詳細な入力検証は未実装である。

初期AIF画像または更新されたAIF画像にガウスぼかしカーネルをかけて作成したぼけスタック（blur stacks）と入力された焦点スタック（focal stacks）とでMSEを計算し、画素ごとに並列で深度を最適化する<br>
深度が決まれば順モデル（forward model）からぼかしカーネルが求められることから、グリッドサーチと黄金分割探索を用いて画素ごとに最適化を行う。

### 入力・出力
（*は関数の出力を示す）
- AIF画像 $I \in \R^{C \times H \times W}$（最初のループでは初期AIF画像 $I_{init}$ を入力）
- 焦点スタック画像 $J \in \R^{K \times C \times H \times W}$
- 撮影時のカメラパラメータ
- 深度マップ $Z \in \R^{H \times W}$ *

### ハイパーパラメータ
以下のパラメータは`depthFromDefocus.py`モジュール内部で設定する<br>
引数には含めない

- 最大カーネルサイズ `maxKernelSize`
    - ガウスぼかしをかけるある画素を中心として、このサイズより外側の画素にかけるガウスぼかしを全て0とする
- グリッドサーチでのパラメータ
    - 想定される深度範囲
        - 写っている物体がカメラから見てどの深度にありうるかを設定する値
        - 最小深度 `near` 、最大深度 `far` の2つ
            - 単位はm
    - 深度サンプリング数 `SamplingNum`
        - 深度範囲の中から等間隔に取得するサンプリングの数を決定する
- 黄金分割探索でのパラメータ
    - 最大反復回数 `maxIteretionLim`（本誌では100回）
    - 許容誤差 `comvergenceTolerance`（本誌では $10^{-2}$ ）


### 処理フロー
- 以下を画素ごとに行う（並列可）
    - 0で初期化したの深度マップを定義
    - グリッドサーチによる大まかな深度推定
        - 関数名: gridSearch
        - 入力・出力
            - AIF画像
            - 焦点スタック
                - 撮影時のカメラのパラメータ
            - 想定される深度範囲
            - 深度サンプリング数
            - 最適な深度サンプルの前後のサンプルの深度*
                - 最適近傍深度*
                - 最適遠方深度*
    - 黄金分割探索による詳細な深度推定
        - 関数名: goldenSectionSearch
        - 入力・出力
            - 焦点スタック
                - 撮影時のカメラのパラメータ
            - 最適な深度サンプルの前後の深度
            - 最大反復回数
            - 許容誤差
            - 1画素の深度*
    - 対応する位置の深度マップに値を代入する
- 深度マップ* を返す

### gridSearch関数
入力された深度範囲から等間隔に取得した深度サンプルのうち、最も焦点スタックに近い画像が生成された深度を求め、その前後のサンプルの深度を返す<br>
求められる深度は1画素の深度であることに注意

#### 入力・出力
（*は関数の出力を示す）
- AIF画像 `I` $\R^{C \times H \times W}$
- 焦点スタック `J`
    - 焦点スタックの各画像用の独自クラス `FocalStack` を要素にもつ配列
        - 画像 `J[].img` $\R^{C \times H \times W}$
        - 撮影時のカメラのパラメータ `J[].params`
            - 焦点距離 `.f`
            - レンズ開口径 `.D`
            - 物体の合焦距離 `.Zf`
            - ピクセルサイズ `.ps`
- 最大カーネルサイズ `maxKernelSize`
- 想定される深度範囲 `near`, `far`
- 深度サンプリング数 `n`
- 最適な深度サンプルの前後のサンプルの深度*
    - 最適近傍深度 `optNear`
    - 最適遠方深度 `optFar`

#### 処理フロー
- `far` と `near` の間の深度から、等間隔に `n` 個の深度サンプル配列 `depthSamples` を取得する
    - `depthSamples` は深度が昇順になるようになっている
- 各深度サンプル `depthSamples[i]` に対して焦点スタックの各画像のパラメータ `J[j].params` を用いてボケ半径 `blurRadius[j]`を計算
    - $b=D\frac{|Z-Z_f|}{Z}\frac{f}{Z_f-f}$, $ blurRadius = \frac{b}{2ps}$
        - $Z$ が `depthSamples[i]` に対応
- 以下の処理で各焦点スタックに対応するガウスぼかしカーネル `blurKernel[j]` を生成する
    - $\R^{2r \times 2r}$ の、`A[j]=GaussianPSF(blurRadius[j])` を求める
        - `r` は最大カーネルサイズの半径であり、`r=maxKernelSize/2` となる
        - $G_{i,j}(u,v)=\exp(-\frac{u^2+v^2}{2\sigma^2})$ となり、これを計算する関数が `GaussianPSF()`
- ガウスぼかしカーネルを正規化する $\bar{G}_{i,j}(u,v)=\frac{G_{i,j}}{\sum_{u=-r}^r\sum_{v=-r}^r G_{i,j}(u,v)}$
- 作成したガウスぼかしカーネルをAIF画像に畳み込んだぼけスタック `B[j]` を作成する
    - 各ぼけ画像`B[j]`は、チャネル、画素の順に並べた $\R^{C\times HW}$ の二次元配列とする
    - K枚をまとめたぼけスタックは $\R^{K\times C\times HW}$ とする
- 以下の数式に従って、MSEを計算する
    - $e(i,j)=\frac{1}{KC}\sum^K_{k=1} \sum^C_{c=1} \left(J_k(c,i,j)-\hat{J}_k(c,i,j)\right)^2$
    - 計算結果は各深度サンプルに対応する `MSEResult[i]` に格納しておく
- 最小のMSEを持つ深度を特定し、そのインデックスを `optMSEIdx` に代入
- その前後の深度サンプルを出力する
    - `optNear = depthSamples[optMSEIdx-1]`
    - `optFar = depthSamples[optMSEIdx+1]`

### goldSectionSearch関数
求めた最適な深度より細かい詳細な深度を求めるため、黄金分割探索を行うことで求めていく。<br>
黄金分割探索は、提示された領域で最適な箇所が必ず存在するという前提（凸関数の最小化）で、その領域を黄金比で分けたのち、どちらの領域に最適解が存在するのかを選択する。<br>
これを目的のMSE値になるか、指定した反復回数を繰り返すことで、より詳細な範囲で最適な深度を求めることができる。

#### 入力・出力
（*は関数の出力を示す）
- 最適な深度サンプルの前後の深度
    - `optNear`
    - `optFar`
- 焦点スタック
- 最大反復回数 `maxIteretionLim`
- 許容誤差 `comvergenceTolerance`
- 1画素の深度*

#### 処理フロー
- グリッドサーチで求めた `optNear` から `optFar` までの範囲で黄金比 $1: \phi$ になるような `sectionDepth` を決める
    - $\phi = \frac{1+\sqrt{5}}{2} \approx 1.618 $
    - `sectionDepth = (phi*optFar + optNear)/(1+phi)`
- その3点の中で広い方の区間内で新たに `nextSectionDepth` を決める
    - `nextSectionDepth = a + (b - a)` となる
- `sectionDepth, nextSectionDepth` それぞれでMSEを計算
    - `MSESectionDepth, MSENextSectionDepth` にそれぞれ代入
- `MSENextSectionDepth < MSESectionDepth` の場合
    - 探索区間を `optNear = sectionDepth, optFar = optFar` に設定し直す
- `MSENextSectionDepth >= MSESectionDepth` の場合
    - 探索区間を `optNear = optNear, optFar = nextSction` に設定し直す
- 反復回数が `maxIteretionLim` に達するか、 `min(MSENextSectionDepth, MSESectionDepth) <= comvergenceTolerance` を満たすまで上記の操作を繰り返す
    - 条件に達した場合、深度マップの1画素として `min(MSENextSectionDepth, MSESectionDepth)` を返す






