# applyA 関数

## 目的・配置

巨大なぼかし行列Aを作らず、1チャネルの内部列ベクトルへ画素ごとの局所Gaussianカーネルを適用し、K枚分の結果を連結した列ベクトルを返す。数値的には既存の `A * inputVector` と同じ演算を行う。

- 公開名: `DfD::applyA()`。
- 宣言先: `src/convertC++/include/depthFromDefocus.hpp`。
- 実装先: `src/convertC++/modules/depthFromDefocus.cpp`。
- 使用言語: C++17、Eigen、OpenCV coreのparallel_for_()。
- 実装段階: 仕様書作成のみ。関数・専用テストは未実装。
- 関連方針: [matrixFreeBlurOperator.md](matrixFreeBlurOperator.md)。Python単独実装や他の最適化関数のコードは今回変更しない。

## 入出力

```cpp
Eigen::VectorXd
applyA(const Eigen::VectorXd& inputVector, const Eigen::MatrixXd& depthMap, const FocalStack& focalStack);
```

|引数名|型・shape|内容|
|---|---|---|
|`inputVector`|`const Eigen::VectorXd&`、`(HW,1)`|演算対象の1チャネルの内部列ベクトル。有限のdouble値。負値・255超過も許可する|
|`depthMap`|`const Eigen::MatrixXd&`、`(H,W)`|今回の周回で固定した深度。全要素が有限かつ正、単位m|
|`focalStack`|`const DfD::FocalStack&`|画像枚数K、H・W、および光学パラメータの取得元|
|`blurVector`|戻り値`Eigen::VectorXd`、`(KHW,1)`|K枚分の積和結果。画像番号順に連結。クリッピング・丸め・正規化を行わない|

ユーザー確認により光学値はFocalStackから取得し、別引数へ重複して渡さない。FocalStackの詳細は [FocalStack.md](FocalStack.md) を参照する。

- K・H・Wは1以上。H・WはfocalStack.imgの第2・第3軸と一致し、depthMap.rows()・cols()とも一致する。inputVector.size()はH×Wとする。
- focalLength、focusDistance、apertureDiameter、pixelSizeはfocalStackの同名属性から取得する。focusDistanceはK要素で、全要素が有限かつfocalLengthより大きい。他の光学値は有限かつ正。単位は既存カーネル関数と同じ。
- focalStack.imgの画素値を畳み込む関数ではない。実際の演算対象はinputVectorであり、焦点スタックは寸法と光学値の取得にのみ使用する。
- 本関数は1チャネル分を処理する。呼び出し側がチャネル別に渡し、結果を同じチャネルへ格納する。入力全体や他チャネルのコピーは行わない。
- ベクトルは既に平坦化した内部データであり、本関数で画像のreshape・リサイズは行わない。

## 画素・出力位置の対応

N=H×Wとする。

```text
p = y * W + x           入力画像内の画素番号
y = p / W               整数除算で行番号を復元
x = p % W               余りで列番号を復元
i = k * N + p           出力ベクトルの格納位置
```

出力の先頭N要素は画像0、その次のN要素は画像1に対応する。Eigen行列のメモリ配置に依存せず、この添字関係で参照・格納する。

## 設定値

|設定|取得元・初期値|条件|
|---|---|---|
|`maxKernelSize`|`DfD::DfDDefaults::maxKernelSize`、既存初期値17|1以上の奇数|
|`minBlurRadius`|`DfD::DfDDefaults::minBlurRadius`、既存初期値2|0以上|

関数の開始時に設定をローカルへ読み取り、全画素のカーネル生成に同じ値を明示して渡す。独自の数値定数・設定引数は追加しない。呼び出し中および同じ作用素を使用するAIF最適化中に、深度・光学値・設定値を変更しない。

## 処理フロー

1. depthMapとfocalStackからH・W・K・Nを取得し、既存のカーネル設定を読み取る。
2. K×N要素の出力ベクトルblurVectorを事前確保する。
3. `cv::parallel_for_(cv::Range(0, N), ...)`を呼び出す。ラムダ式は`const cv::Range& range`を受け取る。
4. 各ラムダ呼び出し内のfor文で担当範囲のpを取り出し、`y = p / W`、`x = p % W`を求める。
5. for文で画像番号kを0からK-1まで取り出し、処理フロー6〜8を行う。
6. `DfD::_makeGaussianBlurKernel()`へdepthMap(y,x)、画像kの光学値、読み取った設定を渡し、第1戻り値のblurKernelを取得する。
7. `DfD::_calcLinearBlurPixel()`へinputVector・blurKernel・H・W・x・yを渡し、1画素分のクリッピングしない積和結果を取得する。
8. `blurVector(k * N + p)`へ結果を格納する。
9. `cv::parallel_for_()`の全範囲が完了した後、blurVectorを返す。

1画素につき1スレッドを作るわけではない。OpenCVの分割範囲内で複数画素を処理する。全体行列A・Gram行列・全画素分の局所カーネル一覧は作成しない。局所カーネルは今回の(k,p)で生成し、次の処理へ進む際に解放・再利用できる一時領域に限る。キャッシュはこの初期仕様では導入しない。

### 並列処理の条件

- 入力、深度、焦点スタック、設定値は読み取り専用で共有する。blurKernelや積和の作業変数は各呼び出し・各画素のローカルとする。
- 各pはちょうど1つの分割範囲へ属し、その担当だけが全kの`k * N + p`へ書き込む。他の担当との加算・書き込み競合はない。出力を並列処理中にリサイズしない。
- 分割数・処理順は固定せず、1スレッドや逐次バックエンドでも同じ結果とする。新しいスレッド数引数は設けない。
- cv::RangeのためNがintの正の範囲に収まることを前提とし、安全に確認してから変換する。K×Nと各添字もEigen::Index・確保可能なサイズに収まることを前提とする。int上限を超える画素数への別の分割方式は今回の対象外。

## 使用関数の呼び出し

### DfD::_makeGaussianBlurKernel()

仕様書: [makeGaussianBlurKernel.md](makeGaussianBlurKernel.md) のC++版。現在の実装名には先頭の`_`がある。

```cpp
const auto kernelResult = DfD::_makeGaussianBlurKernel(depthMap(y, x), focalStack.focalLength, focalStack.focusDistance(k), focalStack.apertureDiameter, focalStack.pixelSize, maxKernelSize, minBlurRadius);
const Eigen::MatrixXd& blurKernel = std::get<0>(kernelResult);
```

- 入力: 正の深度、共通光学値、画像kの合焦距離、カーネルサイズ、最小ボケ半径閾値。
- 出力: 正規化済みカーネル、錯乱円直径b、sigma、正規化前カーネルの4要素。applyA()は第1要素だけを使用する。
- カーネルはmaxKernelSize四方の非負・総和1のMatrixXd。細かな計算と閾値条件は同仕様書へ任せる。

### DfD::_calcLinearBlurPixel()

新しい補助関数。仕様書: [_calcLinearBlurPixel.md](_calcLinearBlurPixel.md)。

```cpp
const double blurPixel = DfD::_calcLinearBlurPixel(inputVector, blurKernel, H, W, x, y);
```

- 入力: HW要素のベクトル、局所カーネル、H・W、対象座標x・y。
- 出力: 対象座標のdoubleの積和結果1つ。符号・255超過を保持する。
- 画像範囲外は0、カーネル非反転、境界の再正規化なし。詳細な積和は別仕様書へ分離する。
- 既存の`_calcBlurPixel()`は上限255への処理を含むため使用せず、その仕様・実装も変更しない。

## 前提条件・例外

- 既存C++数値関数と同様、入力の型はC++署名で表し、shape・要素数・有限性・光学値・設定値などの前提条件は呼び出し側が保証する。本仕様でPython型のNone・型違反チェックを追加しない。
- inputVectorは有限の符号付き実数を扱う。画像値域0〜255による入力拒否・投影を行わない。
- 計算結果が非有限となる場合は`std::domain_error`、日本語メッセージ「順方向演算の結果は有限値である必要があります」を送出する。未完了のベクトルを正常な戻り値として返さない。
- メモリ確保や既存補助関数で発生した例外を握りつぶさない。並列実行中の例外が呼び出し元へ伝播することは実装時に確認し、正常終了として扱わない。
- 符号付きの出力は線形演算の結果であり、保存用画像ではない。0〜255への投影はFISTA更新側の従来の位置で行う。

## テスト方法

テスト先は`src/other/test/applyATest.cpp`。実applyA()と実補助関数を使用し、置換しない。全ケースの入力・実行コード・期待出力・実際の出力・合否を日本語で表示し、最初の不合格で停止する。設定変更は既存公開設定へ実行前に行い、終了時に元へ戻す。

### 個別テスト1: ボケなし・符号と255超過の保持

- H=1、W=2、K=2、inputVector=`[-1,300]`、depthMap=`[[1,2]]`。
- focalLength=0.05、focusDistance=[1,2]、apertureDiameter=0.01、pixelSize=1。設定はmaxKernelSize=3、minBlurRadius=2。
- 焦点スタックの画像値は正常な0の配列とする。全局所カーネルが中心1になる条件で、期待出力は列ベクトル`[-1,300,-1,300]`。負値と255超過がそのまま返ることを確認する。

### 個別テスト2: 異なる深度・画像順・境界処理

- H=1、W=2、K=2、inputVector=`[2,-4]`、depthMap=`[[1,2]]`。
- focalLength=0.5、focusDistance=[1,2]、apertureDiameter=1、pixelSize=1/12。設定はmaxKernelSize=3、minBlurRadius=2。正常な焦点スタック画像を用意する。
- `a2 = exp(-1/8)`、`a3 = exp(-1/18)`、`Z2 = (1+2*a2)^2`、`Z3 = (1+2*a3)^2`とする。対応する小規模Aの固定期待値は次の4×2行列であり、applyA()本体では生成しない。

```text
A = [[1,       0],
     [a3/Z3,   1/Z3],
     [1/Z2,    a2/Z2],
     [0,       1]]

期待出力 = [2,
            (2*a3-4)/Z3,
            (2-4*a2)/Z2,
            -4]
         ≈ [2, -0.25206646815840925418286369083537398938,
               -0.20012419072924994386252413718381036958, -4]
```

上記の値はDecimal精度50桁で独立に算出した。テストでは固定期待値を使用し、比較前に丸めない。境界ではカーネルの画像外部分を0として扱うため、残った重みの総和で割り直さない。

### その他の個別・統合テスト

- 1×1、1×W、H×1、2×2の小規模入力で画素位置、型VectorXd、KHW要素、有限性、全入力保持、入力と出力の独立性を確認する。これらはKHWも4以下にし、2×2ではK=1とする。ゼロ入力は全出力0を期待する。
- 同じ寸法と光学値でfocalStack.imgの画素値だけが異なる正常スタックを用意し、inputVectorが同じなら同じ出力になることを確認する。
- 同じ深度・設定を固定し、線形性`applyA(a*v+b*u) = a*applyA(v)+b*applyA(u)`を実関数への直接入力で確認する。大きな行列やテスト用の代替畳み込み関数を作らない。
- 小規模の既存実`_makeGaussianFullKernel()`で得たAとvの実行列積を比較する。参照行列は行・列とも4以下とし、通常実行経路へA生成を追加しない。
- OpenCVの設定を使って1スレッドと複数スレッドで複数回実行し、全要素と入力保持を比較する。バックエンドが実並列に対応しない場合は並列動作を未検証とする。
- 数値比較はrtol=0、atol=1e-4。型・shape・整数添字は完全一致。applyAT()との内積検証やFISTA・L推定への接続は、それらの個別契約と実装が揃ってから実施する。

### 異常系・未検証

- 前提条件違反の不正入力を直接渡す拒否テストは、入力チェックを省略するC++方針上の対象外。計算途中の非有限値や実メモリ確保失敗については、安全に再現できるケースだけで例外伝播を検証する。再現できないものは未検証とする。
- 巨大画像のメモリ・速度・推定精度は未検証。速度計測を行う場合は、解像度・K・カーネルサイズ・スレッド設定と計測条件を記録し、事前に高速化率を保証しない。

## 処理フロー目視チェックリスト

- [ ] 出力ベクトルを事前確保してからparallel_for_()を呼んでいる。
- [ ] 渡されたrangeのpだけを取り出し、y・xへ復元してからkを反復している。
- [ ] 同じ出力画素の深度と画像kの光学値でカーネルを作り、その後に線形積和の補助関数を呼んでいる。
- [ ] 得られた画素をkN+pへ格納し、担当外の要素へ書き込まない。
- [ ] 入力・設定を変更せず、A・Gram行列・全画素分のカーネルキャッシュを生成しない。
- [ ] 全範囲の完了後にクリッピングせず結果を返す。

## 確定事項・検証状況

- ユーザー確認済み: 入力はHW×1、出力はKHW×1。深度と焦点スタックを受け取り、画素ごとに並列畳み込みを行う。光学値はFocalStackから取得し、別引数にしない。
- 本仕様の設計: 公開名・配置・補助関数名・既存公開設定の取得・pの内側でのk反復・キャッシュを導入しない初期方式は、既存の行列フリー方針と読みやすい親フローに合わせた構成。
- 実装に必要な入出力の未確定事項はない。applyAT()や呼び出し元の新契約は別途仕様化する。
- コードと数値テストは未作成。上記の期待値計算と、実applyA()の動作検証は区別する。
