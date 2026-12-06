# calcLipschitz 関数

## 目的と責務

Gaussianカーネル行列から、FISTA()のステップサイズに使用するリプシッツ定数Lを求める。画像の更新やカーネル生成は行わない。

仕様根拠: 入出力は[optimizeAIFImage.md](optimizeAIFImage.md)の「使用関数の呼び出し / calcLipschitz()」と既存コード、計算手順は本仕様書末尾へユーザーが追記した「参考内容」に従う。親仕様の旧記述より本仕様の処理フローを優先する。

## 配置ファイル名・公開名

- 配置ファイル名: `depthFromDefocus.py`（`src/modules/`配下）
- 公開名: `calcLipschitz()`

## 使用言語

Python

## C++行列フリー版の戻り値（2026-12-06確定）

[行列フリー化方針](matrixFreeBlurOperator.md)に従い、AとAᵀAを構築せず、順方向・転置演算を用いてLを推定する。以下は実装予定の契約であり、現在の実コードの4戻り値とは区別する。

|返却順|名前|C++型・shape|意味|
|---|---|---|---|
|1|L|double|最大固有値の推定値の2倍。FISTAのステップサイズに使用する|
|2|w|Eigen::VectorXd、N要素|最後のべき乗反復で計算した正規化前の`Aᵀ(Av)`|
|3|wNorm|double|上記wのL2ノルム|

- 戻り値型は `std::tuple<double, Eigen::VectorXd, double>`。ユーザー指定によりgramMatrixだけを除き、L・w・wNormの意味と順序は維持する。
- wは最終のレイリー商計算で上書きせず、最後の反復で正規化に使用した値を保持する。
- Gram行列は確認用にも生成・返却しない。実装時は呼び出し元・バインディング・型スタブ・専用テストを3出力へ更新する。
- 専用テストでは3出力の型・shape・値を比較し、Gram行列を返すことを期待しない。行列フリー版の具体的な入力契約・計算途中の異常系は作用素の仕様確定後に更新する。
- Python単独実装の契約は変更しない。下記のC++版は変更前の契約として残し、行列フリー版の実装時には本節を優先する。

## C++版の変更前の契約（2026-11-29）

- 宣言: `src/convertC++/include/depthFromDefocus.hpp`、実装: `src/convertC++/modules/depthFromDefocus.cpp`。
- `std::tuple<double,Eigen::MatrixXd,Eigen::VectorXd,double> calcLipschitz(const Eigen::MatrixXd& gaussianFullKernel, int powerIterationTimes);`。既定引数・重複する設定定数は追加しない。
- ユーザー指定によりC++版はL、gramMatrix(N,N)、最後の反復の正規化前w(N)、wNormの順で返す。フロー3でw・wNormをループ外へ用意し、フロー5・6で代入、フロー9で4要素tupleを返す。目視の「L1つ」はこの4要素の返却順と読み替える。Python契約は変更しない。
- 全正常系で4要素の型・shape・有限性と入力保持を確認する。個別9はA=[[1,0],[0,1],[1,1],[2,1]]、1反復で、L=204/13、gramMatrix=[[6,3],[3,3]]、w=[4.5,3]、wNorm=5.408326913195984を固定期待値と比較する。表示プログラムも同じ4出力を受け取り表示する。従来8件と計算異常4件も継続する。
- 本文の処理フロー1〜9と目視チェック8項目を適用する。入力チェックは従来のC++方針で省略し、本文の前提条件は呼び出し側が保証する。ゼロノルムと計算途中の非有限値は本文と同じ日本語メッセージのstd::domain_errorで拒否する。
- `src/other/test/calcLipschitzTest.cpp`で個別1〜8の固定期待値・double型・有限性・入力保持を確認する。異常系1〜4はゼロ行列、Gramのオーバーフロー、ノルムのオーバーフロー、極小値によるゼロノルムを確認する。入力自体は有限とし、例外型・メッセージを比較する。rtol=0、atol=1e-4。
- ユーザー指定の表示プログラムは`src/convertC++/test.cpp`へ配置する。先ほどのA=`[[1,0],[0,1],[1,1],[2,1]]`とpowerIterationTimes=1を実calcLipschitzへ渡し、戻り値L、gramMatrix、w、wNormを表示する。Gram行列は`[[6,3],[3,3]]`、初期v=[1/2,1/2]、更新・正規化後v=[3,2]/sqrt(13)となり、期待Lは204/13（約15.692307692307692）。
- Python固有の型・None・入力検証ケースとsys.settrace観測は適用しない。Gram計算1回、指定回数の反復、各反復の正規化、内部shapeはソース目視で確認し、正常値の既知出力と計算異常を実関数で検証する。
- optimizeAIFImageから実LをFISTAへ渡す接続と、ゼロ・非有限計算の例外伝播はoptimizeAIFImageTest.cppで確認する。未検証: 実画像の収束・精度と交互最適化全体の評価。

## 実装段階

入力検証と処理フロー1〜9を実装する。A.T @ Aを1回だけ計算し、指定回数のべき乗法とレイリー商で最大固有値を近似してLを求める。FISTA()の最適化・制約・内部反復は本関数の責務に含めない。

## 使用外部ライブラリ・モジュール

- NumPy: `import numpy as np`。行列・ベクトルの表現と行列積、`np.ones()`による初期ベクトル作成、`np.linalg.norm()`によるベクトルのノルム計算に使用する。
- 入力は通常のnp.ndarrayとし、0も配列要素として保持する。

## 使用独自クラス

なし。FocalStack・画像・深度マップではなく、生成済みカーネル行列を直接受け取る。

## 引数

|引数名|型|shape|要素の型|単位|説明|
|---|---|---|---|---|---|
|gaussianFullKernel|np.ndarray|(K * H * W, H * W)|float|カーネル重み|親関数が内部名Aとして扱う生成済みGaussianカーネル行列|
|powerIterationTimes|int|-|-|回|1以上のべき乗法の反復回数。親関数はPOWER_ITERATION_TIMESを渡す|

引数順はgaussianFullKernel・powerIterationTimes。現在の関数定義にデフォルト引数はない。Kは焦点スタック画像枚数、H・Wは高さ・幅。K・H・Wそのものは受け取らず、行列の行数・列数を使用する。floatの精度は固定しない。

## ハイパーパラメータ

|パラメータ名|型|親から渡す既定値|定義箇所・説明|
|---|---|---|---|
|powerIterationTimes|int|100|depthFromDefocus.pyのモジュール定数POWER_ITERATION_TIMES。親関数から第2引数として渡す|

本関数内で数値100を重複して固定しない。参考内容の100回は親から渡す既定値に対応し、実際はpowerIterationTimes回反復する。反復回数は1以上の整数とする。早期収束判定や安全係数は追加しない。

## 戻り値

|戻り値名|型|shape|説明|
|---|---|---|---|
|L|float|-|FISTA()へ渡すリプシッツ定数|

戻り値はスカラー1つ。反復後の単位ベクトルvから`maxEigenvalue = v.T @ (A.T @ A) @ v`を近似し、`L = 2 * maxEigenvalue`を返す。固有値・固有ベクトルは返さない。非有限の計算結果、正規化時のゼロノルムはValueErrorとし、全要素0の入力行列もゼロノルムとして拒否する。浮動小数点の精度は固定しない。

## 処理フロー

参考内容に従い、A.T @ Aを1回だけ計算して反復と固有値評価に使用する。以下のノルムは参考内容のベクトルの大きさをL2ノルムとして表したものとする。

1. gaussianFullKernelを内部行列Aとして受け取り、`N = A.shape[1]`としてベクトルの要素数を取得する。
2. `gramMatrix = A.T @ A`を計算し、反復と固有値評価に使用する行列として保持する。
3. `v = np.ones(N, dtype=float) / N`として初期ベクトルを用意する。参考内容のmnはNに対応する。
4. for文でpowerIterationTimes回、処理フロー5・6を繰り返す。
5. `w = gramMatrix @ v`として次のベクトルを計算する。
6. `wNorm = np.linalg.norm(w)`を計算する。wNormが非有限または0の場合は日本語メッセージ付きのValueErrorを送出する。それ以外は`v = w / wNorm`としてL2ノルム1に正規化する。
7. 反復終了後、`maxEigenvalue = v.T @ gramMatrix @ v`としてA.T @ Aの最大固有値を近似する。
8. `L = float(2 * maxEigenvalue)`としてリプシッツ定数を求める。Pythonのfloatへ変換した結果の有限性も確認する。
9. Lをfloat値1つとして返す。

処理フロー2・5〜8で生成する行列・ベクトル・スカラーは、計算直後に有限性を確認し、NaN・正負の無限大を含む場合は日本語メッセージ付きのValueErrorを送出する。非有限値を後続の計算へ渡さない。

### 内部変数

|変数名|型・shape|説明|
|---|---|---|
|A|float要素のnp.ndarray、(KHW, HW)|入力カーネル行列|
|N|整数|Aの列数。H * W|
|gramMatrix|float要素のnp.ndarray、(N, N)|1回だけ計算して保持するA.T @ A|
|v|float要素のnp.ndarray、(N,)|べき乗法で使用する内部ベクトル|
|w|float要素のnp.ndarray、(N,)|gramMatrix @ vで取得する更新用ベクトル|
|wNorm|浮動小数点スカラー|wのL2ノルム|
|maxEigenvalue|浮動小数点スカラー|v.T @ gramMatrix @ vで近似するA.T @ Aの最大固有値|
|L|float|返却するリプシッツ定数|

初期vは全要素1/Nであり、初期化時点ではL2ノルム1とは限らない。固有値評価は反復内の正規化を経たvに対して行う。

## 使用関数の呼び出し

独自の補助関数は呼び出さない。`np.ones(N, dtype=float)`で初期ベクトルを作成し、`np.linalg.norm(w)`でL2ノルムを計算する。FISTA()は親のoptimizeAIFImage()からLを受け取る。

## 呼び出し元での使用例

optimizeAIFImage()は次の順に使用する。

```python
A = gaussianFullKernel
L = calcLipschitz(A, POWER_ITERATION_TIMES)
J = focalStack.allImg.reshape(C, K * H * W, 1)
I = AIFImage.reshape(C, H * W, 1)
updatedI, nextIterationTimes = FISTA(
    J, I, A, L, iterationTimes, FISTA_ITERATION_MAGNIFICATION,
)
updatedAIFImage = updatedI.reshape(C, H, W)
```

ここでJ・I・updatedAIFImageおよびFISTAの反復条件は親関数が取得・準備した値であり、本関数への入力ではない。Lは1回だけ計算し、全チャネルをまとめてFISTA()へ1回渡す。

## 前提条件・例外

- 親関数からは、float要素の2次元np.ndarray、shape (KHW, HW)、全要素有限かつ非負のカーネル行列が渡る。
- 親関数は行列shapeと画像サイズの対応を検証する。本関数ではK・H・Wを受け取らないため、画像サイズとの対応は親の責務とする。
- gaussianFullKernelはfloat要素の2次元np.ndarrayとし、行数・列数はともに1以上、全要素が有限かつ非負であることを本関数でも検証する。
- powerIterationTimesは1以上の整数とする。型違反・NoneはTypeError、0・負値はValueErrorとする。
- 全要素0の行列など、更新ベクトルのL2ノルムが0になる場合はValueErrorとし、0除算を行わない。計算途中または最終結果が非有限となる場合もValueErrorとする。
- 入力行列の内容・型・shapeを変更しない。
- 入力チェックを追加する場合、型違反・NoneはTypeError、shape・数値条件違反はValueErrorを日本語メッセージ付きで送出する。個別のメッセージは条件確定後に整理する。

### 例外メッセージ

|条件|例外|メッセージ|
|---|---|---|
|行列がNone|TypeError|gaussianFullKernelにNoneは指定できません|
|行列の型違反|TypeError|gaussianFullKernelはnp.ndarray型である必要があります|
|行列の要素型違反|TypeError|gaussianFullKernelの要素は浮動小数点型である必要があります|
|行列の次元違反|ValueError|gaussianFullKernelは2次元配列である必要があります|
|行列の空軸|ValueError|gaussianFullKernelの行数と列数は1以上である必要があります|
|行列に非有限値|ValueError|gaussianFullKernelの要素は有限値である必要があります|
|行列に負値|ValueError|gaussianFullKernelの値は0以上である必要があります|
|反復回数がNone|TypeError|powerIterationTimesにNoneは指定できません|
|反復回数の型違反・bool|TypeError|powerIterationTimesはint型である必要があります|
|反復回数が0以下|ValueError|powerIterationTimesは1以上である必要があります|
|gramMatrix・w・vの非有限値|ValueError|対象変数名の要素は有限値である必要があります|
|wNorm・maxEigenvalue・Lの非有限値|ValueError|対象変数名は有限値である必要があります|
|wNormが0|ValueError|wNormは0より大きい必要があります|

演算警告はnp.errstate()の局所スコープで抑制し、上表の検証によって非有限値を例外へ変換する。極小値が演算で0となった場合も、ゼロノルムなら同じ例外を送出する。代替値や安全係数で計算を継続しない。

## テスト方法

専用テストは`src/other/test/calcLipschitzTest.py`へ配置する。実関数へ直接入力し、関数の置換・モックへの差し替えは行わない。既知計算の行列は行数・列数ともに4以下、近似比較はrtol=0.0・atol=1e-4とする。

### 個別テスト（正常系）

- 本実装の戻り値が有限なfloat1つであることを確認する。
- 反復回数100、Aが2×2の単位行列の場合は期待L=2.0と比較する。Aが`[[1, 0], [0, 1], [1, 0], [0, 1]]`の場合はA.T @ A=2倍の単位行列なので、期待L=4.0と比較する。入力要素はいずれもfloatとする。
- 各反復後のvのL2ノルムが1であること、gramMatrix・v・wのshapeが処理を通して維持されること、最後のLが近似固有値の2倍であることを確認する。内部値を観測する場合も書き換えない。
- 反復回数1を正常な境界入力として確認する。1×1の入力行列`[[1.0]]`、反復回数1の期待出力は2.0とする。
- 実行前後で入力行列の内容・型・shapeが変化しないことを確認する。

#### 個別テストの既知値

|番号|A|反復回数|期待L|
|---|---|---|---|
|1|2×2単位行列|100|2.0|
|2|単位行列を2枚縦に並べた4×2行列|100|4.0|
|3|[[1.0]]|1|2.0|
|4|[[3.0]]|1|18.0|
|5|diag(2,1)|1|130/17|
|6|diag(2,1)|2|2050/257|
|7|diag(2,1)|100|8.0|
|8|[[1,2],[0,1]]|100|11.65685424949238（6+4√2）|

個別5・6の正規化後ベクトルはそれぞれ[4,1]/sqrt(17)、[16,1]/sqrt(257)であり、反復の途中も手計算できる。個別2と統合1ではsys.settrace()で読み取り専用に観測し、初期v=[0.5,0.5]、各反復後のL2ノルム1、gramMatrix・v・wのshapeと浮動小数点要素、Gram計算1回・指定100反復、Lが固有値近似の2倍であることを確認する。観測前のトレース設定はfinallyで復元する。

### 異常系テスト

本実装の専用テストで、以下を実関数へ直接入力して確認する。各ケースは対象の1条件だけを不正とし、その他の入力は正常にする。最初の不合格で後続を中止する。

|テスト対象|入力例・確認内容|期待例外|
|---|---|---|
|行列のNone|gaussianFullKernel=None|TypeError|
|行列の型|np.ndarray以外の代表1種類|TypeError|
|行列の要素型|整数要素の配列|TypeError|
|次元|1次元・3次元配列を個別に入力|ValueError|
|空行列|shape (0, 1)・(1, 0)を個別に入力|ValueError|
|非有限の入力|NaN・正の無限大・負の無限大を個別に1要素へ設定|ValueError|
|負の入力|1要素だけ負値とする|ValueError|
|反復回数のNone|powerIterationTimes=None|TypeError|
|反復回数の型|非整数の代表1種類|TypeError|
|反復回数の下限|0・負の整数を個別に入力|ValueError|
|ゼロノルム|全要素0の行列を入力し、0除算せず拒否する|ValueError|
|非有限の計算結果|有限・非負の大きな行列を入力し、行列積またはノルム等が非有限となった場合に拒否する|ValueError|

計算結果の非有限性のケースでは、入力自体にNaN・無限大を入れない。実際の浮動小数点演算で非有限値が発生する既知入力を使用し、内部値の書き換えや関数の差し替えは行わない。全例外のメッセージが日本語であることも確認し、個別メッセージを実装時に定めた場合はその期待値と比較する。

具体的な途中計算の異常系は、[[1e200]]でGramの非有限値、[[1e100]]で有限Gramから計算したL2ノルムの非有限値、[[1e-200]]でGramが数値上0となるゼロノルムを確認する。全て入力要素自体は有限・非負である。反復回数のboolも型違反として確認する。専用異常系は20ケースとする。

### 統合テスト

optimizeAIFImage()へ空でない2画像・2チャネルの焦点スタックとAIF画像、個別2の4×2行列、今回の反復回数200を渡す。POWER_ITERATION_TIMES=100で算出したL≈4がFISTA()の第4引数へ渡ることを確認する。実勾配更新による平均画像`[[[3,4]],[[5,6]]]`と次回用回数210を期待する。実際の200回の更新と210の引き継ぎはFISTATest.pyで確認し、勾配・投影はcalcFISTAUpdateTest.pyで確認する。親のゼロカーネルは異常系で計算不能例外の伝播を確認する。

## 処理フロー目視チェックリスト

- [ ] 行列の列数を取得した後に、その要素数の内部ベクトルを用意している。
- [ ] A.T @ Aを反復前に1回だけ計算し、反復と固有値評価で同じ行列を使用している。
- [ ] 全要素1/Nのベクトルを初期化した後に反復を開始している。
- [ ] 各反復でgramMatrix @ vの計算後にL2ノルムで正規化している。
- [ ] 反復後のベクトルから固有値近似を取得し、その後Lへ変換している。
- [ ] 固有値・ベクトルを公開戻り値へ追加せず、L1つを返している。

- [ ] 正規化の前にノルムの有限性と0でないことを確認し、異常時に後続へ進まず例外を送出している。
- [ ] 計算結果の有限性を確認してから後続の計算や返却へ進んでいる。

## 未確定事項・旧記述との不整合

主要な入力条件・計算不能時の例外・入力保持は確定済み。日本語例外メッセージと途中計算の異常系データは上記へ整理した。FISTA()の反復回数とcalcFISTAUpdate()の勾配・制約の計算は各専用テストで検証する。実画像の最適化精度・収束は別の未検証事項とする。

親仕様の旧反復式・固有値評価式に関する不整合は、ユーザー追記の参考内容に基づく本処理フローで解消する。Lの係数は2とし、FISTA側もこの定義に対応するデータ項を使用する必要がある。

# 参考内容
処理フロー
> 1. $v_0 = \mathbf{u}/mn, \mathbf{u}= [1,1,... ,1]^T \in \R^{mn}$
> 2.  $w_{k+1} =( A^T A )v_k$
> 3. $v_{k+1} = \frac{w_{k+1}}{|w_{k+1}|}$
> 4. 2,3を100回繰り返したのち、  $λ_{max}≈v^TA^TAv$  で最大固有値を近似
5. L=2\lambda_{max}(A^TA) よりリプシッツ定数を求める
6. Lを返す
A^TAはあらかじめ計算して、何かの変数に入れておく（A^TAの計算回数を減らす）
