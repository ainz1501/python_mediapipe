# optimizeAIFImage 関数

生成済みのGaussianカーネル行列と入力焦点スタックを使用し、受け取った反復回数でFISTAによってAIF画像を更新する。更新画像と、次回用に倍率を適用した反復回数を返す。

配置ファイル名: `depthFromDefocus.py`
使用言語: Python

## C++版（2026-11-29）

- 宣言: `src/convertC++/include/depthFromDefocus.hpp`、実装: `src/convertC++/modules/depthFromDefocus.cpp`。
- `std::tuple<Eigen::Tensor<double,3>,int,Eigen::Tensor<double,3>,Eigen::Tensor<double,3>,Eigen::Tensor<double,3>> optimizeAIFImage(const Eigen::MatrixXd& gaussianFullKernel, const FocalStack& focalStack, const Eigen::Tensor<double,3>& AIFImage, int iterationTimes);`
- ユーザー指定によりC++版は更新画像、次回用反復数、J(C,KHW,1)、更新前I(C,HW,1)、FISTAのstd::get<0>(result)で得た更新後列ベクトル(C,HW,1)の順で返す。全配列は所有Tensorで入力と独立した値。処理フロー6と目視の返却順は5要素に読み替える。Python版の2出力は変更しない。
- 専用テストの主関数の全正常系で追加出力の型・shape、JとallImg・Iと入力画像の画素順対応、更新列ベクトルと既知更新画像の一致を確認する。J・Iは完全一致、更新列ベクトルはrtol=0・atol=1e-4で比較し、出力変更後の全入力保持も確認する。
- 本文の処理フロー1〜6と目視チェック8項目を適用する。画像はCHW Tensor、スタックはKCHW、行列Aは(KHW,HW)。画素順はy*W+xとし、Eigenの格納順に依存するreshapeは使用せず明示的にコピーする。入力は変更しない。
- calcLipschitzの4要素tupleの先頭Lを取得し、全チャネルのJ・Iを実FISTAへ1回渡す。FISTAの4要素tupleの先頭を画像へ復元し、第2要素の次回回数をそのまま返す。追加されたt・yは使用しない。カーネル生成や追加クリッピングは行わない。
- ヘッダ上部に変更可能な`powerIterationTimes=100`と`fistaIterationMagnification=1.05`をまとめる。公開4引数に既定値は追加せず、初期200回への再設定も行わない。
- 入力チェックは既存C++方針で省略し、本文の前提条件を呼び出し側が保証する。計算不能時は実補助関数のstd::domain_errorを変更せず伝播する。
- 専用テストは`src/other/test/optimizeAIFImageTest.cpp`。個別1〜4は本文の横長・縦長・2×2・値域境界、5は実calcLipschitzのL=4、6は実FISTAの平均画像・次回210、7は全要素256の既知カーネルと本文の固定解。統合1は基本入力を今回3回で実行し次回3回、統合2は実makeGaussianFullKernelの非ゼロ行列を入力する。型・shape・有限性・値域・入力保持、rtol=0・atol=1e-4で固定値と比較する。
- ユーザー指定の順序確認用表示は`src/convertC++/test.cpp`へ配置する。AIF画像は`(2,2,3)`でチャネル0が行優先21〜26、チャネル1が31〜36。スタックは`(2,2,2,3)`で画像0のチャネル0が1〜6・1が11〜16、画像1は各値に100を加える。Jの各チャネルは画像0の6要素→画像1の6要素、Iの各チャネルはy*W+x順となる。カーネルは6×6単位行列を2枚分縦に並べた12×6行列、iterationTimes=100とする。実関数へ入力し、focalStack.imgから取得したK=2・C=2・H=2・W=3と5戻り値を表示する。更新画像はチャネル別2×3、J・I・更新後列ベクトルはチャネル別に横並び表示する。期待更新画像はチャネル0が行優先51〜56、チャネル1が61〜66、次回回数105。J・Iの順序と更新列ベクトルから画像への復元対応を比較する。
- 異常系はゼロカーネル、Gramオーバーフロー、ノルムオーバーフローの例外型とメッセージ伝播を確認する。Python固有の入力異常・sys.settrace観測は対象外。1回の呼び出し順と各チャネルの形状はソース目視で確認する。
- alternatingMinimizationからの実接続と既知最終画像はalternatingMinimizationTest.cppで確認する。周回間の反復回数引き継ぎはソース目視で確認し、内部状態の自動観測とは区別する。未検証: 任意画像での収束・実写精度。

## 実装段階

今回用反復回数の入力と次回用反復回数の返却を追加した。新しい4引数・2戻り値に従って親とFISTA()を接続する。

主関数の入力検証と処理フロー1〜6を実装する。calcLipschitz()はLを実計算する。FISTA()はチャネル軸付き3次元入力へ対応し、全チャネルをまとめて1回呼び出す。calcFISTAUpdate()も実際の勾配・近接演算を実装済みで、小規模な既知出力と接続を確認する。任意の画像での精度・収束は未検証である。

## 使用外部ライブラリ・モジュール

- NumPy: 画像、カーネル行列および内部行列の表現に使用する。
  - 呼び出し方: `import numpy as np`
- カーネルは0を含む全要素を通常のNumPy配列で保持する

## 使用独自クラス

- クラス名: `FocalStack`
- 仕様書: [FocalStack.md](FocalStack.md)
- 用途: 焦点スタック画像、連結済み行列`allImg`、撮影時の光学パラメータを保持する。

## 引数

|引数名|型|shape|要素の型|説明|
|---|---|---|---|---|
|gaussianFullKernel|np.ndarray|(K * H * W, H * W)|float|makeGaussianFullKernel()で生成した、各画像・各画素のボケカーネルをまとめた行列|
|focalStack|FocalStack|-|-|K枚の画像と撮影時の光学パラメータを保持する焦点スタック|
|AIFImage|np.ndarray|(C, H, W)|float|更新前のAIF画像|
|iterationTimes|int|-|-|今回FISTA()で実行する反復回数。交互最適化側が保持する|

Kは焦点スタックの画像枚数、Cはチャネル数、H・Wは画像の高さ・幅とする。公開入出力の画像は`(C, H, W)`、焦点スタック画像は`(K, C, H, W)`を維持する。

引数順はgaussianFullKernel・focalStack・AIFImage・iterationTimesとする。カーネル行列の各行は各画像の出力画素、各列は参照するAIF画素に対応する。詳細は[makeGaussianFullKernel.md](makeGaussianFullKernel.md)に従い、カーネルを再生成しない。floatの精度は固定しない。

## ハイパーパラメータ

記述箇所: depthFromDefocus.pyのモジュール定数。反復回数iterationTimesは公開引数で受け取る。初期値だけ交互最適化側で定数から設定する。

|パラメータ名|型|デフォルト値|説明|
|---|---|---|---|
|べき乗法の反復回数|int|100|`POWER_ITERATION_TIMES`。リプシッツ定数の近似に使用する|
|FISTAの初期反復回数|int|200|`FISTA_INITIAL_ITERATION_TIMES`。旧記述の初期反復回数T0に対応する|
|FISTAの反復回数増加倍率|float|1.05|`FISTA_ITERATION_MAGNIFICATION`。旧記述の倍率alphaに対応する|

FISTA()へ今回のiterationTimesと倍率定数を渡す。FISTA()は今回の回数だけ更新し、倍率を1度適用して切り捨てたnextIterationTimesを返す。本関数はこの回数をそのまま呼び出し元へ返す。毎回200へ初期化せず、増加後の回数による追加実行も行わない。

## 戻り値

|戻り値名|型|shape|要素の型|説明|
|---|---|---|---|---|
|AIFImage|np.ndarray|(C, H, W)|float|更新後のAIF画像|
|nextIterationTimes|int|-|-|次の交互最適化の周回でFISTA()へ渡す回数|

戻り値は`AIFImage, nextIterationTimes`の順の2つ。カーネル行列・焦点スタック内部行列は返さない。

カーネルは数学的には疎行列だが、保存形式は通常の`np.ndarray`とする。親関数では更新画像を`(C, HW)`へ変形し、チャネルごとに`blurStack[c] = gaussianFullKernel @ I[c]`でボケ画像を生成する。

## 処理フロー

1. `focalStack.img.shape`からK、C、H、Wを取得する。
2. 引数の`gaussianFullKernel`を内部行列Aとして使用する。
3. `J = focalStack.allImg.reshape(C, K * H * W, 1)`を取得し、`I = AIFImage.reshape(C, H * W, 1)`としてチャネル軸付き列ベクトルへ変形する。
4. `calcLipschitz(A, POWER_ITERATION_TIMES)`を呼び出し、float型のリプシッツ定数Lを取得する。
5. `updatedI, nextIterationTimes = FISTA(J, I, A, L, iterationTimes, FISTA_ITERATION_MAGNIFICATION)`を1回呼び出す。FISTA()内部でチャネルを1つずつ計算し、全チャネルの更新結果(C, HW, 1)と次回用回数1つを受け取る。
6. `updatedAIFImage = updatedI.reshape(C, H, W)`として画像形式へ復元し、`updatedAIFImage, nextIterationTimes`の順で返す。回数への追加の倍率適用と画像への追加のクリッピングは行わない。

内部配列はIが(C, HW, 1)、Jが(C, KHW, 1)、Aが(KHW, HW)である。FISTA内部ではI[c] (HW, 1)・J[c] (KHW, 1)としてチャネルごとに処理する。公開画像は(C, H, W)、focalStack.allImg自体は(C, KHW)を維持し、shapeを直接書き換えない。

## 使用関数の呼び出し

### calcLipschitz()

カーネル行列を使用し、FISTAのステップサイズに必要なリプシッツ定数を求める。

記述ファイル名: `depthFromDefocus.py`
専用仕様書: [calcLipschitz.md](calcLipschitz.md)。正式な計算式と詳細な検証条件は同仕様書へ分離する。

`calcLipschitz(gaussianFullKernel, powerIterationTimes)`はfloat型のLを返す。ゼロ行列や非有限の途中計算は日本語のValueErrorとし、呼び出し元へそのまま伝播する。

#### 入力

|入力項目|型|shape|要素の型|説明|
|---|---|---|---|---|
|カーネル行列|np.ndarray|(KHW, HW)|float|gaussianFullKernel|
|べき乗法の反復回数|int|-|-|既存記述のpowerIterationTimes|

#### 出力

|戻り値名|型|shape|要素の型|説明|
|---|---|---|---|---|
|L|float|-|-|FISTA()へ渡すリプシッツ定数|

```python
L = calcLipschitz(A, POWER_ITERATION_TIMES)
```

### FISTA()

カーネル行列、現在のAIF画像、入力焦点スタックを使用してAIF画像を更新する。

記述ファイル名: `depthFromDefocus.py`
専用仕様書: [FISTA.md](FISTA.md)。反復・更新式と次回用回数の計算は同仕様書に従う。

`FISTA(J, I, A, L, iterationTimes, iterationMagnification)`として、更新行列と次回用回数の2つを返す。実装済みのcalcFISTAUpdate()を使用し、詳細はFISTA.mdに従う。

#### 入力

|入力項目|型|shape|要素の型|説明|
|---|---|---|---|---|
|焦点スタック列ベクトルJ|np.ndarray|(C, KHW, 1)|float|focalStack.allImgへ末尾軸を追加したもの|
|AIF列ベクトルI|np.ndarray|(C, HW, 1)|float|更新前の全チャネルの画像を列ベクトル化したもの|
|カーネル行列A|np.ndarray|(KHW, HW)|float|gaussianFullKernel|
|リプシッツ定数L|float|-|-|calcLipschitz()で取得した値|
|今回の反復回数|int|-|-|iterationTimes。初回は200、以後は前回返却回数|
|反復回数増加倍率|float|-|-|既定1.05。今回の回数に1度だけ掛け、次回用回数を求める|

引数順はJ・I・A・L・今回の反復回数・反復回数増加倍率とする。

#### 出力

|出力項目|型|shape|要素の型|説明|
|---|---|---|---|---|
|更新後の列ベクトルI|np.ndarray|(C, HW, 1)|float|今回の反復後の全チャネルの列ベクトル|
|nextIterationTimes|int|-|-|倍率適用後の次回用回数|

FISTA()を全チャネルをまとめて1回呼び出す。チャネルごとの数値計算と次回用回数の1度だけの算出はFISTA()へ委ねる。

```python
J = focalStack.allImg.reshape(C, K * H * W, 1)
I = AIFImage.reshape(C, H * W, 1)
updatedI, nextIterationTimes = FISTA(
    J, I, A, L, iterationTimes, FISTA_ITERATION_MAGNIFICATION,
)
updatedAIFImage = updatedI.reshape(C, H, W)
```

## 呼び出し元での使用例

`alternatingMinimization()`から次のように呼び出す。

```python
gaussianFullKernel = makeGaussianFullKernel(depthMap, focalStack)
AIFImage, iterationTimes = optimizeAIFImage(
    gaussianFullKernel, focalStack, AIFImage, iterationTimes
)
```

## 前提条件・例外

- 入力画像・カーネルのshapeは上記の引数・戻り値と一致する。深度マップは本関数へ入力しない。
- 焦点スタックは`FocalStack`であり、画像と光学パラメータの条件は`FocalStack.md`を参照する。
- 入力検証は主に型とshapeを確認する。以下の値域・有限性の条件も検証する。型違反・NoneはTypeError、shape・数値条件違反はValueErrorを日本語メッセージ付きで送出する。個別のメッセージは実装時に整理する。
- gaussianFullKernelはfloat要素のnp.ndarray、shape (K * H * W, H * W)、全要素が有限かつ非負とする。
- 全要素0のカーネルや、Lの計算途中に非有限値・ゼロノルムが発生する場合はcalcLipschitz()がValueErrorを送出する。主関数は例外を置換せず伝播する。
- iterationTimesは1以上のintとし、None・型違反・bool・0以下はFISTA()の日本語例外をそのまま伝播する。
- AIFImageはfloat要素のnp.ndarray、shape (C, H, W)、全要素が有限かつ0以上255以下とする。
- focalStackはFocalStackとし、imgはfloat要素のnp.ndarray、shape (K, C, H, W)、各軸1以上とする。allImgはfloat要素のnp.ndarray、shape (C, K * H * W)とする。両画像配列は全要素が有限かつ0以上255以下であることを確認する。
- K・C・H・WをfocalStack.imgから取得し、AIFImage・gaussianFullKernel・focalStack.allImgのshapeとの対応を検証する。
- 入力内容の変更は許容する。入力画像・カーネル行列・FocalStackの属性値について、実行前後の値の完全一致は要求しない。ただし入力オブジェクトの型、属性の宣言型、配列の規定shapeを変化させてはならない。浮動小数点の精度は固定せず、要素がfloatであることを条件とする。
- Iを(C, HW, 1)へ変形する内部処理は許容するが、呼び出し元が渡したAIFImage自体のshapeは(C, H, W)を保つ。
- 入力の宣言型とshapeは引数表に従う。更新画像の値域は最適化の制約・正則化で扱い、optimizeAIFImage()では追加のクリッピングを行わない。
- 未実装の補助関数は入出力契約だけの仮置きとし、詳細な入力検証や最適化アルゴリズムは補助関数が別途指定されたときに実装する。
- 光学属性は使用クラスで定めた宣言型・正値・合焦距離の要素数を確認する。カーネル生成とは異なり、本関数は光学計算を行わず、focusDistanceとfocalLengthの新たな大小条件は追加しない。

### 日本語例外メッセージ

配列名はgaussianFullKernel、AIFImage、focalStack.img、focalStack.allImgを指す。期待shapeはそれぞれ(KHW, HW)、(C, H, W)、(K, C, H, W)、(C, KHW)とする。

|条件|例外|メッセージ|
|---|---|---|
|focalStackがNone|TypeError|focalStackにNoneは指定できません|
|focalStackの型違反|TypeError|focalStackはFocalStack型である必要があります|
|配列がNone|TypeError|配列名にNoneは指定できません|
|配列の型違反|TypeError|配列名はnp.ndarray型である必要があります|
|配列の要素型違反|TypeError|配列名の要素は浮動小数点型である必要があります|
|配列の次元違反|ValueError|配列名は期待shapeの形状である必要があります|
|配列の空軸|ValueError|配列名の各軸は1以上である必要があります|
|配列に非有限値|ValueError|配列名の要素は有限値である必要があります|
|配列に負値|ValueError|配列名の値は0以上である必要があります|
|画像配列の255超過|ValueError|配列名の値は255以下である必要があります|
|AIFImageの画像サイズ不一致|ValueError|AIFImageのshapeはfocalStack.imgの(C, H, W)と一致する必要があります|
|カーネルの行・列数不一致|ValueError|gaussianFullKernelは画像サイズに対応する(KHW, HW)の形状である必要があります|
|allImgの行・列数不一致|ValueError|focalStack.allImgは画像サイズに対応する(C, KHW)の形状である必要があります|

光学スカラーの型・正値違反は「focalStack.属性名はfloat型である必要があります」「focalStack.属性名は0より大きい必要があります」とする。focusDistanceの配列型・要素型は上表に従い、shape違反は「focalStack.focusDistanceは画像枚数Kに一致する(K,)の形状である必要があります」、正値違反は「focalStack.focusDistanceの要素は0より大きい必要があります」とする。

## テスト方法

### 配置・共通規則

- 本関数の専用テストは`src/other/test/optimizeAIFImageTest.py`へ配置する。本実装時に作成し、実関数へ入力を直接渡す。
- テスト用モック・仮置きの差し替えは行わない。
- 各ケースの概要・入力・実行コード・期待条件・期待出力・実際の出力・比較結果・合否を日本語で表示する。
- 単純な既知計算に使用する行列は行数・列数ともに4以下とする。数値比較は共通規則の`rtol=0.0`、`atol=1e-4`を使用する。

### 実計算による既知出力と接続確認

- 主関数へ生成済みカーネル行列・focalStack・AIFImage・iterationTimesを直接入力する。2枚分の単位行列では画像`[[[3,4]],[[5,6]]]`と次回210を期待する。1枚分の単位行列では入力焦点画像が既知解となる。カーネル行列の生成テストはmakeGaussianFullKernel()へ分離する。
- calcLipschitz()は実計算の既知値を検証する。単位カーネルなどの特定の既知解の合格を、実画像全般の精度保証とはみなさない。
- 個別1〜4は横長・縦長・2×2画像、複数画像・チャネル、全画像配列の0・255を非ゼロカーネルで確認する。基本入力はK=2・C=2・H=1・W=2、焦点スタック画像値1〜8、AIF画像値9〜12である。カーネルは単位行列を画像枚数分縦に並べる。
- 個別5・6は実装モジュール内の関数をそのままimportし、実計算のL≈4とFISTA()の平均画像・次回用回数210を確認する。個別6の旧仮置き用L=1は、データ項に対応したL=4へ変更する。個別7は全要素256のカーネルと初期画像0を入力し、対称な既知解`[[[7/1024,7/1024]],[[11/1024,11/1024]]]`を期待する。画像用255上限をカーネルへ誤適用しないことも確認する。ゼロカーネルは異常系で計算不能例外の伝播を確認する。
- 統合1はsys.settrace()で実際の補助関数の引数を読み取り専用で観測する。calcLipschitz()を1回、FISTA()を1回の順に呼び出し、Aが入力配列そのものであることを確認する。I=`[[[9],[10]],[[11],[12]]]`・J=`[[[1],[2],[5],[6]],[[3],[4],[7],[8]]]`、L≈4、反復条件100・200・1.05を確認する。次回210回を返す。トレース設定はfinallyで復元する。統合2は実際のmakeGaussianFullKernel()で作った非ゼロ行列を入力する。
- 旧FISTA()の次元不一致は3次元対応時に解消済み。calcFISTAUpdate()の本実装後も専用テスト89件を最初から実行し、実際の勾配更新で正常な返却・画像復元・次回回数の接続を確認する。

### 検証範囲と残作業

- calcLipschitz()の既知値・反復・例外条件はcalcLipschitzTest.pyで検証する。Lは有限回のべき乗法による近似値であり、厳密な最大固有値の保証とは区別する。
- 今回用の回数だけの実行と次回用回数の算出はFISTATest.pyで検証する。実勾配・近接演算・入力保持はcalcFISTAUpdateTest.pyで確認する。
- 任意の画像での精度・収束は未検証であり、合格数へ含めない。仮置き限定のゼロ解という期待値は使用しない。

### 本実装後の正常系・統合テスト

- 戻り値が画像(C, H, W)・次回用回数intの順の2つであることを確認する。
- チャネル軸付きの列ベクトルJ・IをFISTA()へ1回渡し、返却値を(C, H, W)へ復元することを確認する。チャネルの並びと値が混在せず、次回用回数への倍率適用がチャネル数によらず1度だけであることを確認する。
- 最適化は不変条件で確認し、既知計算は各補助関数の専用テストで検証する。
- 入力画像の0以上255以下・有限性、カーネルの非負・有限性、および各配列のshape対応を確認する。更新画像の値域は最適化側の責務として検証し、本関数へ追加のクリッピングは要求しない。
- 実行前後で入力オブジェクト・属性の宣言型と各配列のshapeが保たれることを確認する。入力内容の一致や特定の浮動小数点精度との一致は要求しない。

### 異常系テスト

- None、不適切型の代表1種、shape・値域・要素数などの条件違反を共通規則に従って検証する。
- 画像の負値・255超過・NaN・正負の無限大、カーネルの負値・NaN・正負の無限大を、それぞれ他の入力を正常にして検証する。画像値0・255とカーネル値0は正常系として確認する。
- 各配列の要素型・次元・空軸、AIFImageのC・H・W、カーネルの行数・列数、allImgの行数・列数の不一致を個別に検証する。

### 処理フロー目視チェックリスト

- [ ] 焦点スタックの画像サイズを取得し、入力されたカーネル行列をAとして使用している。
- [ ] 連結済みのallImgをJへ取得し、AIF画像を内部行列Iへ変形している。
- [ ] 入力されたカーネル行列をcalcLipschitz()へ渡している。
- [ ] FISTA()を使用して画像を更新している。
- [ ] 引数の今回の反復回数をFISTA()へ渡し、返却された次回用回数へ重複して倍率を掛けていない。
- [ ] J・Iへ末尾軸を追加してFISTA()へ1回渡し、全チャネルの返却結果を画像形式へ復元している。
- [ ] チャネルごとの数値処理をFISTA()へ委ね、次回用回数を本関数内で増やしていない。
- [ ] 更新画像と次回用回数をこの順で返し、カーネル生成処理を呼び出していない。

## 未確定事項・旧記述との不整合

- 下部の旧makeGaussianBlurKernel()の巨大行列生成の記述は本関数の処理対象から外す。現在はmakeGaussianFullKernel()が(KHW, HW)の行列を生成し、本関数へ渡す契約である。
- 旧calcLipschitz()の反復式との相違は専用仕様で解消した。正式な手順はcalcLipschitz.mdのA.T @ Aのべき乗法とL=2*最大固有値近似を使用し、末尾の旧参考内容を優先しない。
- 目的関数・正則化の詳細と画像値域の制約はFISTA()の責務とする。optimizeAIFImage()へ追加のクリッピングは実装しない。補助関数の詳細なアルゴリズムは別途仕様化する。
- 主関数の入力検証条件と、入力内容の変更を許容し型・shapeを維持する契約は確定済み。個別の日本語例外メッセージと具体的なテスト入力は、確定した条件に基づいて実装時に整理する。最適化の数値的な不変条件はFISTA()の専用仕様へ分離する。

## 参照先

- [alternatingMinimization.md](alternatingMinimization.md): 公開呼び出しと戻り値の使用方法。
- [makeGaussianFullKernel.md](makeGaussianFullKernel.md): 入力カーネル行列の生成仕様。
- [FocalStack.md](FocalStack.md): FocalStack。
- [functionTree.md](functionTree.md): 全体の関数構成。

## 参考内容（旧記述）

以下は既存ファイルの補助関数の詳細・入力メモ・理論を保存したものであり、確定済みの公開入出力に優先しない。数式や未確定事項を独断で修正しないため残している。補助関数の詳細仕様の分離・確定は次の作業で行う。

### makeGaussianBlurKernel関数
推定した深度マップから焦点スタックの各画像に対応する巨大な疎行列 `A` を計算する。<br>
`A` とはAIF画像にかける各ガウスぼかしカーネルで、対応する焦点スタックの画像のぼかしカーネルをまとめた配列である。1チャネルについて $J_{k,c} \in \R^{mn}, I_c \in \R^{mn}$ のようにベクトルとするとき、$A_k \in \R^{mn \times mn}$ の巨大な行列であり、焦点スタックの1画像の1画素に対応するぼかしカーネルは`A`の1行分となる。全チャネルは`(C, mn)`のチャネル優先行列として保持し、$J_k=IA_k^T$でぼかし画像を生成する。ぼかしカーネルのサイズよりも外側の部分は全て0であるため`A`は疎行列となる

#### 入力・出力
（*は関数の出力を示す）
- 深度マップ `depthMap`
    - 画像サイズ `[W, H]` と等しいサイズ
- 焦点スタック `J`
    - 撮影時のカメラのパラメータ `J[].params`
- 最大カーネルサイズ `maxKernelSize`
- ガウスぼかしカーネル* `A`
    - 焦点スタックの各画像のガウスぼかしカーネルを配列に収めた $K$ 個の巨大な疎行列の配列
        - $A \in \R^{K \times W \times H}$

#### 処理フロー
- カーネルの半径を計算 `r = maxKernelSize/2`
- 焦点スタックの画像ごとにループ `J[i]`
    - 各画素ごとにループ `[x,y]`
        - ボケ半径を計算する `blurRadius = calcBlurRadius(depthMap[y][x], J[i].params)`
        - ガウスぼかしカーネルを計算 `blurKernel = GaussianPSF(depthMap[y][x])`
        - ガウスぼかしカーネルを正規化 `blurKernel = blurKernel/sum(blurKernel)`
        - 0で初期化した巨大な行ベクトル `ARow` $(\R^{width\cdot height})$ を作成
        - `rx, ry` で $[-r,r]$ の範囲で2重ループ
            - `ARow[(y+ry)*W+(x+rx)] = blurKernel[ry][rx]` と更新する
        - `A` の新たな行として追加
- 全ループ終了後、`A` を返す

### calcLipschitz関数
FISTAのステップサイズを求めるためのリプシッツ定数を求める関数。<br>
リプシッツ定数にはガウスぼかしカーネルの行列 `A` の最大固有値が式に含まれる。そのため、まずはべき乗法を用いて、全要素を1としたベクトルを正規化した `v` を `A` の最大固有値に対応する固有ベクトルに近似していく。そして、近似したベクトルを用いて、レイリー商から最大固有値を求める。<br>
最後に、求めた固有値を用いて、リプシッツ定数を求めていく。<br>

#### 入力・出力
（*は関数の出力を示す）
- ガウスぼかしカーネル行列 `A`
- べき乗法の反復回数 `powerIterationTimes`
- リプシッツ定数 `L`*

#### 処理フロー
- 画素数を取得する（行列 `A` の１行のサイズ $mn$ ）
- 近似を行うベクトルを初期化する
    - 全ての要素を1とする $\R^{mn}$ のベクトル `v` を定義する
    - ベクトル `v` を正規化 `v = v / sum(v)`
- `powerIterationTimes` 回 `A` を適応する `v = A @ v`
- レイリー商に基づいて最大固有値を求める `maxEigenvalue = v.T @ A.T @ A @ v`

### 入力
- 焦点スタック $J_k$
    - 異なる焦点距離で撮影した各画像
        - 撮影した画像の枚数を $K$ とする
    - 画像サイズを $m\times n$ とすると、各画像は $C \times m \times n$ のチャネル優先配列
- 撮影時のカメラのパラメータ
    - 焦点距離 $f$
    - 開口径 $D$
    - 物体側の合焦距離 $Z_f$
- 初期AIF画像 $I_{init}$
    - 全ての画素でピントが合っている (AIF) 画像の初期値
    - 画像サイズを $m \times n$ とすると、$C \times m \times n$ のチャネル優先配列
- 想定される深度範囲 $near, far$
- グリッドサーチでのパラメータ
    - 深度サンプリング数 $n$
- 黄金分割探索でのパラメータ
    - 最大反復回数
    - 許容誤差
- FISTAのパラメータ
    - 初期反復回数 $ T_0 $
    - 反復回数増加倍率 $\alpha$



### 理論
- 深度マップが固定された時
- べき乗法により $A$ の最大固有値を近似する
    - $v^{(k)}=A^TAv^{(k−1)} $
    - $λ_{max}≈\frac{(v^{(k)})^Tv^{(k)}}{(v^{(k)})^Tv^{(k−1)}}$
- $ y_1 = x_0 = I_{init}, t_1 = 1$ として初期化
- 以下の操作を繰り返す $(k\ge 1)$
    - $x_k = p_L(y_k)$ を計算
        - $p_L(y) = \text{argmin}_x \left\{ g(x) + \frac{L}{2} \left\| x - \left( y - \frac{1}{L} \nabla f(y) \right) \right\|^2 \right\}$
            - $f(y) = ||yA^T-J||^2$
            - $g(x) = |x|_1$
    - $t_{k+1}=\frac{1+\sqrt{1+4t_k^2}}{2}$ により加速係数を計算
    - $y_{k+1}​=x_k​+\left( \frac{t_k​−1}{t_{k+1}​}​\right)(x_k​−x_{k−1}​)$ により次の補助点を計算
    - 反復回数は $\alpha^i T_0 $ 回行う
        - $i$ は交互最小化を周回した回数
