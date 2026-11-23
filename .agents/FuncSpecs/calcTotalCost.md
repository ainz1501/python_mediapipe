# calcTotalCost 関数

データコストと指定されたラベルマップから、データ項と平滑化項を合計した総コストを計算する。`determineLabelsByAlphaExpansion()`における初期ラベルと仮置きラベルの評価に共通して使用し、ラベルの変更や採否判定は行わない。

配置ファイル名: `depthFromDefocus.py`
使用言語: Python

## C++版（2026-11-24更新）

- 宣言: `src/convertC++/include/depthFromDefocus.hpp`
- 実装: `src/convertC++/modules/depthFromDefocus.cpp`
- dataCost: `const Eigen::Tensor<double, 3>&`、shape `(K,H,W)`。各次元は1以上、要素は有限値。負のコストも許容する。
- labelMap: `const Eigen::MatrixXi&`、shape `(H,W)`。整数の各要素は0以上K未満。
- smoothnessWeight: `double`、0以上の有限値。既定値は設定せず、渡された値を使用する。
- 戻り値: `std::tuple<double, double, double>`。totalCost、dataTerm、smoothnessTermの順で返す。各値は平均ではなく総和で、smoothnessTermは重みを掛ける前のラベル差の総和とする。入力は変更しない。
- ユーザー指定のC++方針に従い入力チェックを省略する。前提条件は呼び出し側が保証し、不正入力の例外は保証しない。

```cpp
std::tuple<double, double, double> calcTotalCost(
    const Eigen::Tensor<double, 3>& dataCost,
    const Eigen::MatrixXi& labelMap,
    double smoothnessWeight);
auto [totalCost, dataTerm, smoothnessTerm] =
    calcTotalCost(dataCost, labelMap, smoothnessWeight);
```

### C++版の処理フロー・目視チェック

本文の処理フロー1〜8と目視6項目を適用する。処理フロー1ではshape `(K,H,W)`から実処理で使うHとWを取り出す。Kとラベルの整合性は呼び出し側が保証する。隣接画素組は`std::vector<std::array<Eigen::Index,4>>`で保持する。

処理フロー6のラベル差は符号付き64ビット整数へ変換してから計算し、絶対値をdoubleの平滑化項へ加算する。処理フロー8は「totalCost、dataTerm、重みを掛ける前のsmoothnessTermの順で返す」とし、3つのdoubleをtupleに格納する。目視チェックの最終項目でもこの返却順を確認する。それ以外の数式・隣接方向・呼び出し順は本文と同じ。Python版の公開インターフェースは変更しない。

### C++版のテスト

- 配置: `src/other/test/calcTotalCostTest.cpp`。main()関数から全ケースを一括実行し、実関数へ直接入力する。既存のtest.cppは変更しない。
- 個別テスト1〜5: 本文の共通データコストと表の5ケースを使用し、期待値10.0・6.08・10.16・6.0・7.0と比較する。
- 個別テスト6: 本文の1画素入力とラベル1、重み0.04で1.0となることを確認する。
- 個別テスト7: `(K,H,W)=(2,1,2)`、データ`[[[1,2]],[[4,3]]]`、ラベル`[[0,1]]`、重み0.5で4.5。右隣だけを1回加算する。
- 個別テスト8: `(2,2,1)`、データ`[[[1],[2]],[[4],[3]]]`、ラベル`[[0],[1]]`、重み0.5で4.5。下隣だけを1回加算する。
- 個別テスト9: `(3,1,2)`、データ`[[[-3,-4]],[[-5,-6]],[[-7,-8]]]`、ラベル`[[0,2]]`、重み0.5で-10.0。負のデータコストと絶対ラベル差2を検証する。
- 各ケースで3つの返却値の型double、返却順、各値の既知出力、入力保持を確認する。数値比較は相対誤差0、絶対誤差1e-4以下とし、比較前に丸めない。
- 個別テスト1〜5のdataTermの期待値は10・6・10・6・6、smoothnessTermは0・2・4・2・2。個別テスト6〜9のdataTermは1・4・4・-11、smoothnessTermは0・1・1・2。特に重み0でもsmoothnessTerm=2が返ることを確認し、重み付け前の値であることを検証する。
- C++版のラベル型は符号付き整数に固定し、Python版固有の符号なし配列のケースや、入力チェック省略に対応する異常系は適用しない。
- 親関数からの統合は、`src/other/test/determineLabelsByAlphaExpansionTest.cpp`の統合テスト1で本文の2×2既知入力を使用し、初期コスト10から6.08となるラベルの採用を確認する。

## 使用外部ライブラリ・モジュール

- NumPy: データコストとラベルマップの配列表現に使用する。
  - 呼び出し方: `import numpy as np`

## 引数

|引数名|型|shape|要素の型|説明|
|---|---|---|---|---|
|dataCost|np.ndarray|(K, H, W)|float|各ラベル、各画素のデータコスト|
|labelMap|np.ndarray|(H, W)|int|評価するラベルマップ。各要素は0以上K - 1以下|
|smoothnessWeight|float|-|-|0以上の有限値である平滑化項の重み。呼び出し元から受け取り、0.04に固定しない|

## 戻り値

|戻り値名|型|shape|要素の型|説明|
|---|---|---|---|---|
|totalCost|float|-|-|指定ラベルマップのデータ項と重み付き平滑化項の総和。平均値ではない|

## 計算式

ラベルマップをL、重みをlambdaとする。

```text
dataTerm = sum(dataCost[L[y, x], y, x])
smoothnessTerm = sum(abs(L[y, x] - L[y, x + 1]))  # 右隣が画像内の場合のみ
               + sum(abs(L[y, x] - L[y + 1, x]))  # 下隣が画像内の場合のみ
totalCost = dataTerm + smoothnessWeight * smoothnessTerm
```

各総和は全画素を対象とし、各隣接画素組は1回だけ数える。左隣・上隣・対角画素は追加しない。範囲外の画素とのラベル差も加算しない。

## 処理フロー

1. `dataCost`のshapeからK、H、Wを取得する。
2. 各画素から画像範囲内にある右隣と下隣への隣接画素組だけを取り出し、隣接画素組リストを作成する。
3. データ項`dataTerm`と平滑化項`smoothnessTerm`を0で初期化する。
4. 各画素座標`(y, x)`をfor文で取り出す。
5. `labelMap[y, x]`のラベルを取得し、`dataCost[labelMap[y, x], y, x]`を`dataTerm`へ加算する。
6. 隣接画素組リストをfor文で取り出し、各組のラベル差の絶対値を`smoothnessTerm`へ加算する。
7. `totalCost = dataTerm + smoothnessWeight * smoothnessTerm`を計算する。
8. `totalCost`をPythonの`float`型で返す。

## 前提条件・例外

- K、H、Wは全て1以上である。
- `dataCost`の要素は浮動小数点型かつ有限値とする。呼び出し元の既存仕様にない非負制限は追加しない。
- `labelMap`の要素は整数型とし、shapeは`dataCost.shape[1:]`と一致する。
- ラベル差は符号付き整数として計算し、符号なし整数配列でも減算による桁あふれを起こさないようにする。
- `labelMap`の全要素は0以上K - 1以下である。
- `smoothnessWeight`は`float`型で0以上の有限値とする。0は許容し、NaN・正の無限大・負の無限大は`ValueError`として拒否する。
- 入力配列は変更しない。ラベル採否や最適化は呼び出し元で行う。
- 型違反・None入力は`TypeError`、shape・値の条件違反は`ValueError`とし、`raise`で日本語メッセージを送出する。

|条件|例外型|メッセージ|
|---|---|---|
|dataCostがNone|TypeError|dataCostにNoneは指定できません|
|dataCostがnp.ndarray以外|TypeError|dataCostはnp.ndarray型である必要があります|
|dataCostの要素が浮動小数点型でない|TypeError|dataCostの要素は浮動小数点型である必要があります|
|dataCostが3次元でない|ValueError|dataCostは(K, H, W)の形状である必要があります|
|K、H、Wのいずれかが0|ValueError|K、H、Wは全て1以上である必要があります|
|dataCostに非有限値がある|ValueError|dataCostの要素は有限値である必要があります|
|labelMapがNone|TypeError|labelMapにNoneは指定できません|
|labelMapがnp.ndarray以外|TypeError|labelMapはnp.ndarray型である必要があります|
|labelMapの要素が整数型でない|TypeError|labelMapの要素は整数型である必要があります|
|labelMapが2次元でない|ValueError|labelMapは(H, W)の形状である必要があります|
|labelMapとdataCostの画像サイズが異なる|ValueError|labelMapのshapeはdataCostの(H, W)と一致する必要があります|
|labelMapの要素が範囲外|ValueError|ラベルは0以上K - 1以下である必要があります|
|smoothnessWeightがNone|TypeError|smoothnessWeightにNoneは指定できません|
|smoothnessWeightの型がfloat以外|TypeError|smoothnessWeightはfloat型である必要があります|
|smoothnessWeightが負|ValueError|smoothnessWeightは0以上である必要があります|
|smoothnessWeightがNaN・正負の無限大|ValueError|smoothnessWeightは有限値である必要があります|

重みの値を検証するときは、有限性を先に確認し、その後に負の値を確認する。負の無限大も有限値違反のメッセージを使用する。

## テスト方法

### 配置・比較

- `src/other/test/calcTotalCostTest.py`へ配置し、実関数へ入力を直接渡す。モックへ置き換えない。
- 共通規則に従い、各ケースの概要、入力、実行コード、期待条件、期待出力、実際の出力、比較結果と合否を日本語で表示する。
- 浮動小数点値は`rtol=0.0`、`atol=1e-4`で比較し、比較前に丸めない。

### 個別テスト

共通の既知入力を次のようにする。K、H、Wはいずれも2である。

```python
dataCost = np.array([
    [[1.0, 2.0], [3.0, 4.0]],
    [[4.0, 3.0], [2.0, 1.0]],
])
```

|概要|labelMap|smoothnessWeight|期待データ項|期待ラベル差総和|期待出力|
|---|---|---|---|---|---|
|初期ラベル0|`[[0, 0], [0, 0]]`|0.04|10.0|0|10.0|
|仮置き後のラベル|`[[0, 0], [1, 1]]`|0.04|6.0|2|6.08|
|右・下の4辺を1回ずつ評価|`[[0, 1], [1, 0]]`|0.04|10.0|4|10.16|
|重み0|`[[0, 0], [1, 1]]`|0.0|6.0|2|6.0|
|渡された重みを使用|`[[0, 0], [1, 1]]`|0.5|6.0|2|7.0|

- 戻り値の型はPythonの`float`であることを確認する。入力配列が変更されないことも確認する。
- 符号なし整数型の`labelMap`でも、上表の期待出力と一致することを確認する。
- `dataCost = np.array([[[2.0]], [[1.0]]])`、`labelMap = np.array([[1]])`、重み0.04では出力1.0となり、隣接項を加算しないことを確認する。
- 行列の行数・列数は4以下とする。1行・1列のケースでも右隣または下隣だけを加算することを確認する。

### 統合テスト

- 親関数の本実装後、上記の共通`dataCost`と重み0.04を`determineLabelsByAlphaExpansion()`へ直接渡す。初期総コスト10.0に対し、仮置きラベル`[[0, 0], [1, 1]]`の総コスト6.08が小さいため、最終ラベルが`[[0, 0], [1, 1]]`となることを確認する。
- 親関数が仮置きの間は未実行として扱い、本関数の個別テスト合格を親の処理全体の合格とみなさない。

### 異常系テスト

- 各引数のNoneと代表的な不適切型1種を確認する。
- dataCostの整数型要素、不正次元、K・H・Wがそれぞれ0のケース、NaN・正負の無限大を個別に確認する。
- labelMapの浮動小数点型要素、不正次元、H・Wの不一致、負のラベル、K以上のラベルを個別に確認する。
- 負の重みを確認する。各ケースで不正にする条件は1つだけとし、上表の例外型とメッセージを比較する。
- 重みがNaN・正の無限大・負の無限大のケースを個別に作成し、全て`ValueError: smoothnessWeightは有限値である必要があります`となることを確認する。

### 処理フロー目視チェックリスト

- [ ] 画像サイズを取得した後に隣接画素組リストを作成している。
- [ ] 範囲内の右隣と下隣だけをリストへ含めている。
- [ ] データ項と平滑化項を初期化した後に、それぞれの加算を行っている。
- [ ] 各画素のラベルに対応するデータ項を参照している。
- [ ] 隣接画素組リストを走査し、ラベル差の絶対値を加算している。
- [ ] 渡された重みを平滑化項へ掛け、データ項と合計して返している。
