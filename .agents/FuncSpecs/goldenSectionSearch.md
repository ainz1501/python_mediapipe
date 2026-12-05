# goldenSectionSearch 関数

## 目的と責務

gridSearch()で取得した区間を黄金分割探索し、生成ボケ画像と焦点スタックの対象画素のMSEを用いて、さらに細かく最適化した1画素の深度を返す。MSEそのものや深度マップ全体は返さない。

仕様根拠: [optimizeDepthMap.md](optimizeDepthMap.md)の本文「使用関数の呼び出し / goldenSectionSearch()」。同文書の「参考内容」は旧記述・未確定の式を含むため、確定仕様と区別する。

関数名・仕様書名は、親仕様と既存コードに合わせて`goldenSectionSearch`へ統一する。

## 配置ファイル名

`depthFromDefocus.py`（`src/modules/`配下）

## 使用言語

Python

## C++版（2026-11-26）

- 宣言: `src/convertC++/include/depthFromDefocus.hpp`、実装: `src/convertC++/modules/depthFromDefocus.cpp`。
- `std::tuple<double,double,double,double,double,double,double,double,int> _goldenSectionSearch(double optNear, double optFar, const Eigen::Tensor<double,3>& AIFImage, const FocalStack& focalStack, Eigen::Index y, Eigen::Index x, int maxIteretionLim = DfDDefaults::goldenSectionMaxIteration, double comvergenceTolerance = DfDDefaults::goldenSectionTolerance);`
- 本文と同じ引数順・単位・前提条件で、深度、phi、更新後のZ1・Z2、最終評価点Z3・Z4、それぞれのMSEであるe3・e4をこの順で返し、末尾に完了した反復回数`iterationCount`（int、1以上maxIteretionLim以下）を追加する（先頭8要素はdouble）。同点はZ3。引数の綴りは既存Python版に合わせる。
- 入力チェックは継続中のC++変換方針で省略し、呼び出し側が条件を保証する。Python固有の型・None・異常系テストは適用しない。
- 本文の処理フロー1〜11と目視チェック8項目を適用する。sqrtはstd::sqrt、最小MSEはstd::min。ユーザー指定によりC++版フロー4では`Z3 = (Z2 + phi * Z1) / (1.0 + phi)`をそのまま使用する。フロー11と返却に関する目視項目は深度、phi、Z1、Z2、Z3、Z4、e3、e4、iterationCountの順で返すことを確認する。評価済みMSEを再利用せず、Z3→Z4の順に毎回実calcDepthMSEで評価する。入力画像・FocalStackを変更しない。Python版は変更しない。
- ヘッダ上部へ変更可能なinline変数goldenSectionMaxIteration=100、goldenSectionTolerance=0.01を追加する。許容誤差は深度幅ではなくMSEの閾値。カーネル設定は実calcDepthMSEの呼び出し先の既定値を使い、本関数内で指定しない。

### C++版のテスト

- 第9戻り値`iterationCount`のint型・既知値を全ケースで確認する。個別1〜5・7・9と統合1は1回、個別6・8・10は3回、統合2は100回。Pythonバインディングでも9要素tupleと末尾のint値1、型スタブとの一致を確認する。

- `src/other/test/goldenSectionSearchTest.cpp`で実関数と実補助関数を一括実行する。
- ユーザー指定の表示プログラムは`src/convertC++/test.cpp`へ配置する。用意済みのAIF画像`(2,3,3)`とFocalStack`(2,2,3,3)`、座標`y=1,x=1`、区間`optNear=2.0,optFar=4.0`、`maxIteretionLim=1,comvergenceTolerance=0.01`を実関数へ渡し、9戻り値だけを表示する。入力は保持し、深度の有限性・区間内と黄金比の既知値1.618033988749895、Z3=2.76393202250021、Z4=3.23606797749979を確認する。e3・e4は有限かつ非負で、比較結果が返却深度・更新後区間と対応することを確認する。カーネル設定は呼び出し先の既定値を使う。
- 個別1〜4: 本文の同じ画像2枚・2チャネル・2×2・画素サイズ1でMSE0。区間[1,2]の既定省略・明示は1.381966011250105、[4.9,5.1]は4.976393202250021、上限1・閾値0も1.381966011250105。
- 個別5: AIFを全画素+1として実MSE1とし、閾値1と等しい場合は初回Z3で停止する。
- 個別6: 同じ正のMSE1で上限3・閾値0とし、同点で左区間を3回更新した最終Z3=1.1458980337503155を返す。
- 個別7〜9: 本文の非自明なGaussian入力で右更新1回（3.618033988749895）・右更新3回（3.8541019662496847）・左更新1回（1.2145898033750315）を確認する。MSEが閾値0より正のまま反復上限で停止する。
- 個別10: 公開設定を上限3・閾値0へ変更し、MSE1の省略呼び出しが1.1458980337503155を返すことを確認し、設定を戻す。
- 統合1〜2: 実gridSearchの区間[0.1,0.2]を渡す。MSE0の同一画像では初回深度0.13819660112501053、MSE32の同点画像では既定100反復で下限0.1に近づくことを確認する。gridSearchからは6要素tupleの先頭2要素を取得する。
- 各ケースで戻り値double・有限・入力区間内・固定期待値との一致（rtol=0、atol=1e-4）、画像・FocalStack全プロパティ保持を検証する。実calcDepthMSEの専用テストも実行する。
- 追加出力phiも全ケースでdouble型・有限・固定期待値1.618033988749895との一致（rtol=0、atol=1e-4）を確認する。深度の既存期待値は維持する。
- C++では読み取り専用トレースのための公開APIや実装差し替えを追加しない。評価順と区間更新・カウント後の停止順は目視し、分岐・3回反復・停止条件の結果は既知の返却深度で確認する。
- C++版optimizeDepthMapへの深度マップ接続はoptimizeDepthMapTest.cppの6ケースで確認する。実画像の真の最適深度・推定精度は今回保証しない。

## 実装段階

主関数の入力検証と処理フロー1〜11を実装済み。calcDepthMSE()も実装し、実MSEによる同点・左右の選択・3回反復・反復上限単独での停止を確認する。実画像の真の最適深度と推定精度は未検証とする。

## 使用外部ライブラリ・モジュール

- NumPy: AIF画像・焦点スタック画像の配列に使用する。呼び出し方は`import numpy as np`。
- 黄金比は`np.sqrt(5.0)`を使用して計算する。精度を明示する型は使用しない。

## 使用独自クラス

- `FocalStack`: K枚の焦点スタック画像と撮影時の光学パラメータを保持する。
- 詳細は親仕様が参照する[myUniqueClass.md](myUniqueClass.md)に従う。本仕様では独自クラスを追加・変更しない。

## 引数

### 引数名・型・shape・要素の型・単位・値域・説明

引数は次の表の順で渡す。末尾の反復条件にはデフォルト値を設定する。

|引数名|型|shape|要素の型|単位|値域|説明|
|---|---|---|---|---|---|---|
|optNear|float|-|-|m|有限かつ0より大きく、optFar未満|gridSearch()から得た探索区間の下限|
|optFar|float|-|-|m|有限かつoptNearより大きい|gridSearch()から得た探索区間の上限|
|AIFImage|np.ndarray|(C, H, W)|float|画素値|全要素有限かつ0以上255以下|周辺画素を含む現在のAIF画像全体|
|focalStack|FocalStack|-|-|属性による|親仕様・クラス仕様の条件に従う|焦点スタックと光学パラメータ|
|y|int|-|-|pixel|0以上H未満|対象画素の行|
|x|int|-|-|pixel|0以上W未満|対象画素の列|
|maxIteretionLim|int|-|-|回|1以上|最大反復回数。デフォルト100|
|comvergenceTolerance|float|-|-|画素値の二乗|有限かつ0以上|対象画素のMSEに対する許容誤差。デフォルト0.01|

Kは画像枚数、Cはチャネル数、H・Wは高さ・幅。focalStack.imgはshape (K, C, H, W)とし、AIFImageとC・H・Wを一致させる。両画像の各軸は1以上、要素は浮動小数点の有限値で0以上255以下とする。画像全体とFocalStackを渡し、1画素の配列へ切り出して入力しない。

## ハイパーパラメータ

### パラメータ名・型・デフォルト値・単位・説明・定義箇所

|パラメータ名|型|デフォルト値|単位|説明・定義箇所|
|---|---|---|---|---|
|maxIteretionLim|int|100|回|末尾のデフォルト引数。親からはGOLDEN_SECTION_MAX_ITERATIONを渡す|
|comvergenceTolerance|float|0.01|画素値の二乗|末尾のデフォルト引数。親からはGOLDEN_SECTION_TOLERANCEを渡す。深度の区間幅ではなく対象画素のMSEに対する閾値|

定数の配置はdepthFromDefocus.py。引数の綴りは親仕様に合わせ、SamplingNum・near・far・maxKernelSizeを公開引数へ追加しない。calcDepthMSE()はmakeGaussianBlurKernel()の設定引数を省略し、呼び出し先のハイパーパラメータ定数に基づくデフォルト値を使用する。

## 戻り値

### 戻り値名・型・shape・要素の型・単位・値域・説明

|戻り値名|型|shape|要素の型|単位|値域|説明|
|---|---|---|---|---|---|---|
|depth|float|-|-|m|有限かつoptNear以上optFar以下|最終反復のZ3・Z4のうちMSEが小さい方の深度。同点はZ3|

戻り値は深度1つ。親はdepthMap[y, x]へ格納する。終了理由によらず、最終反復のe4がe3より小さければZ4、それ以外はZ3をPython floatとして返す。全反復での最良点や区間中央を選ぶ処理は追加しない。

## 処理フロー

ユーザー指定の探索手順を以下に整理する。MSE評価は[gridSearch.md](gridSearch.md)の処理フロー4から7と同様に、対象1画素について全K画像・全Cチャネルを比較する。

1. optNear・optFar、AIF画像全体、focalStack、対象座標y・x、反復条件を受け取る。
2. `Z1 = optNear`、`Z2 = optFar`として探索区間を用意し、反復回数を0で初期化する。gridSearch()の最良候補Zoptはこの区間内にあるが、本関数の引数には追加しない。
3. 黄金比`phi = (1 + sqrt(5)) / 2`を求める。
4. 現在の区間で`Z3 = (Z2 + phi * Z1)/(1 + phi)`を求める。`a = Z3 - Z1`、`b = Z2 - Z3`とすると`b / a = phi`となる。
5. 次の候補点となる`Z4 = Z1 + (Z2 - Z3)`を求める。`Z1 < Z3 < Z4 < Z2`の順に深度が大きくなり、`Z4 - Z1 = Z2 - Z3`となる。
6. `e3 = calcDepthMSE(Z3, AIFImage, focalStack, y, x)`を呼び出し、候補深度Z3における対象1画素のMSEを取得する。
7. `e4 = calcDepthMSE(Z4, AIFImage, focalStack, y, x)`を呼び出し、同じ対象画素・画像・光学条件で候補深度Z4のMSEを取得する。
8. e3・e4を比較して探索区間を更新する。`e4 < e3`なら`[Z3, Z2]`、`e4 >= e3`なら`[Z1, Z4]`を残す。同点は後者の分岐に含める。
9. 反復回数を1増やす。
10. 反復回数がmaxIteretionLimへ達した場合、または`min(e3, e4) <= comvergenceTolerance`の場合は探索を終了する。それ以外は更新した区間で処理フロー4から繰り返す。
11. 最終反復の`e4 < e3`ならZ4、それ以外ならZ3をPython float値1つとして返す。同点はZ3とし、MSEそのものは返さない。

処理フロー4の実装には同値式`Z3 = Z1 + (Z2 - Z1) / (1 + phi)`を使用し、有限の大きな端点に対する`phi * Z1`の桁あふれを避ける。反復回数の変数名はiterationCountとし、各反復で両評価点のMSEを取得する。値の再利用による処理順の変更は行わない。

### 評価点と区間更新の対応

保存された処理フロー4・5の式ではZ3が左側、Z4が右側となる。例えば`[4.9, 5.1]`では`Z3 ≈ 4.976393`、`Z4 ≈ 5.023607`である。この配置では処理フロー8の指定された更新規則と整合する。

e3・e4は、それぞれ同じ対象座標(y, x)の全K画像・全Cチャネルの平均二乗誤差である。MSE評価の詳細な処理・配列構成は[calcDepthMSE.md](calcDepthMSE.md)へ分離する。

探索イメージの5m・5.03mなどは説明用であり、既知の期待出力とはしない。区間は黄金比に基づいて縮小し、毎回最良深度の前後0.01mなど固定幅で作り直す手順とは区別する。1回の本関数呼び出しの内部で上記の反復を行い、gridSearch()は繰り返さない。

### 内部変数

|変数名|内容|単位|
|---|---|---|
|Z1・Z2|現在の探索区間の下限・上限|m|
|phi|黄金比|-|
|Z3・Z4|左側・右側の内部評価点|m|
|a・b|Z3から区間下限・上限までの距離|m|
|e3・e4|Z3・Z4で評価した対象画素のMSE|画素値の二乗|

反復回数を整数で保持する。具体的な変数名と評価済みMSEの再利用方法は実装時に整理する。

## 使用関数の呼び出し

- [calcDepthMSE()](calcDepthMSE.md): 候補深度、AIF画像全体(C, H, W)、focalStack、対象座標y・xを受け取り、対象1画素の全K画像・全Cチャネルに対するMSEをPython floatで返す。名称は今回の分離用に付けたものである。

```python
e3 = calcDepthMSE(Z3, AIFImage, focalStack, y, x)
e4 = calcDepthMSE(Z4, AIFImage, focalStack, y, x)
```

カーネル生成・画素畳み込み・calcMSE()の呼び出しはcalcDepthMSE()の責務とする。gridSearch()は再実行しない。カーネルサイズと最小ボケ半径閾値の数値は本関数・calcDepthMSE()内で直接指定せず、makeGaussianBlurKernel()側の定数由来のデフォルト値に従う。

## 呼び出し元での使用例

optimizeDepthMap()はgridSearch()で区間を得た後、同じ画像全体・focalStack・y・xを渡す。

```python
depth = goldenSectionSearch(
    optNear, optFar, AIFImage, focalStack, y, x,
    maxIteretionLim=GOLDEN_SECTION_MAX_ITERATION,
    comvergenceTolerance=GOLDEN_SECTION_TOLERANCE,
)
depthMap[y, x] = depth
```

末尾2引数は省略可能で、その場合は100・0.01を使用する。

## 前提条件・例外

- 画像の型・shape・値域・サイズ対応と光学パラメータはoptimizeDepthMap.mdの「前提条件・例外」に従う。入力配列は変更しない。
- 深度および光学パラメータの長さの単位はmとする。
- 本実装で追加する入力チェックは、型違反・NoneをTypeError、shape・数値条件違反をValueErrorとして、日本語メッセージ付きで送出する。画像・光学値の既定メッセージは親仕様を参照する。
- optNear・optFarは有限かつ`0 < optNear < optFar`を満たす。
- maxIteretionLimは1以上の整数、comvergenceToleranceは有限かつ0以上の浮動小数点値とする。
- 固有の例外メッセージは実装時に日本語で定める。
- ユーザーにより、探索区間内で目的関数が最小化に適した単峰性を持つことは示されている。これを確認済みの前提として黄金分割探索を行い、本関数内で単峰性の検証処理は追加しない。
- 整数引数y・x・maxIteretionLimのboolは型違反として拒否する。合焦距離と焦点距離の関係も主関数で検証し、仮置きの補助関数には詳細な入力検証を追加しない。

### 固有の例外メッセージ

|条件|例外|メッセージ|
|---|---|---|
|optNear・optFar・comvergenceToleranceがNoneまたはfloat以外|TypeError|`{引数名}はfloat型である必要があります`|
|上記の非有限値|ValueError|`{引数名}は有限値である必要があります`|
|探索区間違反|ValueError|`探索区間は0 < optNear < optFarを満たす必要があります`|
|maxIteretionLimのNone・型違反・bool|TypeError|`maxIteretionLimはint型である必要があります`|
|maxIteretionLimが1未満|ValueError|`maxIteretionLimは1以上である必要があります`|
|comvergenceToleranceが負|ValueError|`comvergenceToleranceは0以上である必要があります`|
|合焦距離が焦点距離以下|ValueError|`focalStack.focusDistanceはfocalLengthより大きい必要があります`|

画像・光学値・座標は親仕様と同じ日本語メッセージを使用する。

## テスト方法

本実装の専用テストは`src/other/test/goldenSectionSearchTest.py`へ配置する。実関数へ入力を直接渡し、呼び出し先のモック置換は行わない。既知計算の画像・行列は高さ・幅ともに4以下とし、近似比較には`rtol=0.0`、`atol=1e-4`を使用する。具体的な最適化の既知入力は別途整理する。

### 個別テスト（正常系）

- 同一の焦点スタック画像と同じAIF・画素サイズ1で実MSEが双方0となる場合、区間[1,2]では期待深度1.381966011250105、[4.9,5.1]では4.976393202250021を使用する。真の最適深度とは扱わない。
- 本実装では深度のfloat値1つを返し、MSEを返していないことを確認する。
- 末尾条件を省略した場合と同じ値を明示した場合の結果が一致することを確認する。
- 最大反復回数に達した場合と、評価したMSEの最小値が許容誤差以下となった場合の停止を確認する。許容誤差と等しいMSEも停止対象とする。
- maxIteretionLim=1、comvergenceTolerance=0.0を正常な境界入力として確認する。
- 終了理由によらず最終反復でMSEが小さい側の深度を返し、同点ではZ3を返すことを確認する。返却値は有限かつ入力された探索区間内であることを確認する。
- 評価点の順序`Z1 < Z3 < Z4 < Z2`と黄金比の関係、処理フロー8の区間更新・同点分岐を確認する。
- 各評価点でcalcDepthMSE()が返すMSEを比較に使用することを確認する。MSE評価の配列構成と計算結果はcalcDepthMSE()の専用テストへ分離する。
- 条件変更時の挙動、最適化の不変条件、既知の最適深度との比較は残る詳細の確定後に定める。

### 今回の段階で実行する検証

- 正常な画像はdtype=floatで作成する。同点ケースでは1〜8の2チャネル・2×2画像を2枚繰り返した焦点スタックを使用する。
- 個別テスト1・3・4ではsys.settrace()で読み取り専用に観測し、calcDepthMSE()へZ3・Z4の順に深度が渡ること、同じ画像全体・focalStack・座標が渡ることを確認する。
- [1,2]に対する評価点の期待値は[1.381966011250105,1.618033988749895]、更新区間は[1,1.618033988749895]、e3=e4=0、反復回数1とする。黄金比と同点時の左区間更新・Z3返却を確認する。元のトレース設定はfinallyで復元する。
- maxIteretionLim=1は正常境界として実行するが、MSE条件も成立するため、反復上限だけによる停止の証明とはしない。comvergenceTolerance=0.0ではMSE=0と等値でも停止することを確認する。
- calcDepthMSE()へ同一画像を直接渡し、実MSE=0とPython float型を確認する。テスト内の関数差し替えは行わない。
- 個別テスト7〜9では焦点スタック1画素0、AIF1画素9、focalLength=1、focusDistance=[2]、apertureDiameter=8、pixelSize=0.25、許容MSE=0を使う。区間[3,4]はMSEが減少し、上限1でZ4=3.618033988749895、上限3で最終Z4=3.8541019662496847を期待する。区間[1.1,1.4]はMSEが増加し、上限1でZ3=1.2145898033750315を期待する。MSEが閾値より大きいままでの上限停止と、最終評価点の返却を読み取り専用で観測する。期待深度は黄金比の式で独立計算する。

### 今回未検証として残す項目

- 実画像の真の最適深度と推定精度。実MSEの配列構成・既知値はcalcDepthMSETest.pyで検証し、左右の分岐・Z4返却・3回反復・上限単独での停止は上記の個別テストで確認する。

これらは合格数に含めず、結果ファイルと完了報告にも記載する。主関数の分岐・反復・返却の記述は目視チェックで別途確認する。

### 異常系テスト

None、不適切な型の代表1種類、画像のshape・空軸・非有限値・値域・サイズ対応・座標範囲への違反を1項目ずつ直接入力して確認する。

探索区間では0・負値・等値・上下限逆転、各端点のNaN・正負の無限大を確認する。最大反復回数の0・負値、許容誤差の負値・NaN・正負の無限大をそれぞれ確認する。各ケースは対象の1条件だけを不正とし、型違反はTypeError、数値条件違反はValueErrorとする。

### 統合テスト

ゼロのshape (1,1,2,2)の焦点スタックとshape (1,2,2)のAIFを実際のoptimizeDepthMap()へ渡す。gridSearch()が返す同点区間[0.1,0.2]に対し、全画素の期待深度は0.13819660112501053とする。画像・光学値は正常値を使用し、深度精度の検証とは扱わない。

## 処理フロー目視チェックリスト

- [ ] 必須引数の後に、デフォルト付きの反復条件を配置している。
- [ ] 渡された画像全体と対象座標に基づいて探索している。
- [ ] 返却時にMSEと深度を取り違えず、深度1つを返している。

- [ ] 探索区間と反復回数を用意した後、黄金比に基づいて2つの評価点を計算している。
- [ ] 両評価点のMSEを計算した後で比較し、確認済みの規則に従って区間を更新している。
- [ ] Z3・Z4をそれぞれcalcDepthMSE()へ渡し、同じ画像全体・focalStack・対象座標y・xでMSEを取得している。
- [ ] 反復回数を更新してから終了条件を判定し、継続時には更新した区間を用いている。

- [ ] 終了時のe3・e4に対応するZ3・Z4を保持し、e4が小さい場合だけZ4、それ以外はZ3を返している。

## 未確定事項

実装と数値的な分岐・反復テストに必要な未確定事項はない。実画像の真の最適深度と精度の評価方法は別途定める。

評価結果の再利用、使用するNumPy関数、固有の日本語例外メッセージは、確定した処理フローと入力条件に沿って実装時に整理する。
