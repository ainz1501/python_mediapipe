# optimizeAIFImage 関数

生成済みのGaussianカーネル行列と入力焦点スタックを使用し、FISTAによってAIF画像を更新する。カーネル生成は呼び出し元で行い、本関数は更新後のAIF画像1つを返す。

配置ファイル名: `depthFromDefocus.py`
使用言語: Python

## 実装段階

主関数の入力検証と処理フロー1〜6を実装する。calcLipschitz()はべき乗法でLを実計算する。FISTA()は同じモジュール内の入出力だけの仮置きで、内部行列Iのコピーを返す。画像の数値的な最適化は未実装である。

## 使用外部ライブラリ・モジュール

- NumPy: 画像、カーネル行列および内部行列の表現に使用する。
  - 呼び出し方: `import numpy as np`
- カーネルは0を含む全要素を通常のNumPy配列で保持する

## 使用独自クラス

- クラス名: `FocalStack`
- 仕様書: `myUniqueClass.md`
- 用途: 焦点スタック画像、連結済み行列`allImg`、撮影時の光学パラメータを保持する。

## 引数

|引数名|型|shape|要素の型|説明|
|---|---|---|---|---|
|gaussianFullKernel|np.ndarray|(K * H * W, H * W)|float|makeGaussianFullKernel()で生成した、各画像・各画素のボケカーネルをまとめた行列|
|focalStack|FocalStack|-|-|K枚の画像と撮影時の光学パラメータを保持する焦点スタック|
|AIFImage|np.ndarray|(C, H, W)|float|更新前のAIF画像|

Kは焦点スタックの画像枚数、Cはチャネル数、H・Wは画像の高さ・幅とする。公開入出力の画像は`(C, H, W)`、焦点スタック画像は`(K, C, H, W)`を維持する。

引数順はgaussianFullKernel・focalStack・AIFImageとする。カーネル行列の各行は各画像の出力画素に対応し、各列は参照するAIF画素に対応する。詳細な生成・配置規則は[makeGaussianFullKernel.md](makeGaussianFullKernel.md)に従う。本関数内ではカーネルを再生成しない。浮動小数点の精度は固定しない。

## ハイパーパラメータ

記述箇所: `depthFromDefocus.py`のモジュール定数。公開関数の引数には追加しない。

|パラメータ名|型|デフォルト値|説明|
|---|---|---|---|
|べき乗法の反復回数|int|100|`POWER_ITERATION_TIMES`。リプシッツ定数の近似に使用する|
|FISTAの初期反復回数|int|200|`FISTA_INITIAL_ITERATION_TIMES`。旧記述の初期反復回数T0に対応する|
|FISTAの反復回数増加倍率|float|1.05|`FISTA_ITERATION_MAGNIFICATION`。旧記述の倍率alphaに対応する|

初期反復回数と反復回数増加倍率はFISTA()へ渡す2つの引数とする。FISTA()は初期反復回数だけ反復した後、その回数へ増加倍率を掛け、小数点以下を切り捨てた回数をもう一度反復する。増加は1度のみで、交互最適化の周回数は取得しない。デフォルトでは200回と210回の2段階、合計410回となる。

## 戻り値

|戻り値名|型|shape|要素の型|説明|
|---|---|---|---|---|
|AIFImage|np.ndarray|(C, H, W)|float|更新後のAIF画像|

戻り値は更新後のAIFImage1つ。gaussianFullKernelと連結済み焦点スタック行列Jは入力・内部処理で使用し、戻り値に含めない。親仕様alternatingMinimization.mdと保存済みコードの返却契約に合わせる。

カーネルは数学的には疎行列だが、保存形式は通常の`np.ndarray`とする。親関数では更新画像を`(C, HW)`へ変形し、チャネルごとに`blurStack[c] = gaussianFullKernel @ I[c]`でボケ画像を生成する。

## 処理フロー

1. `focalStack.img.shape`からK、C、H、Wを取得する。
2. 引数の`gaussianFullKernel`を内部行列Aとして使用する。
3. `J = focalStack.allImg`を取得し、更新前の`AIFImage`を`reshape(C, H * W)`で内部行列Iへ変形する。
4. `calcLipschitz(A, POWER_ITERATION_TIMES)`を呼び出し、float型のリプシッツ定数Lを取得する。
5. `FISTA(J, I, A, L, FISTA_INITIAL_ITERATION_TIMES, FISTA_ITERATION_MAGNIFICATION)`を呼び出し、更新後の内部行列Iを取得する。
6. FISTA()の戻り値(C, HW)を`reshape(C, H, W)`で画像形式へ戻し、更新後のAIFImage1つを返す。画像値域の制約は最適化側で扱い、本関数では追加のクリッピングを行わない。

内部行列はIが`(C, HW)`、Jが`(C, KHW)`、Aが`(KHW, HW)`である。FISTAの数式・手順、固有値近似の詳細は親の処理フローへ展開しない。カーネル生成は本関数の外で行う。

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
専用仕様書: 未作成。既存の数式は下部の参考内容に保存する。

今回の仮置きは`FISTA(J, I, A, L, initialIterationTimes, iterationMagnification)`として定義し、I.copy()を返す。2段階の反復・最適化・制約は実装しない。テストのために返却値を調整しない。

#### 入力

|入力項目|型|shape|要素の型|説明|
|---|---|---|---|---|
|焦点スタック内部行列J|np.ndarray|(C, KHW)|float|focalStack.allImg|
|AIF内部行列I|np.ndarray|(C, HW)|float|更新前のAIF画像を平坦化したもの|
|カーネル行列A|np.ndarray|(KHW, HW)|float|gaussianFullKernel|
|リプシッツ定数L|float|-|-|calcLipschitz()で取得した値|
|初期反復回数|int|-|-|デフォルト200。最初の段階で反復する回数|
|反復回数増加倍率|float|-|-|デフォルト1.05。初期反復回数へ1度だけ掛け、次の段階の反復回数を求める|

引数順はJ・I・A・L・初期反復回数・反復回数増加倍率とする。

#### 出力

|出力項目|型|shape|要素の型|説明|
|---|---|---|---|---|
|更新後の内部行列I|np.ndarray|(C, HW)|float|2段階の反復後のAIF内部行列|

反復は初期回数の段階と、増加後の回数の段階をそれぞれ1度ずつ行う。2段階目の回数は初期反復回数と増加倍率の積の小数点以下を切り捨てて求める。FISTA()の呼び出しは1回とし、反復の増加をFISTA()内部で扱う。更新画像の値域を満たす制約・正則化も最適化側の責務とする。

```python
I = FISTA(
    J, I, A, L,
    FISTA_INITIAL_ITERATION_TIMES,
    FISTA_ITERATION_MAGNIFICATION,
)
```

## 呼び出し元での使用例

`alternatingMinimization()`から次のように呼び出す。

```python
gaussianFullKernel = makeGaussianFullKernel(depthMap, focalStack)
AIFImage = optimizeAIFImage(
    gaussianFullKernel, focalStack, AIFImage
)
```

## 前提条件・例外

- 入力画像・カーネルのshapeは上記の引数・戻り値と一致する。深度マップは本関数へ入力しない。
- 焦点スタックは`FocalStack`であり、画像と光学パラメータの条件は`myUniqueClass.md`を参照する。
- 入力検証は主に型とshapeを確認する。以下の値域・有限性の条件も検証する。型違反・NoneはTypeError、shape・数値条件違反はValueErrorを日本語メッセージ付きで送出する。個別のメッセージは実装時に整理する。
- gaussianFullKernelはfloat要素のnp.ndarray、shape (K * H * W, H * W)、全要素が有限かつ非負とする。
- 全要素0のカーネルや、Lの計算途中に非有限値・ゼロノルムが発生する場合はcalcLipschitz()がValueErrorを送出する。主関数は例外を置換せず伝播する。
- AIFImageはfloat要素のnp.ndarray、shape (C, H, W)、全要素が有限かつ0以上255以下とする。
- focalStackはFocalStackとし、imgはfloat要素のnp.ndarray、shape (K, C, H, W)、各軸1以上とする。allImgはfloat要素のnp.ndarray、shape (C, K * H * W)とする。両画像配列は全要素が有限かつ0以上255以下であることを確認する。
- K・C・H・WをfocalStack.imgから取得し、AIFImage・gaussianFullKernel・focalStack.allImgのshapeとの対応を検証する。
- 入力内容の変更は許容する。入力画像・カーネル行列・FocalStackの属性値について、実行前後の値の完全一致は要求しない。ただし入力オブジェクトの型、属性の宣言型、配列の規定shapeを変化させてはならない。浮動小数点の精度は固定せず、要素がfloatであることを条件とする。
- Iを(C, HW)へ変形する内部処理は許容するが、呼び出し元が渡したAIFImage自体のshapeは(C, H, W)を保つ。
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

### 補助関数の仮置きによる接続確認

- 詳細実装した主関数へ生成済みカーネル行列・focalStack・AIFImageを直接入力する。現在はFISTA()の仮置きがIのコピーを返すため、更新後画像が入力AIF画像と一致することを接続用の期待値として確認する。カーネル行列の生成テストはmakeGaussianFullKernel()へ分離する。
- calcLipschitz()は実計算の既知値を検証する。FISTA()のIコピーは仮置きの入出力契約だけを検証し、最適化精度の合格とはみなさない。
- 個別1〜4は横長・縦長・2×2画像、複数画像・チャネル、全画像配列の0・255を非ゼロカーネルで確認する。基本入力はK=2・C=2・H=1・W=2、焦点スタック画像値1〜8、AIF画像値9〜12である。カーネルは単位行列を画像枚数分縦に並べる。
- 個別5・6は実装モジュール内の補助関数をそのままimportし、実計算のL≈4と仮置きの(C, HW)配列を確認する。個別7はカーネル値256を受け付け、画像用255上限を誤適用しないことを確認する。ゼロカーネルは異常系で計算不能例外の伝播を確認する。
- 統合1はsys.settrace()で実際の補助関数の引数を読み取り専用で観測し、A・Jが入力配列そのもの、Iが`[[9,10],[11,12]]`、Jが`[[1,2,5,6],[3,4,7,8]]`、L≈4、反復条件が100・200・1.05であることを確認する。トレース設定はfinallyで復元する。統合2は実際のmakeGaussianFullKernel()で作った非ゼロ行列を入力する。

### 補助関数の本実装後に残す検証

- calcLipschitz()の既知値・反復・例外条件はcalcLipschitzTest.pyで検証する。Lは有限回のべき乗法による近似値であり、厳密な最大固有値の保証とは区別する。
- 未検証: FISTA()の目的関数・正則化・画像値域制約・最適化精度と、200回・210回の2段階反復。専用仕様確定・本実装後に固有テストで確認する。
- 未検証項目を今回の主関数接続テストの合格数へ含めない。本実装後はIコピーという仮置き限定の期待値も見直す。

### 本実装後の正常系・統合テスト

- 戻り値が更新画像1つで、型・shapeと親への接続が契約を満たすことを検証する。
- FISTA()へJ・I・A・Lと2つの反復条件が渡り、(C, HW)の戻り値が(C, H, W)へ復元されることを確認する。最適化の2段階の反復回数はFISTA()側の固有テストへ分離し、未実装時は未検証と記録する。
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
- [ ] FISTA()へ初期反復回数・増加倍率を渡し、交互最適化の周回数に応じた増加処理を本関数へ追加していない。
- [ ] FISTA()から受け取った内部行列を画像形式へ変形し、追加のクリッピングをせず返している。
- [ ] 更新後の画像1つを返し、カーネル生成処理を呼び出していない。

## 未確定事項・旧記述との不整合

- 下部の旧makeGaussianBlurKernel()の巨大行列生成の記述は本関数の処理対象から外す。現在はmakeGaussianFullKernel()が(KHW, HW)の行列を生成し、本関数へ渡す契約である。
- 旧calcLipschitz()の反復式との相違は専用仕様で解消した。正式な手順はcalcLipschitz.mdのA.T @ Aのべき乗法とL=2*最大固有値近似を使用し、末尾の旧参考内容を優先しない。
- 目的関数・正則化の詳細と画像値域の制約はFISTA()の責務とする。optimizeAIFImage()へ追加のクリッピングは実装しない。補助関数の詳細なアルゴリズムは別途仕様化する。
- 主関数の入力検証条件と、入力内容の変更を許容し型・shapeを維持する契約は確定済み。個別の日本語例外メッセージと具体的なテスト入力は、確定した条件に基づいて実装時に整理する。最適化の数値的な不変条件はFISTA()の専用仕様へ分離する。

## 参照先

- [alternatingMinimization.md](alternatingMinimization.md): 公開呼び出しと戻り値の使用方法。
- [makeGaussianFullKernel.md](makeGaussianFullKernel.md): 入力カーネル行列の生成仕様。
- [myUniqueClass.md](myUniqueClass.md): FocalStack。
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
