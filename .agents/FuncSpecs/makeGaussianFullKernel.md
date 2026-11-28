# makeGaussianFullKernel 関数

## 目的と責務

更新した深度マップと焦点スタックの撮影条件から、各画像・各画素の局所Gaussianカーネルをまとめた行列を生成する。返却行列はAIF画像の最適化と、その後のボケ画像生成に使用する。

公開契約の根拠は[alternatingMinimization.md](alternatingMinimization.md)の「使用関数の呼び出し / makeGaussianFullKernel」。[optimizeAIFImage.md](optimizeAIFImage.md)には、巨大行列を生成する旧makeGaussianBlurKernel()の記述が残る。旧記述は配置処理の参考資料とし、現在の公開名・引数・戻り値に優先させない。

## 配置ファイル名・公開名

- 配置ファイル名: `depthFromDefocus.py`（`src/modules/`配下）
- 公開名: `makeGaussianFullKernel()`

## 使用言語

Python

## C++版（2026-11-27）

- 宣言: `src/convertC++/include/depthFromDefocus.hpp`、実装: `src/convertC++/modules/depthFromDefocus.cpp`。
- `Eigen::MatrixXd makeGaussianFullKernel(const Eigen::MatrixXd& depthMap, const FocalStack& focalStack, int maxKernelSize = depthFromDefocusDefaults::maxKernelSize);`
- depthMapは(H,W)のMatrixXd、画像は既存のKCHW FocalStack。戻り値は(KHW,HW)のMatrixXd密行列1つ。全入力を変更しない。本文の処理フロー1〜12と目視チェック8項目を適用する。
- 既存C++変換方針に従い入力チェックを省略し、本文の前提条件は呼び出し側が保証する。Python固有の型・None・例外テストは適用しない。
- maxKernelSizeの省略時はヘッダ上部の公開設定（初期値17）を使用する。局所カーネル関数へサイズを渡し、minBlurRadiusは省略して現在の公開設定（初期値2）を使用する。4要素tupleの先頭の正規化済みカーネルだけを配置する。

### C++版のテスト

- `src/other/test/makeGaussianFullKernelTest.cpp`で実関数・実補助関数を一括実行する。個別1〜9は本文と同じ固定期待値・条件とし、全入力保持、MatrixXd型、shape、全要素の有限性・非負性、rtol=0・atol=1e-4での一致を確認する。
- ユーザー指定の表示プログラムは`src/convertC++/test.cpp`へ配置する。真値深度は`[[5,5,5],[2.5,2.5,2.5],[5,5,5]]`、焦点スタック`(2,2,3,3)`は現在の生成値をdouble値として保持した固定入力とする。光学条件はfocalLength=0.05、focusDistance=[1,5]、apertureDiameter=0.01、pixelSize=0.000005を維持し、maxKernelSize=3を明示する。画像生成用AIF画像・深度推定処理・それらの表示を除き、実関数が返す18×9のgaussianFullKernelだけを小数6桁で表示する。
- 個別10: サイズ設定を3に変更した省略呼び出しは個別7と一致し、閾値設定を3に変更した省略呼び出しは単位行列と一致する。サイズ17の明示指定はサイズ設定3に優先する。各設定は復元する。
- 統合1: 本文の2チャネル行列積と固定期待値を比較する。統合2: 本文の2×2行列積と実makeGaussianBlurKernel・calcBlurPixelの積和を比較する。画素順はy*W+x、全画像の出力はk*H*W+y*W+xとする。
- 統合3: AIF画像と焦点スタックを実optimizeDepthMapへ渡し、3要素tupleの先頭から得た深度マップを本関数へ直接渡す。画素幅1・焦点距離0.05・合焦距離1・開口径0.01・同じ2×2画像では期待深度は全画素0.13819660112501053、生成行列は4×4単位行列、行列積は入力画像と一致する。
- 関連するmakeGaussianBlurKernelの専用C++テストも実行する。仮置き・モック・入出力の差し替えは使用しない。
- optimizeAIFImageへの受け渡しはoptimizeAIFImageTest.cppの統合2、alternatingMinimizationとの接続はalternatingMinimizationTest.cppで実関数を使って確認する。未検証: 一般の実画像の最適化・深度推定精度。

## 実装段階

入力検証、局所カーネルの実計算、画像内の参照画素に対応する列への配置を実装する。既存のmakeGaussianBlurKernel()をそのまま使用する。AIF画像の最適化自体は本関数の責務に含めない。

## 使用外部ライブラリ・モジュール

- NumPy: `import numpy as np`。`np.zeros()`でカーネル行列を初期化し、重みを配置する。
- 保存形式は通常のnp.ndarray。数学的に疎な行列でも、0を含む全要素を配列で保持する。

## 使用独自クラス

- `FocalStack`: 焦点スタック画像と光学パラメータを保持する。
- 仕様書: [myUniqueClass.md](myUniqueClass.md)。本関数で必要な情報は画像枚数・画像サイズと撮影条件である。

## 引数

|引数名|型|shape|要素の型|単位|説明|
|---|---|---|---|---|---|
|depthMap|np.ndarray|(H, W)|float|m|optimizeDepthMap()で得た、各画素のカメラ中心からの深度。全要素が有限かつ0より大きい|
|focalStack|FocalStack|-|-|属性による|画像と撮影時の光学パラメータを保持する焦点スタック|
|maxKernelSize|int|-|-|pixel|末尾の省略可能な引数。局所カーネルの一辺。1以上の奇数、boolは拒否。デフォルト17|

引数順はdepthMap・focalStack・maxKernelSize。Kは画像枚数、Cはチャネル数、H・Wは高さ・幅。focalStack.imgは(K, C, H, W)、depthMapのH・Wはその画像サイズと対応させる。画像を平坦化した配列へ置き換えて入力しない。

光学属性はfocalLength（m）、focusDistance（各画像に対応する(K,)の配列、m）、apertureDiameter（m）、pixelSize（m/pixel）である。

## ハイパーパラメータ

末尾に`maxKernelSize=17`を設け、[makeGaussianBlurKernel()](makeGaussianBlurKernel.md)へ渡す。既存の2引数呼び出しでは従来どおり17×17を使用する。テストでは`maxKernelSize=3`を指定できる。呼び出し先のデフォルト17は変更しない。minBlurRadiusは引き続き省略し、呼び出し先のデフォルト2を使用する。

## 戻り値

|戻り値名|型|shape|要素の型|説明|
|---|---|---|---|---|
|gaussianFullKernel|np.ndarray|(K * H * W, H * W)|float|各画像・各画素の局所Gaussianカーネルをまとめた行列。0も全て保持する|

戻り値はfloat要素の行列1つ。浮動小数点の精度は固定しない。チャネル軸は含めず、同じ行列を各チャネルへ適用する。重みは無次元・有限・非負である。画像外の重みを捨てるため、境界の行の総和が1になるとは限らない。

親関数は更新したAIF画像を`I = AIFImage.reshape(C, H * W)`へ変形し、各チャネルについて`blurStack[c] = gaussianFullKernel @ I[c]`を計算する。出力側の画素順はfocalStack.allImgの画像順・画素順に対応する必要がある。

## 処理フロー

以下に、makeGaussianBlurKernel()で取得した局所カーネルの配置手順を示す。

1. depthMap・focalStackを受け取り、focalStack.img.shapeからK・H・Wを取得する。
2. shape (K * H * W, H * W)のgaussianFullKernelを0で初期化する。
3. for文で焦点スタック画像のインデックスkを取り出す。
4. 各画像について、for文で画素座標(y, x)を取り出し、depthMap[y, x]と画像kの光学パラメータを取得する。
5. `makeGaussianBlurKernel()`へdepthMap[y, x]、focalStack.focalLength、focalStack.focusDistance[k]、focalStack.apertureDiameter、focalStack.pixelSizeの順に渡し、キーワード引数maxKernelSizeで指定サイズを渡してblurKernelを取得する。minBlurRadiusは省略し、呼び出し先のデフォルト値を使用する。
6. 対象出力画素に対応する、全画像をまとめた行列の行番号`fullRow = k * H * W + y * W + x`を求める。
7. 局所カーネルの中心位置`r = blurKernel.shape[0] // 2`を取得する。
8. for文で相対座標v・uをそれぞれ-rからrまで取り出し、処理フロー9・10を行う。
9. 参照するAIF画素の座標`refY = y + v`、`refX = x + u`を求め、`0 <= refY < H`かつ`0 <= refX < W`を満たすか判定する。
10. 画像範囲内の場合は`col = refY * W + refX`を求め、`gaussianFullKernel[fullRow, col] = blurKernel[v + r, u + r]`として重みを配置する。画像範囲外の場合は配置せず、初期値0を保持する。カーネルは反転しない。
11. 対象画素に対する全相対座標の配置を終えたら次の画素へ進む。境界でも配置した重みを再正規化せず、全画素の処理後は次の画像へ進む。
12. 全画像・全画素の配置後、gaussianFullKernelを返す。

局所カーネルは出力画素の深度depthMap[y, x]と画像kの光学条件に対応する。各行には、その出力画素を生成するために各AIF画素へ掛ける重みが入る。画像内の画素番号y * W + xに画像kのオフセットを加え、fullRowを直接求める。

### 内部変数

|変数名|型・shape|説明|
|---|---|---|
|K・H・W|整数|画像枚数・高さ・幅|
|k|整数インデックス|焦点スタック内の画像位置|
|y・x|整数インデックス|対象画素の行・列|
|fullRow|整数|出力行列の行番号。k * H * W + y * W + x|
|col|整数|参照する入力画素に対応する列番号。refY * W + refX|
|blurKernel|浮動小数点配列、shapeは局所カーネル仕様に従う|対象画素と画像の撮影条件に対応する局所カーネル|
|gaussianFullKernel|浮動小数点配列(KHW, HW)|全画像・全画素のカーネルをまとめた行列|

## 使用関数の呼び出し

[makeGaussianBlurKernel()](makeGaussianBlurKernel.md)を使用する。数式・閾値・正規化の詳細は同名の専用仕様書へ委ねる。

```python
blurKernel = makeGaussianBlurKernel(
    depthMap[y, x],
    focalStack.focalLength,
    focalStack.focusDistance[k],
    focalStack.apertureDiameter,
    focalStack.pixelSize,
    maxKernelSize=maxKernelSize,
)
```

## 呼び出し元での使用例

alternatingMinimization()は深度更新の後に本関数を呼び出し、生成行列をAIF画像更新とボケ画像生成に使用する。

```python
gaussianFullKernel = makeGaussianFullKernel(depthMap, focalStack)
AIFImage = optimizeAIFImage(gaussianFullKernel, focalStack, AIFImage)
I = AIFImage.reshape(C, H * W)
blurStack = np.empty((C, K * H * W), dtype=float)
for c in range(C):
    blurStack[c] = gaussianFullKernel @ I[c]
```

## 前提条件・例外

- depthMapは画像サイズに対応する(H, W)の浮動小数点配列、focalStackはFocalStackとする。
- depthMapの全要素は有限かつ0より大きいものとし、0・負値・NaN・正負の無限大を拒否する。shapeはfocalStack.imgの(H, W)と一致させる。
- FocalStackの画像・光学属性はmyUniqueClass.mdとmakeGaussianBlurKernel.mdの条件に従って検証する。既存インスタンスであっても条件を満たすことを確認する。
- 入力のdepthMapおよびfocalStackとその属性配列は変更しない。
- 日本語例外メッセージは、型違反では「対象名はnp.ndarray型である必要があります」「対象名の要素は浮動小数点型である必要があります」など、有限性違反では「対象名の要素は有限値である必要があります」とする。全条件の具体的なメッセージは専用テストの期待出力と対応させる。
- 入力チェックを実装する場合、共通規則に従い、型違反・NoneはTypeError、shape・数値条件違反はValueErrorを日本語メッセージ付きで送出する。
- imageHeight・imageWidth・allImgは計算に使用せず、検証済みのimg.shapeと光学条件を使用する。それらのキャッシュ属性の更新は行わない。
- maxKernelSizeのNone・型違反・boolは`TypeError: maxKernelSizeはint型である必要があります`、0以下・偶数は`ValueError: maxKernelSizeは1以上の奇数である必要があります`とする。

## テスト方法

専用テストは`src/other/test/makeGaussianFullKernelTest.py`へ配置する。実関数へ入力を直接渡し、実装や呼び出し先の差し替えは行わない。近似比較はrtol=0.0・atol=1e-4。既知の行列計算は行数・列数ともに4以下となるK・H・Wで行う。

### 個別テスト（正常系）

- 配列1つを返し、型np.ndarray、shape (KHW, HW)、浮動小数点要素であることを確認する。
- 本実装では、複数画像・非正方形画像について、行fullRowと列colの対応、画像順・画素順、各チャネルに共通する行列として使えることを既知値で確認する。
- 境界画素では画像内の参照画素に対応する重みだけが配置され、再正規化されないことを確認する。カーネル範囲外の列は0、ボケなしの場合は対応する入力画素の列だけ1となることを確認する。具体的な期待行列は呼び出し先のデフォルト設定に基づいて作成する。
- 要素がfloatであることを確認する。特定の浮動小数点精度との一致は要求しない。
- 入力の深度マップ、FocalStackの画像・光学属性が変更されないことを確認する。

#### 既知値と個別テストの対応

既定17×17・sigma=2の中心値をa、縦横1画素離れた重みをb、対角1画素離れた重みをcとする。Decimal精度60桁で、`s = sum(exp(-i*i/8), i=-8..8)`、`a=1/(s*s)`、`b=a*exp(-1/8)`、`c=a*exp(-1/4)`を独立計算した固定期待値を使用する。

```python
a = 0.0397901351407640180489375107953324402473
b = 0.0351146710151467099239228806481952723506
c = 0.0309885884061440418319224399089744302237
```

- 個別1・2: K=2、HW=2、焦点距離1、合焦距離[2,3]、開口径2、画素幅0.25、深度[4,2]。横長・縦長の両方で期待行列は`[[a,b],[0,1],[1,0],[0,1]]`。
- 個別3: K=1、H=W=2、合焦距離2、全画素の深度4。他の光学条件は同じ。期待行列は`[[a,b,b,c],[b,a,c,b],[b,c,a,b],[c,b,b,a]]`。境界で再正規化しない。
- 個別4: 個別3の深度を2へ変更し、4×4単位行列を期待する。
- 個別5: 個別3を1画素にし、期待行列は`[[a]]`。
- 個別6: 個別3のチャネル数を3、画像値を255とし、個別3と同じ行列を期待する。
- 個別7: 個別3の入力へmaxKernelSize=3を指定する。a=0.1308011838638283、b=0.11543163961422663、c=0.10186806441981629を同じ配置へ当てはめた4×4行列を期待する。
- 個別8: maxKernelSize=1では4×4単位行列を期待する。個別9: maxKernelSize=17を明示して個別3と同じ既知行列を期待する。
- 個別1〜6はサイズ省略時の既定17を引き続き検証する。異常系ではサイズのNone・不適切な型1種類・bool・0・負値・正の偶数を独立に確認する。
- ユーザー指定の表示確認は`src/other/test.py`で、深度1〜9の(3,3)、焦点スタック(1,1,3,3)、焦点距離1、合焦距離2、開口径2、画素幅0.25、maxKernelSize=3を入力し、9×9行列を全要素表示する。この明示指定の表示例だけは共通の行列4以下という制限の対象外とし、数値の既知値比較は専用テストの4×4以下で実施する。

### 異常系テスト

両入力のNone・不適切な型の代表1種類、depthMapの要素型・次元・画像サイズとの不一致、深度の0・負値・NaN・正負の無限大を1項目ずつ検証する。FocalStackの画像・光学属性は既存仕様の各条件違反を独立に検証する。型違反・NoneはTypeError、shape・数値条件違反はValueErrorとし、固有の日本語メッセージは実装時に定める。

### 統合テスト

- alternatingMinimization()から返却行列がoptimizeAIFImage()とボケ生成の行列積へ渡ることを確認する。
- 既知のAIF画像についてチャネルごとの行列積を期待値と比較し、focalStack.allImgと画像順・画素順が対応することを確認する。
- 専用統合1は個別1の行列を2チャネルのAIF画像`[[[1,2]],[[3,4]]]`へ適用し、`[[0.11001947717105744,2,1,2],[0.2598290894828789,4,3,4]]`を期待する。
- 専用統合2は個別3の行列積と、実際のmakeGaussianBlurKernel()・calcBlurPixel()による全画素の積和を比較する。
- 親関数の既存テストでは、画素幅1.0のボケ半径が閾値未満となる既知入力を使い、画像ごとの単位行列・非ゼロのボケ画像・MSEへの受け渡しを確認する。optimizeAIFImage()は仮置きのため、AIF最適化の精度は未検証として残す。

## 処理フロー目視チェックリスト

- [ ] 画像枚数・サイズを取得してから出力行列を用意している。
- [ ] 各画像・各画素で深度と対応する画像の撮影条件を取り出している。
- [ ] 局所カーネル生成の後に出力行列へ配置している。
- [ ] makeGaussianBlurKernel()へmaxKernelSizeを渡し、minBlurRadiusは省略している。既存の2引数呼び出しでは従来のサイズを維持する。
- [ ] 画像kと対象画素(y, x)からfullRowを直接求めている。
- [ ] 各相対座標について参照画素の画像内外を判定してから、範囲内の列colへカーネル値を配置している。
- [ ] カーネルを反転せずに配置し、境界での重みの再正規化を行っていない。
- [ ] 全画像・全画素の配置後、カーネル行列1つを返している。

## 未確定事項・旧仕様との不一致

1. 既知入力・期待行列を上記と専用テストへ記載した。浮動小数点の精度は固定しない。AIF最適化の精度検証はoptimizeAIFImage()の詳細実装後に行う。
2. optimizeAIFImage.mdには旧makeGaussianBlurKernel()が巨大行列を返す契約が残る。現在のalternatingMinimization()と保存済みコードは、makeGaussianFullKernel()で行列を生成し、optimizeAIFImage()へ生成済み行列を渡す。本仕様では現在の契約を使用し、旧仕様書は今回変更しない。
