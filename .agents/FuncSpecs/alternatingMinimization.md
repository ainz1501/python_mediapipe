# alternatingMinimization  関数
各画素の深度をまとめた深度マップと全ての画素が合焦しているAIF画像を交互に最適化していく

配置ファイル名: depthFromDefocus.py
使用言語: python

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
1. `AIFImage`に`initialAIFImage`を代入し、`focalStack.img.shape`からK、C、H、Wを取得する。
2. `J`にshape `(C, KHW)`の`focalStack.allImg`を代入する。
3. 処理フロー4から8を最大`epoch`回繰り返す。
4. `optimizeDepthMap(AIFImage, focalStack)`を呼び出し、`depthMap`を取得する。
5. `makeGaussianFullKernel(depthMap, focalStack)`を呼び出し、`gaussianFullKernel`を取得する。
6. `optimizeAIFImage(gaussianFullKernel, focalStack, AIFImage)`を呼び出し、更新後の`AIFImage`を受け取る。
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

生成済みのGaussianカーネル行列、焦点スタック、更新前のAIF画像を使用して、AIF画像を更新する。カーネル生成は本関数の呼び出し前に行い、戻り値には含めない。

記述ファイル名: `depthFromDefocus.py`
仕様書: `optimizeAIFImage.md`

#### 入力

|引数名|型|shape|要素の型|説明|
|---|---|---|---|---|
|gaussianFullKernel|np.ndarray|(KHW, HW)|float|直前のmakeGaussianFullKernel()で生成したカーネル行列|
|focalStack|FocalStack|-|-|入力画像と撮影時の光学パラメータを保持する焦点スタック|
|AIFImage|np.ndarray|(C, H, W)|float|更新前のAIF画像|

#### 出力

|戻り値名|型|shape|要素の型|説明|
|---|---|---|---|---|
|AIFImage|np.ndarray|(C, H, W)|float|更新後のAIF画像|

```python
AIFImage = optimizeAIFImage(
    gaussianFullKernel, focalStack, AIFImage
)
```

戻り値は更新後のAIF画像1つ。`gaussianFullKernel`は`makeGaussianFullKernel()`から取得したものを引き続き使用する。焦点スタックの連結行列`J`は戻り値へ含めず、既に取得した`focalStack.allImg`を使用する。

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

本関数の接続フローを実装する。呼び出し先は以下の仮置きであり、最適化やカーネル生成そのものの精度は検証対象外とする。

- 本関数の反復・呼び出し・NumPy行列との積・MSE判定を実装している。optimizeDepthMap()・gridSearch()・goldenSectionSearch()・局所カーネル生成・画素畳み込み・calcMSE()は実装済み。calcDepthMSE()、makeGaussianFullKernel()、optimizeAIFImage()は最小限の仮置きとする。
- 深度更新は候補深度MSEが仮置きのため各探索区間の初回左点を返す。深度の真値は検証しない。カーネル行列生成の仮置きはshape `(KHW, HW)`のNumPyゼロ配列を返す。AIF更新の仮置きは入力AIF画像のコピー1つを返す。MSEは生成行列と入力行列の平均二乗誤差を実計算する。
- 残る仮置きの最適化やカーネル行列生成の精度は検証しない。実MSEによる反復上限と初回終了は、正常な入力を渡して検証する。
- 個別テスト7・8では生成値0と入力値1〜8のMSE=25.5が閾値0.01を超え、反復上限40回まで進むことを読み取り専用で観測する。個別テスト10では全要素0の1画素画像でMSE=0となり、初回で終了することを同じ方法で確認する。定数や入出力は差し替えない。
- チャネルごとの積への変更では、返す深度・AIF画像のshapeと値は変更しない。現在の仮置きカーネルは全要素0のため、公開戻り値だけの一致をボケ生成の非ゼロ計算の合格とはみなさない。Python本体は`A = gaussianFullKernel`とチャネルごとの`blurStack[c] = A @ I[c]`を使用する。

### 個別テスト

- `optimizeDepthMap()`へ正常入力を直接渡し、深度の型・shape・全要素の有限性と0.1以上10以下の探索範囲を確認する。
- `makeGaussianFullKernel()`へ正常入力を直接渡し、戻り値が`np.ndarray`、shape `(KHW, HW)`、浮動小数点要素であり、全要素0の既知出力と一致することを確認する。
- 個別テスト9では`optimizeAIFImage()`へカーネル`[[1, 0], [0, 1], [0.5, 0.5], [0.25, 0.75]]`、正常な焦点スタック、AIF画像を直接渡し、入力保持と画像配列1つの返却を確認する。仮置きのため出力は入力AIF画像のコピーと一致する。
- `calcMSE()`へゼロの生成行列と入力値1〜8を渡し、二乗和204/8=25.5とPythonのfloat型を確認する。詳細な既知値と例外はcalcMSETest.pyで検証する。
- 焦点スタック画像を`[[[[1.0, 2.0]], [[3.0, 4.0]]], [[[5.0, 6.0]], [[7.0, 8.0]]]]`、初期AIFを`[[[9.0, 10.0]], [[11.0, 12.0]]]`とする。深度は型・shape・有限性と探索範囲で検証し、AIFは同じ初期画像の既知値と比較する。戻り値の順序と入力保持も確認する。
- 単一画像・単一チャネルの`[[[0.0, 255.0]]]`、dtype=floatの初期AIFでも契約を満たすことを確認する。

### IとblurStackの検証条件

- 更新後のAIF画像をチャネルごとに平坦化した`I`の型が`np.ndarray`、shapeが`(C, HW)`、要素が浮動小数点型であることを自動テストで確認する。
- 各`I[c]`のshapeが`(HW,)`、対応する積のshapeが`(KHW,)`、完成した`blurStack`のshapeが`(C, KHW)`であることを確認する。
- チャネルごとの値が下記の既知出力と一致し、画素順序やチャネルが入れ替わらないことを確認する。浮動小数点比較は`rtol=0.0`、`atol=1e-4`とし、期待値・実際の値を丸めず表示する。
- `AIFImage`・`I`・`A`がボケ生成によって変更されないことを確認する。
- `calcMSE()`へ渡す`blurStack`と`J`の型・shapeが一致することを確認する。MSEの計算自体は`calcMSE.md`の専用テストで検証する。

K=2、C=2、H=1、W=2の非ゼロ計算の既知値は次のとおり。全ての行列は行数・列数ともに4以下とする。

```python
AIFImage = np.array([[[9.0, 10.0]], [[11.0, 12.0]]])
expectedI = np.array([[9.0, 10.0], [11.0, 12.0]])
A = np.array([
    [1.0, 0.0],
    [0.0, 1.0],
    [0.25, 0.75],
    [0.5, 0.5],
])
expectedBlurStack = np.array([
    [9.0, 10.0, 9.75, 9.5],
    [11.0, 12.0, 11.75, 11.5],
])
```

|対象|期待shape|期待値|
|---|---|---|
|I[0]|(2,)|`[9.0, 10.0]`|
|I[1]|(2,)|`[11.0, 12.0]`|
|A @ I[0]|(4,)|`[9.0, 10.0, 9.75, 9.5]`|
|A @ I[1]|(4,)|`[11.0, 12.0, 11.75, 11.5]`|
|blurStack|(2, 4)|`expectedBlurStack`|

この非ゼロカーネルは計算と将来の数値テストの基準例であり、現在の`makeGaussianFullKernel()`の仮置きが返す値ではない。仮置きやモックをこの行列へ差し替えて合格させない。非ゼロカーネルでの数値検証は未実施として扱う。

`I`・`blurStack`は公開戻り値へ追加せず、専用テストの個別テスト7・8で`sys.settrace()`を使用して実関数のローカル変数を読み取り専用で観測する。`makeGaussianFullKernel()`の返却直後のカーネルと`optimizeAIFImage()`の返却直後の画像、`calcMSE()`へ渡す時点の`I`・`A`・`blurStack`・`J`・`AIFImage`をコピーして比較し、入力や戻り値、呼び出し先関数を差し替えない。AIF更新へ渡すカーネルとボケ生成に使うAが同じ配列であることも確認する。観測前のトレース設定は`finally`で復元する。

- 個別テスト7は下記のゼロカーネルでの既知値を比較する。`A`が転置されずshape `(4, 2)`であること、各チャネルのshapeと値、MSEへ実際に渡す行列との対応を確認する。
- 個別テスト8はK=1、C=2、H=W=2とし、初期AIFを`[[[9.0, 10.0], [11.0, 12.0]], [[13.0, 14.0], [15.0, 16.0]]]`とする。期待する`I`は`[[9.0, 10.0, 11.0, 12.0], [13.0, 14.0, 15.0, 16.0]]`、`A`はshape `(4, 4)`のゼロ配列、`blurStack`はshape `(2, 4)`のゼロ配列とし、行優先の画素順序とチャネル保持を確認する。

仮置き段階で同じ`I`とshape `(4, 2)`のゼロカーネルを使用する場合、`blurStack`の期待値は`[[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]`、shapeは`(2, 4)`となる。この0出力の確認だけではチャネルや積の向きの間違いを検出できない。

### 統合テスト

- 画像`[[[[0.0, 0.0]]], [[[255.0, 255.0]]]]`の実際の`FocalStack`を`depthFromDefocus()`へ渡す。深度は型・shape・有限性と0.1以上10以下で検証し、AIF画像は既知の`[[[255.0, 255.0]]]`と比較する。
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
- 入力配列は変更しない。返す深度は0以上、画像値は0以上255以下とする。仮置き段階の出力値は上記の段階的仕様に従う。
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
- `makeGaussianFullKernel()`の専用仕様と、旧`makeGaussianBlurKernel()`との関係は別途確定する。
- カーネルの型・shapeの検証対象を`makeGaussianFullKernel()`へ分離し、`optimizeAIFImage()`のテストはカーネルを入力して更新画像1つを検証する形へ変更した。本来のカーネル計算の具体的な既知値は専用仕様の確定後に定める。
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


