# optimizeDepthMap 関数

現在のAIF画像から生成するボケ画像と入力焦点スタックの画素ごとのMSEを用い、グリッドサーチと黄金分割探索で深度マップを更新する。

配置ファイル名: `depthFromDefocus.py`
使用言語: Python

## 実装段階

現在のコードは`alternatingMinimization()`の接続用の仮置きであり、shape `(H, W)`の浮動小数点ゼロ配列だけを返す。以下の探索処理と詳細な入力検証は未実装である。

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

記述箇所: `depthFromDefocus.py`のモジュール定数。公開関数の引数には追加しない。

|パラメータ名|型|値|単位|説明|
|---|---|---|---|---|
|maxKernelSize|未確定|未確定|pixel|局所Gaussianカーネルの範囲。対応する定数は未定義|
|near|float|0.1|m|`NEAR_DEPTH`。探索する最小深度|
|far|float|10.0|m|`FAR_DEPTH`。探索する最大深度|
|SamplingNum|int|100|-|`DEPTH_SAMPLING_NUM`。等間隔の深度サンプル数|
|maxIteretionLim|int|100|回|`GOLDEN_SECTION_MAX_ITERATION`。黄金分割探索の最大反復回数|
|comvergenceTolerance|float|0.01|未確定|`GOLDEN_SECTION_TOLERANCE`。許容誤差の対象・単位は未確定|

数値は既存コードの定数で確認できる値を記載した。`maxIteretionLim`と`comvergenceTolerance`は元の仕様書の綴りであり、補助関数の正式な引数名は未確定である。

## 戻り値

|戻り値名|型|shape|要素の型|単位|説明|
|---|---|---|---|---|---|
|depthMap|np.ndarray|(H, W)|float|m|カメラ中心（レンズ）から各画素の対象までの深度|

戻り値は深度マップ1つ。親関数ではこの結果を`makeGaussianFullKernel()`へ渡す。ゼロ配列は現在の仮置きの出力であり、探索によって得られる深度の期待値とは区別する。

## 処理フロー

1. `focalStack.img.shape`からH、Wを取得し、shape `(H, W)`の`depthMap`を0で初期化する。
2. for文で画像内の各画素位置`(y, x)`を取り出し、処理フロー3から5を行う。画素ごとの探索は並列化可能だが、並列実行を必須とはしない。
3. `gridSearch()`を呼び出し、最適な深度サンプルの前後にある深度`optNear`、`optFar`を取得する。
4. `goldenSectionSearch()`を呼び出し、取得した区間内で推定した1画素の深度を取得する。
5. 取得した深度を`depthMap[y, x]`へ格納する。
6. 全画素の処理後、`depthMap`を返す。

補助関数へ画素位置を渡す方法など、未確定の呼び出し契約は以下に示す。探索・カーネル生成・MSE計算の詳細は親フローへ展開しない。

## 使用関数の呼び出し

### gridSearch()

等間隔の深度候補から画素のMSEが最小になる候補を探し、その前後の深度を返す。

記述ファイル名: `depthFromDefocus.py`
専用仕様書: 未作成。既存の詳細記述は下部の参考内容に保存する。

#### 入力

|入力項目|型|shape|要素の型|説明|
|---|---|---|---|---|
|AIF画像|np.ndarray|(C, H, W)|float|AIFImage|
|焦点スタック|FocalStack|-|-|focalStack。画像と撮影時の光学パラメータを取得する|
|最大カーネルサイズ|未確定|-|-|maxKernelSize|
|最小深度・最大深度|float|-|-|near、far。単位はm|
|深度サンプル数|int|-|-|SamplingNum|

対象画素の指定方法は未確定のため、引数を推測で追加しない。

#### 出力

|出力項目|型|shape|要素の型|単位|説明|
|---|---|---|---|---|---|
|optNear|未確定|-|-|m|最適な深度サンプルの直前の候補深度|
|optFar|未確定|-|-|m|最適な深度サンプルの直後の候補深度|

呼び出しコード: 引数順序、画素位置の指定、スカラー型が未確定のため未記入。

### goldenSectionSearch()

グリッドサーチで取得した区間を黄金分割探索し、1画素の深度を求める。元の詳細見出しには`goldSectionSearch`の表記もあるが、親フローの名称に合わせる。公開名の正式な統一は実装前に確認する。

記述ファイル名: `depthFromDefocus.py`
専用仕様書: 未作成。既存の詳細記述は下部の参考内容に保存する。

#### 入力

|入力項目|型|shape|要素の型|説明|
|---|---|---|---|---|
|探索区間の下限・上限|未確定|-|-|optNear、optFar。単位はm|
|焦点スタック|FocalStack|-|-|focalStack|
|最大反復回数|int|-|-|maxIteretionLim|
|許容誤差|float|-|-|comvergenceTolerance|

MSE計算に必要なAIF画像と対象画素位置の受け渡し方法は元の入力欄に未記載であり、未確定とする。

#### 出力

|出力項目|型|shape|要素の型|単位|説明|
|---|---|---|---|---|---|
|1画素の深度|未確定|-|-|m|探索結果の深度。MSEそのものではない|

呼び出しコード: AIF画像・画素位置の受け渡し、引数順序、返却型が未確定のため未記入。

## 呼び出し元での使用例

`alternatingMinimization()`から次のように呼び出す。

```python
depthMap = optimizeDepthMap(AIFImage, focalStack)
```

## 前提条件・例外

- 画像の型・shapeは引数表および`myUniqueClass.md`に従い、AIF画像と焦点スタックのC、H、Wを対応させる。
- 深度と光学パラメータの長さの単位はmとする。
- 本実装の型違反・None入力は`TypeError`、shape・数値条件違反は`ValueError`を、日本語メッセージ付きの`raise`で送出する。
- 詳細な入力の値域、非有限値の扱い、探索パラメータの境界条件、例外メッセージは実装前に確定する。未記載の検証条件は補完しない。
- 接続用の仮置きには、最適化や詳細な入力検証を追加しない。

## テスト方法

### 配置・共通規則

- 本実装の専用テストは`src/other/test/optimizeDepthMapTest.py`へ分離し、全ケースを1回で実行する。
- 実関数へ正常入力を直接渡す。呼び出し先のモック置換やテストのための入出力加工は行わない。
- 各テストの概要・入力全要素・実行コード・期待条件・期待出力・実際の出力・比較・合否を日本語で表示する。
- 既知計算の行列は行数・列数ともに4以下とし、近似比較は共通規則の`rtol=0.0`、`atol=1e-4`を用いる。

### 現在の仮置きの検証範囲

- `alternatingMinimizationTest.py`で本関数へ直接入力し、浮動小数点配列、shape `(H, W)`、全要素0を確認している。
- この合格をグリッドサーチ・黄金分割探索・深度精度の合格とはみなさない。

### 本実装時に確認する内容

- 個別テスト: 戻り値が画像と対応するshape `(H, W)`の浮動小数点配列1つで、全深度が0以上であることを確認する。最適化の既知出力を推測で定めない。
- 統合テスト: 空でない正常な焦点スタックとAIF画像を入力し、`alternatingMinimization()`が返却深度をカーネル生成へ渡せることを確認する。
- 異常系テスト: None、不適切な型の代表1種類、shape・数値条件の違反を1項目ずつ入力し、確定した例外と比較する。
- 探索区間の端点、同点、停止条件、深度範囲、非有限値に関するテストは、以下の未確定事項を解消してから具体化する。

## 処理フロー目視チェックリスト

- [ ] 深度マップを画素ごとの反復より前に1回初期化している。
- [ ] 各画素を取り出し、グリッドサーチの後で黄金分割探索を呼び出している。
- [ ] グリッドサーチの前後の候補深度を、黄金分割探索の区間として渡している。
- [ ] 黄金分割探索から受け取った深度を対応する画素位置へ代入している。
- [ ] 全画素の処理後に深度マップ1つを返している。

## 未確定事項・要確認

1. `maxKernelSize`の型・値、半径か辺長か、偶奇と範囲外の扱い。参考式の`2r × 2r`と添字`-r..r`は要素数が一致していない。
2. 補助関数の引数順序・正式名・スカラー返却型と、対象画素位置の指定方法。黄金分割探索へのAIF画像の渡し方も未記載。
3. グリッドサーチで最適候補が先頭・末尾にある場合の区間、同点時の選び方、サンプルにnear・farを含めるか。
4. 黄金分割探索の更新式と終了条件。参考内容の`nextSectionDepth = a + (b - a)`は区間端点bになり、`nextSction`は未定義。`comvergenceTolerance`がMSE・区間幅のどちらを指すかも確認する。
5. 参考内容の最後は最小MSEを返す記述だが、関数の目的・出力欄は深度を要求している。本文では深度を返す責務を示し、具体的にどの候補深度を採用するかは未確定とした。
6. 黄金分割探索の対象区間で必要な目的関数の性質と、その前提が満たされない場合の扱い。グリッドサーチで区間を選んだだけで探索の正しさが保証されるとは記載しない。
7. ボケ半径0の場合のGaussianカーネル、画像境界、局所カーネル範囲、MSEに用いる画像値スケール。ボケ生成の詳細は補助関数の専用仕様で確定する。
8. 本実装の入力チェック、有限値・深度範囲・探索条件の境界、例外メッセージと固有テストの具体例。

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






