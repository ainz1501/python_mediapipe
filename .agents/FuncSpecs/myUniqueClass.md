# 独自クラス仕様

本ファイルは、プロジェクト内で共通して使用する独自クラスの仕様を定義する。
各関数の仕様書ではクラスの定義を重複して記載せず、本ファイルの該当クラスを参照する。

## 共通規則

- 配列型には`np.ndarray`を使用する。
- shapeの各アルファベットは以下の内容を示す。
    - `K`は焦点スタックの画像枚数
    - `H`は画像の高さ
    - `W`は画像の幅
    - `C`は画像のチャネル数（RGB画像なら3）
- 画像配列はチャネル優先で表現する。
    - 空間構造を持つ1画像: `(C, H, W)`
    - 関数やクラスへ入出力する1画像: `(C, H, W)`
    - K枚の焦点スタック: `(K, C, H, W)`
    - 処理中に画素方向へ平坦化した1画像: `(C, HW)`
    - K枚を画素方向へ連結した焦点スタック行列: `(C, KHW)`
- 入力される画像は全て同じサイズである。
- 長さの単位はメートルとする。
- 未決定の項目は推測せず空欄にする。
- 表の`-`は関連しない項目であることを示す。
- クラス名はパスカルケース、変数名や関数名はキャメルケースで記述する

## クラス一覧

|クラス名|配置ファイル|概要|
|---|---|---|
|`FocalStack`|`depthFromDefocus.py`|焦点スタックの各画像と撮影時の光学パラメータを保持する|
|`ExtrinsicParameterMats`|`eightPointAlgorithm.py`|回転行列と並進ベクトルを保持する|

# `FocalStack` クラス

## 概要

焦点スタックの各画像と撮影時の光学パラメータを保持する。
対象となる光学パラメータは焦点距離、各焦点スタック画像の合焦距離、レンズ開口径、ピクセルの実寸幅の4つである。

## 配置・インポート
- 配置ファイル: `depthFromDefocus.py`
- インポート方法: 
```python
from depthFromDefocus import FocalStack
```

## プロパティ
|プロパティ名|型|shape|要素の型|単位|説明|
|---|---|---|---|---|---|
|img|np.ndarray|(K, C, H, W)|float|-|空間構造を保持し、画像、チャネル、高さ、幅の順に並べたK枚の焦点スタック画像|
|allImg|np.ndarray|(C, KHW)|float|-|`img`内のK枚の画像をチャネルごとに画素方向へ連結した行列|
|focalLength|float|-|-|m|焦点距離|
|focusDistance|np.ndarray|(K,)|float|m|各画像の物体側合焦距離|
|apertureDiameter|float|-|-|m|レンズ開口径|
|pixelSize|float|-|-|m/pixel|1ピクセルの実寸幅|
|imageHeight|int|-|-|pixel|検証済みの`img.shape[2]`から取得した焦点スタック画像の高さH|
|imageWidth|int|-|-|pixel|検証済みの`img.shape[3]`から取得した焦点スタック画像の幅W|

## 初期化引数

|引数名|型|shape|要素の型|説明|
|---|---|---|---|---|
|img|np.ndarray|(K, C, H, W)|float|空間構造を保持し、画像、チャネル、高さ、幅の順に並べたK枚の焦点スタック画像|
|focalLength|float|-|-|焦点距離|
|focusDistance|np.ndarray|(K,)|float|各画像の物体側合焦距離|
|apertureDiameter|float|-|-|レンズ開口径|
|pixelSize|float|-|-|1ピクセルの実寸幅|

## 初期化処理
1. 引数の型がプロパティと正しいかを検証する
    - `img`と`focusDistance`の要素の型は浮動小数点型とする
2. `img`がshape `(K, C, H, W)`の4次元配列であり、K、C、H、Wがすべて1以上であることを検証する
3. `img`の全画素値が0以上255以下であることを検証する
4. `focalLength`、`focusDistance`の全要素、`apertureDiameter`、`pixelSize`が0より大きいことを検証する
5. `img`の画像枚数と`focusDistance`の要素数が一致することを検証する
6. 型、shapeまたは数値条件に違反した場合は、仕様で定めた例外を送出する
7. 対応するインスタンスプロパティに入力値を保存する
8. 検証済みの`img.shape[2]`を`imageHeight`、`img.shape[3]`を`imageWidth`へ保存する
9. `allImg`へ`makeAllImage`メソッドの戻り値を保存する

## makeAllImage メソッド 
`self.img`内のK枚の`(C, H, W)`画像を`getFlattenedImage`でそれぞれ`(C, HW)`へ変形し、チャネルごとに画素方向へ連結する。
最終的に`(C, KHW)`の行列を返す。

入力
|引数名|型|shape|要素の型|説明|
|---|---|---|---|---|
|self|FocalStack|-|-|`img`プロパティを持つ自身のインスタンス|

出力
|戻り値名|型|shape|要素の型|説明|
|---|---|---|---|---|
|allImage|np.ndarray|(C, KHW)|float|`self.img`内のK枚の画像をチャネルごとに画素方向へ連結した行列|

処理フロー
1. shape `(C, 0)`の空配列`J`を作成する
2. 以下をK回ループする
3. `getFlattenedImage(i)`を呼び出し、指定画像をshape `(C, HW)`へ変形した`flattenedImage`を取得する
4. `flattenedImage`を`J`の画素方向（axis 1）へ追加する
5. 全画像の処理後、shape `(C, KHW)`の`J`を返す

## getFlattenedImage メソッド

`self.img`から指定された1枚の画像を取得し、空間構造を保持したshape `(C, H, W)`から、チャネルごとに画素を並べたshape `(C, HW)`へ変形して返す。

### 入力

|引数名|型|shape|要素の型|説明|
|---|---|---|---|---|
|self|FocalStack|-|-|`img`プロパティを持つ自身のインスタンス|
|imageIndex|int|-|-|取得する焦点スタック画像のインデックス|

### 出力

|戻り値名|型|shape|要素の型|説明|
|---|---|---|---|---|
|flattenedImage|np.ndarray|(C, HW)|float|指定画像の高さと幅の軸を画素軸へまとめたチャネル優先行列|

### 処理フロー

1. `self.img`の画像枚数Kを取得する。
2. `imageIndex`が0以上K未満であることを確認する。
3. `self.img[imageIndex]`からshape `(C, H, W)`の画像を取得する。
4. 高さHと幅Wの軸を、行優先で1つの画素軸へ変形する。
5. shape `(C, HW)`の`flattenedImage`を返す。

画素座標`(y, x)`は、`flattenedImage`の画素インデックス`p = y * W + x`に対応する。

### 前提条件・例外

- `imageIndex`は`int`型である。
- `imageIndex`は0以上K未満である。
- `imageIndex`が`int`型でない場合は`TypeError`を送出する。
- `imageIndex`が範囲外の場合は`IndexError`を送出する。
- 本メソッドは`self.img`の値およびshapeを変更しない。

### テスト方法

#### 個別テスト

- shape `(2, 2, 2)`の既知画像を焦点スタック内から指定する。
- 戻り値がshape `(2, 4)`であり、各チャネルの画素が行優先で並んだ既知出力と一致することを確認する。
- メソッド実行後も`self.img`の値とshapeが変化していないことを確認する。

#### 異常系テスト

- `None`を入力した場合に`TypeError`が発生することを確認する。
- 代表的な不適切な型を1種類入力した場合に`TypeError`が発生することを確認する。
- `imageIndex`が負の場合に`IndexError`が発生することを確認する。
- `imageIndex`がK以上の場合に`IndexError`が発生することを確認する。

### 処理フロー目視チェックリスト

- [ ] `imageIndex`に対応する1枚だけを`self.img`から取得している。
- [ ] チャネル軸を維持したまま、高さと幅の軸だけを画素軸へ変形している。
- [ ] 画素を`p = y * W + x`の行優先で並べている。
- [ ] `self.img`を変更せず、shape `(C, HW)`の新しい配列を返している。

## テスト方法

### テストの配置・実行

- テストコードは`src/other/test/FocalStackTest.py`へ配置し、実装をimportする。
- プロジェクト直下から`.venv/bin/python src/other/test/FocalStackTest.py`を実行する。
- FocalStackのテストだけを実行・表示し、Depth from Defocusのテストは実行・表示しない。
- 集計にはFocalStackのテスト件数だけを含める。

### 入力の表示

- 各テストでは、対象へ実際に渡した全ての引数について、引数名、型および値を表示する。
- `np.ndarray`は、型、shape、要素の型および全要素の値を表示する。
- 異常系テストでも不正にした引数だけを抜き出さず、変更していない正常な引数を含む入力全体を表示する。
- 表示する入力と、テスト対象へ実際に渡す入力は同じ引数データから生成する。

### 個別テスト

- `makeAllImage`へ2枚の既知画像を持つ`FocalStack`を入力する。
- 画像が入力順に画素方向へ結合され、shape `(3, 8)`の既知出力と一致することを確認する。

### 統合テスト

- 既知の`img`、`focalLength`、`focusDistance`、`apertureDiameter`、`pixelSize`で`FocalStack`を初期化する。
- 全入力が対応するプロパティへ保存されることを確認する。
- `imageHeight`が`img.shape[2]`、`imageWidth`が`img.shape[3]`と一致することを確認する。
- 高さ・幅を引数に渡さず、高さ2・幅3の既知画像で`imageHeight == 2`、`imageWidth == 3`となることを確認する。
- `allImg`が既知出力と一致することを確認する。

### 異常系テスト

- `img`へ`None`を入力した場合に`TypeError`が発生することを確認する。
- `img`の要素が整数型の場合に`TypeError`が発生することを確認する。
- 画素値が0未満または255を超える場合に`ValueError`が発生することを確認する。
- 焦点距離、合焦距離、レンズ開口径、ピクセルサイズが0以下の場合に、それぞれ`ValueError`が発生することを確認する。
- 画像枚数と合焦距離数が一致しない場合に`ValueError`が発生することを確認する。
- `img`が4次元でない場合に`ValueError`が発生することを確認する。
- K、C、H、Wのいずれかが0の場合に`ValueError`が発生することを確認する。

### 処理フロー目視チェックリスト

型、shape、値域、要素数および具体的な出力値は自動テストで検証し、このチェックリストには含めない。

- [ ] `img`の検証完了後に、`img.shape[2]`を`imageHeight`へ保存している。
- [ ] `img`の検証完了後に、`img.shape[3]`を`imageWidth`へ保存している。
- [ ] 初期化時に`img`を保存してから`makeAllImage`を呼び出している。
- [ ] `makeAllImage`の戻り値を`allImg`へ保存している。
- [ ] `makeAllImage`が`self.img`を先頭から順番に処理している。
- [ ] 各画像について`getFlattenedImage(i)`を呼び出している。
- [ ] `getFlattenedImage(i)`の戻り値を`flattenedImage`として受け取っている。
- [ ] `flattenedImage`を画素方向へ結合している。
- [ ] 最後に結合済みの画像を返している。

