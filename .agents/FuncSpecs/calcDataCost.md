# calcDataCost 関数

焦点スタックの全画像へSobelフィルタを適用し、Gaussian重み付き局所パッチ内の鮮鋭度を集約して、全画像の全画素に対応するデータコストを作成する。

配置ファイル名: `depthFromDefocus.py`
使用言語: Python

## 使用外部ライブラリ・モジュール

- NumPy: 画像、鮮鋭度およびデータコストの配列表現に使用する。
  - 呼び出し方: `import numpy as np`

## 使用独自クラス

- クラス名: `FocalStack`
- 仕様書: `myUniqueClass.md`
- 用途: データコストを計算するK枚の焦点スタック画像を保持する。

## 引数

|引数名|型|shape|要素の型|説明|
|---|---|---|---|---|
|focalStack|FocalStack|-|-|焦点設定の異なるK枚の画像と撮影時の光学パラメータ|

## 戻り値

|戻り値名|型|shape|要素の型|説明|
|---|---|---|---|---|
|dataCost|np.ndarray|(H, W, K)|float|各画素について、K枚の画像を選択した場合のデータコスト|

`dataCost[y, x, k]`は、画像座標`(x, y)`へ焦点スタック画像`k`のラベルを割り当てる場合のデータコストを表す。

## 処理フロー

1. `focalStack.img`からshape `(K, C, HW)`のK枚の画像を取得する。
2. `focalStack.imageHeight`からH、`focalStack.imageWidth`からWを取得する。
3. 焦点スタック画像をshape `(K, C, H, W)`へ変形する。
4. 各画像を格納順にfor文で取り出す。
5. 取り出したshape `(C, H, W)`の画像を255で割り、同じshapeの`normalizedImage`を作成する。
6. `calcPixelGradientStrength`へ`normalizedImage`を渡し、shape `(H, W)`の`pixelGradientStrength`を取得する。
7. `calcGaussianWeightedSharpness`へ`pixelGradientStrength`を渡し、shape `(H, W)`の`sharpness`を取得する。
8. `sharpness`を、エネルギー最小化で使用するデータコストへ変換する。
9. 画像ごとのデータコストをshape `(K, H, W)`の`dataCost`へ格納する。
10. 全画像の処理後、`dataCost`を返す。

## 使用関数の呼び出し

### `calcPixelGradientStrength`

正規化画像の全チャネルへSobelフィルタを適用し、チャネルごとの勾配強度をL2ノルムで統合して1画素の勾配強度を求める。詳細は`calcPixelGradientStrength.md`を参照する。

記述ファイル名: `depthFromDefocus.py`
仕様書: `calcPixelGradientStrength.md`

#### 入力

|引数名|型|shape|要素の型|説明|
|---|---|---|---|---|
|normalizedImage|np.ndarray|(C, H, W)|float|画素値を0以上1以下へ正規化し、チャネルを先頭の軸へ配置した画像|

#### 出力

|戻り値名|型|shape|要素の型|説明|
|---|---|---|---|---|
|pixelGradientStrength|np.ndarray|(H, W)|float|全チャネルの勾配強度をL2ノルムで統合した画素ごとの勾配強度|

```python
pixelGradientStrength = calcPixelGradientStrength(normalizedImage)
```

### `calcGaussianWeightedSharpness`

各画素を中心とするGaussian重み付き局所パッチ内の画素勾配強度を集約し、画素ごとの鮮鋭度を求める。詳細は`calcGaussianWeightedSharpness.md`を参照する。

記述ファイル名: `depthFromDefocus.py`
仕様書: `calcGaussianWeightedSharpness.md`

#### 入力

|引数名|型|shape|要素の型|説明|
|---|---|---|---|---|
|pixelGradientStrength|np.ndarray|(H, W)|float|画素ごとの勾配強度|

#### 出力

|戻り値名|型|shape|要素の型|説明|
|---|---|---|---|---|
|sharpness|np.ndarray|(H, W)|float|Gaussian重み付き局所パッチで集約した画素ごとの鮮鋭度|

```python
sharpness = calcGaussianWeightedSharpness(pixelGradientStrength)
```

## 前提条件・例外

- `focalStack`は`FocalStack`のインスタンスである。
- 焦点スタックには1枚以上の画像が含まれる。
- 全画像は同じ高さH、幅Wおよびチャネル数Cを持つ。
- `focalStack.imageHeight`と`focalStack.imageWidth`は0より大きい整数である。
- `focalStack.imageHeight * focalStack.imageWidth`と`focalStack.img.shape[2]`は一致する。
- 入力画像の画素値は0以上255以下である。
- `dataCost`の全要素は有限の数値である。
- 入力型または各前提条件に違反した場合に送出する例外の型とメッセージ:

## テスト方法

### 個別テスト

- 行数・列数がともに4以下の既知画像を使用する。
- `(K, C, HW)`から`(K, C, H, W)`へ変形し、各値の画像番号・チャネル・座標の対応が維持されることを既知出力と比較する。
- 画素値を255で割った正規化結果を既知出力と比較する。
- 最終的な`dataCost`を既知出力と比較する。
- `calcPixelGradientStrength`と`calcGaussianWeightedSharpness`の個別テストは、それぞれの仕様書に従って実行する。

### 異常系テスト

- `None`と代表的な不適切な型を入力し、仕様で定めた例外を確認する。
- 空の焦点スタック、shapeが一致しない画像、範囲外の画素値について、仕様で定めた例外を確認する。

### 処理フロー目視チェックリスト

- [ ] `(K, C, HW)`を`(K, C, H, W)`へ変形している。
- [ ] 焦点スタック画像を格納順にfor文で取り出している。
- [ ] `calcPixelGradientStrength`の呼び出し前に、画像の全画素・全チャネルを255で割っている。
- [ ] `calcPixelGradientStrength(normalizedImage)`の戻り値を`pixelGradientStrength`として受け取っている。
- [ ] `calcPixelGradientStrength`の完了後に`calcGaussianWeightedSharpness(pixelGradientStrength)`を呼び出している。
- [ ] `calcGaussianWeightedSharpness`の戻り値を`sharpness`として受け取っている。
- [ ] 鮮鋭度をデータコストへ変換している。
- [ ] 全画像の全画素のデータコストを返している。

## 参考資料

- Holly Jackson et al., “Depth from Defocus via Direct Optimization,” 3.2節 Initialization。
- Supasorn Suwajanakorn et al., “Depth from Focus with Your Mobile Phone,” CVPR 2015, 5節 All-in-Focus Image Stitching。
