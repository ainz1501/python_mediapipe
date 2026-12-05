# makeVirtualFocalStackImages 関数仕様書

## 目的・配置

真値AIF画像・深度マップ・光学パラメータから、JPEG保存前の焦点スタックを作成する。画像・JSONの保存や深度推定は行わない。

- 公開名: `DfD::Input::makeVirtualFocalStackImages()`。
- 宣言: `src/convertC++/include/depthFromDefocus.hpp`。
- 実装: `src/convertC++/modules/depthFromDefocus.cpp`。
- 使用言語: C++17、Eigen。既存実装を記録する仕様書であり、今回はコード変更なし。

## 入出力

```cpp
std::tuple<Eigen::Tensor<double, 4>, Eigen::Index, Eigen::Index, Eigen::Index, Eigen::Index>
makeVirtualFocalStackImages(const Eigen::Tensor<double, 3>& AIFImage, const Eigen::MatrixXd& trueDepthMap, double focalLength, const Eigen::VectorXd& focusDistance, double apertureDiameter, double pixelSize, int kernelSize);
```

|引数|型・shape|内容|
|---|---|---|
|`AIFImage`|`const Eigen::Tensor<double,3>&`、`(C,H,W)`|有限かつ0〜255の真値画像|
|`trueDepthMap`|`const Eigen::MatrixXd&`、`(H,W)`|有限かつ正の真値深度、m|
|`focalLength`|`double`|有限かつ正、m|
|`focusDistance`|`const Eigen::VectorXd&`、K要素|有限かつfocalLengthより大きい、m。入力順で生成|
|`apertureDiameter`|`double`|有限かつ正、m|
|`pixelSize`|`double`|有限かつ正、m/pixel|
|`kernelSize`|`int`|1以上の奇数。既存署名にはデフォルト値なし|

戻り値はimgs・K・C・H・Wの5個をこの順で返す。imgsはdouble Tensor `(K,C,H,W)`、0〜255。KはfocusDistance.size()、C・H・WはAIFImageの各軸と一致する。入力は変更しない。

## 使用関数

- `DfD::_makeGaussianBlurKernel()`：真値深度と画像kの光学値から局所カーネルを取得する。[makeGaussianBlurKernel.md](../makeGaussianBlurKernel.md) のC++版に対応する。現在の実コードの名前には先頭の `_` がある。
- `DfD::_calcBlurPixel()`：真値AIF画像全体・局所カーネル・x・yを受け取り、C要素の生成画素を返す。[calcBlurPixel.md](../calcBlurPixel.md) のC++版に対応する。現在の実コードの名前には先頭の `_` がある。

```cpp
const auto kernelResult = DfD::_makeGaussianBlurKernel(trueDepthMap(y, x), focalLength, focusDistance(k), apertureDiameter, pixelSize, kernelSize);
const Eigen::MatrixXd& blurKernel = std::get<0>(kernelResult);
const Eigen::VectorXd blurPixel = DfD::_calcBlurPixel(AIFImage, blurKernel, x, y);
```

カーネル関数の4戻り値はblurKernel・錯乱円直径b・sigma・正規化前カーネル。本関数では第1要素だけを使用する。最小ボケ半径閾値は引数省略により既存の公開設定値を使用する。

## 処理フロー

1. 合焦距離の要素数からK、AIF画像のshapeからC・H・Wを取得する。
2. `(K,C,H,W)`の生成画像Tensor imgsを用意する。
3. for文でk、y、xを順に取り出す。
4. `DfD::_makeGaussianBlurKernel()`へtrueDepthMap(y,x)・画像kの光学値・kernelSizeを渡し、第1戻り値のblurKernelを取得する。
5. `DfD::_calcBlurPixel(AIFImage, blurKernel, x, y)`を呼び出し、全チャネルのblurPixelを取得する。
6. for文でcを取り出し、imgs(k,c,y,x)へblurPixel(c)を格納する。
7. imgs・K・C・H・Wをこの順で返す。

出力画素の深度に応じた局所カーネルを使用する。画像外は0、カーネルの反転・境界での再正規化は行わない。全体カーネル行列は構築しない。これらの計算は既存補助関数へ任せる。

## 前提条件・例外

既存実装には入力チェックがない。各軸の正値、画像・深度の寸法一致、有限性・値域、光学条件、カーネル条件は呼び出し側が保証する。不正入力を渡す実行テストで拒否を期待しない。保存主関数から使用する場合は、保存主関数で前提条件を確認する。

## テスト方法

テスト先: `src/other/test/makeVirtualFocalStackImagesTest.cpp`。今回は仕様のみ作成し、テストは未作成・未実行。

- 個別1: 深度が全画素で合焦距離と等しいRGBの2×3画像。中心1の局所カーネルとなり、imgs(0,c,y,x)が元のAIFImage(c,y,x)と一致する。異なるチャネル値・位置値を使い、K・C・H・Wの返却値も確認する。
- 個別2: 全深度1、focalLength=0.5、focusDistance=[1,2]、apertureDiameter=1、pixelSize=1/12、kernelSize=3を使用する。既存初期閾値2の場合、画像0はsigma=0、画像1はsigma=2。第1画像は入力と一致し、第2画像は固定の3×3 Gaussian期待値による積和と比較する。
- 個別2の元画像は各チャネルが `[[1,2,3],[4,5,6],[7,8,9]]` の1倍・2倍・3倍とする。第2画像の中央は `[5,10,15]`。角・辺も範囲外0による固定期待値を用意し、中心画素だけで合否を決めない。
- 実行時の公開閾値が初期値2と異なる場合はその値を明示し、上記の固定期待条件と混同しない。テストの都合で実関数や戻り値を差し替えない。
- 型、shape、全値の有限性・0〜255、全入力保持、画素位置・画像順・チャネル順を検証する。既知浮動小数点出力はrtol=0、atol=1e-4で比較する。
- 保存主関数との統合テストは [saveVirtualFocalStackImages.md](../Output/saveVirtualFocalStackImages.md) に記載する。生成精度とJPEG保存後の誤差は別に扱う。

## 目視チェックリスト

- [ ] 入力から取得したK・C・H・Wでimgsを用意している。
- [ ] k・y・xの順に反復し、出力画素の真値深度と画像kの光学値を渡している。
- [ ] カーネル取得後に画素計算を呼び出し、座標をx・yの順で渡している。
- [ ] blurPixel(c)をimgs(k,c,y,x)へ格納してから、5戻り値を仕様順で返している。

## 検証状況

既存ヘッダー・実装から入出力と処理順を確認済み。上記の専用テストや画像生成の物理的妥当性は未検証。入力チェック追加や既存アルゴリズム変更は今回の依頼に含めない。
