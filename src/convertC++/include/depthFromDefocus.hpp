#pragma once

#include <Eigen/Core>
#include <cstdint>
#include <unsupported/Eigen/CXX11/Tensor>
#include <tuple>
#include <utility>
#include <string>
#include <vector>

namespace DfD {

// デフォルト値の初期値をここにまとめる。実行中は他のファイルからも代入できる。
namespace DfDDefaults {
inline double mu = 13.0;
inline double smoothnessWeight = 0.04;
inline int maxKernelSize = 17;
inline int minBlurRadius = 2;
inline double nearDepth = 0.1;
inline double farDepth = 10.0;
inline int depthSamplingNum = 100;
inline int goldenSectionMaxIteration = 100;
inline double goldenSectionTolerance = 0.01;
inline int powerIterationTimes = 100;
inline double fistaIterationMagnification = 1.05;
inline int fistaInitialIterationTimes = 200;
inline double goalMSE = 0.01;
inline int epoch = 40;
}

// 焦点スタック画像と撮影時の光学パラメータを保持する。
// 入力条件は呼び出し側で保証する。画像は(K, C, H, W)、値域は[0, 255]。
class FocalStack {
public:
    Eigen::Tensor<double, 4> img;
    Eigen::MatrixXd allImg;
    double focalLength;
    Eigen::VectorXd focusDistance;
    double apertureDiameter;
    double pixelSize;
    Eigen::Index imageHeight;
    Eigen::Index imageWidth;

    FocalStack(const Eigen::Tensor<double, 4>& img,
               double focalLength,
               const Eigen::VectorXd& focusDistance,
               double apertureDiameter,
               double pixelSize);

    // 全画像を格納順に連結した(C, K*H*W)の行列を返す。
    Eigen::MatrixXd makeAllImage() const;

    // 指定画像を(C, H*W)へ変形する。画素列はp=y*W+xの順。
    // imageIndexが0以上K未満であることは呼び出し側で保証する。
    Eigen::MatrixXd getFlattenedImage(Eigen::Index imageIndex) const;
};

// muは0より大きい有限の標準偏差。入力条件は呼び出し側で保証する。
// 半径ceil(2 * mu)、各辺2 * 半径 + 1の正規化済み2次元重みを返す。
Eigen::MatrixXd _makeGaussianWeight(double mu);

// 入力は高さ・幅が1以上で、全要素が0以上1以下の有限値である行列。
// muは0より大きい有限値。入力条件は呼び出し側で保証する。
// 画像外の寄与を0としたsharpness、生成したgaussianWeightの順で返す。
std::pair<Eigen::MatrixXd, Eigen::MatrixXd> _calcGaussianWeightedSharpness(
    const Eigen::MatrixXd& pixelGradientStrength, double mu = DfDDefaults::mu);

// 入力は(C, H, W)の正規化画像。各次元は1以上、全要素は0以上1以下の有限値。
// 入力条件は呼び出し側で保証する。
// pixelGradientStrength、S、channelGradientStrength、gradientX、gradientYの順で返す。
std::tuple<Eigen::MatrixXd, Eigen::MatrixXd, Eigen::Tensor<double, 3>,
           Eigen::Tensor<double, 3>, Eigen::Tensor<double, 3>>
_calcPixelGradientStrength(const Eigen::Tensor<double, 3>& normalizedImage);

// 全画像のdataCost(K, H, W)、最後の画像のsharpness(H, W)の順で返す。
// 入力条件はFocalStackと同じで、呼び出し側が保証する。
std::pair<Eigen::Tensor<double, 3>, Eigen::MatrixXd> _calcDataCost(const FocalStack& focalStack);

// totalCost、dataTerm、smoothnessTermの順で返す。
// smoothnessTermは右・下のラベル差の総和で、重みを掛ける前の値。
// labelMapは(H, W)で各要素は[0, K)、smoothnessWeightは0以上の有限値。
// dataCost(K, H, W)は有限値。入力チェックは呼び出し側で行う。
std::tuple<double, double, double> _calcTotalCost(
    const Eigen::Tensor<double, 3>& dataCost,
    const Eigen::MatrixXi& labelMap,
    double smoothnessWeight);

// ラベル0から候補を順に仮置きし、総コストが厳密に減少する更新だけを採用する。
// dataCostは(K, H, W)の有限値、各次元は1以上、重みは0以上の有限値。
// 入力条件は呼び出し側が保証する。labelMap(H, W)、最終currentCostの順で返す。
std::pair<Eigen::MatrixXi, double> _determineLabelsByAlphaExpansion(
    const Eigen::Tensor<double, 3>& dataCost,
    double smoothnessWeight);

// 焦点スタック(K, C, H, W)から、初期AIF画像(C, H, W)、labelMap(H, W)の順で返す。
// 平滑化重みは省略時に上部の既定値を使用する。入力条件は呼び出し側が保証する。
std::pair<Eigen::Tensor<double, 3>, Eigen::MatrixXi> _initAIFImage(
    const FocalStack& focalStack,
    double smoothnessWeight = DfDDefaults::smoothnessWeight);

// 同じshape(C, N)の内部行列についてMSE、差分行列errorMat、全要素数elementCountの順で返す。
// C・Nは1以上、両入力は有限値で[0, 255]。入力条件は呼び出し側が保証する。
std::tuple<double, Eigen::MatrixXd, Eigen::Index> _calcMSE(const Eigen::MatrixXd& blurStack, const Eigen::MatrixXd& allImg);

// AIF画像(C, H, W)の指定座標(x, y)で、カーネルの積和を全チャネル分返す。
// 画像外は0とし、重みの再正規化・反転は行わず、集計後に上限255を適用する。
// 画像は有限値[0,255]、各次元1以上。カーネルは非負・有限・奇数正方形、
// 総和は絶対誤差1e-4以内で1。座標は画像内。入力条件は呼び出し側が保証する。
Eigen::VectorXd _calcBlurPixel(const Eigen::Tensor<double, 3>& AIFImage,
                             const Eigen::MatrixXd& blurKernel,
                             Eigen::Index x, Eigen::Index y);

// 行優先の1チャネル内部ベクトルから、指定座標(x,y)の線形な局所積和を返す。
// 画像外は0。カーネルの反転・境界再正規化・クリッピングは行わない。
// ベクトルHW要素、正のH・W、画像内座標、正の奇数正方形カーネル等は呼び出し側が保証する。
double
_calcLinearBlurPixel(const Eigen::VectorXd& inputVector, const Eigen::MatrixXd& blurKernel, Eigen::Index H, Eigen::Index W, Eigen::Index x, Eigen::Index y);

// 局所Gaussianカーネル、錯乱円直径b、半径sigma、正規化前カーネルの順で返す。
// 光学値・深度は有限かつ正、focusDistance>focalLength。
// サイズは正の奇数、閾値は非負。入力条件は呼び出し側が保証する。
std::tuple<Eigen::MatrixXd, double, double, Eigen::MatrixXd> _makeGaussianBlurKernel(
    double depth, double focalLength, double focusDistance,
    double apertureDiameter, double pixelSize,
    int maxKernelSize = DfDDefaults::maxKernelSize,
    int minBlurRadius = DfDDefaults::minBlurRadius);

// 最適候補の前後の深度、最終候補のfocalPixels・blurPixels(K,C)、MSE配列、候補深度配列の順で返す。
// 座標順はy、x。画像とスタックは対応するCHW・KCHW、各次元1以上・値域[0,255]。
// 有効な光学値、画像内座標、正の奇数サイズ、0<near<far、SamplingNum>=2を呼び出し側が保証する。
std::tuple<double, double, Eigen::MatrixXd, Eigen::MatrixXd, Eigen::VectorXd, Eigen::VectorXd> _gridSearch(
    const Eigen::Tensor<double, 3>& AIFImage, const FocalStack& focalStack,
    Eigen::Index y, Eigen::Index x,
    int maxKernelSize = DfDDefaults::maxKernelSize,
    double near = DfDDefaults::nearDepth,
    double far = DfDDefaults::farDepth,
    int SamplingNum = DfDDefaults::depthSamplingNum);

// 候補深度1つの対象画素MSEを返す。座標はy、xの順。
// CHW画像とKCHWスタックの対応・有効な光学値・正の深度・画像内座標は呼び出し側が保証する。
// カーネルサイズと閾値はmakeGaussianBlurKernelの現在のデフォルト値を使用する。
double _calcDepthMSE(double depth, const Eigen::Tensor<double, 3>& AIFImage,
                    const FocalStack& focalStack, Eigen::Index y, Eigen::Index x);

// 深度、phi、Z1、Z2、Z3、Z4、e3、e4、iterationCountの順で返す。最終2評価点の同点は左側。
// MSE閾値は区間幅ではなく対象画素の誤差。画像・光学値・座標はcalcDepthMSEと同じ条件。
// 0<optNear<optFar、反復上限1以上、有限非負のMSE閾値、目的関数の単峰性を呼び出し側が保証する。
std::tuple<double, double, double, double, double, double, double, double, int>
_goldenSectionSearch(double optNear, double optFar, const Eigen::Tensor<double, 3>& AIFImage, const FocalStack& focalStack, Eigen::Index y, Eigen::Index x, int maxIteretionLim = DfDDefaults::goldenSectionMaxIteration, double comvergenceTolerance = DfDDefaults::goldenSectionTolerance);

// 深度マップ(H,W)、右下画素の探索区間optNear・optFarとMSE、反復回数行列(H,W)の順で返す。
// 画素番号pをcv::parallel_for_で分割する。入力・公開設定は処理中に変更しない。
// H・Wが正で、H*Wがintの最大値以下であることを確認する。他の入力条件は呼び出し側が保証する。
std::tuple<Eigen::MatrixXd, double, double, double, Eigen::MatrixXd>
_optimizeDepthMap(const Eigen::Tensor<double, 3>& AIFImage, const FocalStack& focalStack);

// 全画像・全画素の局所Gaussian重みをまとめた(K*H*W, H*W)の密行列を返す。
// depthMapは(H,W)の有限・正の深度。画像・光学値はFocalStackと同じ前提条件。
// サイズは正の奇数。画像外の重みは除外し、境界で再正規化しない。
Eigen::MatrixXd _makeGaussianFullKernel(
    const Eigen::MatrixXd& depthMap, const FocalStack& focalStack,
    int maxKernelSize = DfDDefaults::maxKernelSize);

// チャネルごとのFISTA勾配ステップを[0,255]へ投影する。
// y:(C,HW,1)、A:(KHW,HW)、J:(C,KHW,1)。有効な入力条件は呼び出し側が保証する。
// xNext、最後のチャネルのyc(HW)、jc(KHW)、residual(KHW)、gradient(HW)、candidate(HW)の順。
// 途中計算の非有限値はstd::domain_error。各出力は入力と独立した値。
std::tuple<Eigen::Tensor<double, 3>, Eigen::VectorXd, Eigen::VectorXd, Eigen::VectorXd, Eigen::VectorXd, Eigen::VectorXd> _calcFISTAUpdate(const Eigen::Tensor<double, 3>& y,
                                      const Eigen::MatrixXd& A,
                                      const Eigen::Tensor<double, 3>& J, double stepSize);

// L、gramMatrix(HW,HW)、最終反復の正規化前w(HW)とwNormの順で返す。
// 有限・非負の非空行列、反復回数1以上は呼び出し側が保証する。
// ゼロノルム・計算途中の非有限値は日本語メッセージのstd::domain_error。
std::tuple<double, Eigen::MatrixXd, Eigen::VectorXd, double> _calcLipschitz(const Eigen::MatrixXd& gaussianFullKernel, int powerIterationTimes);

// 更新解(C,HW,1)、次回用回数、最終加速係数t、最終補助点y(C,HW,1)の順で返す。
// J:(C,KHW,1)、I:(C,HW,1)、A:(KHW,HW)。画像値は[0,255]、Aは非負・有限。
// Lは有限正、反復数1以上、倍率は有限かつ1より大きいことを呼び出し側が保証する。
// 計算異常・次回回数のint上限超過はstd::domain_error。入力は変更しない。
std::tuple<Eigen::Tensor<double, 3>, int, double, Eigen::Tensor<double, 3>> _FISTA(
    const Eigen::Tensor<double, 3>& J, const Eigen::Tensor<double, 3>& I,
    const Eigen::MatrixXd& A, double L, int iterationTimes, double iterationMagnification);

// 更新画像(C,H,W)、次回反復数、J(C,KHW,1)、更新前I(C,HW,1)、更新後I(C,HW,1)の順。
// 画像・カーネル・FocalStackのshape対応、有効な値域、反復数1以上は呼び出し側が保証する。
// 入力は変更しない。計算不能時は実補助関数のstd::domain_errorを伝播する。
std::tuple<Eigen::Tensor<double, 3>, int, Eigen::Tensor<double, 3>, Eigen::Tensor<double, 3>, Eigen::Tensor<double, 3>> _optimizeAIFImage(
    const Eigen::MatrixXd& gaussianFullKernel, const FocalStack& focalStack,
    const Eigen::Tensor<double, 3>& AIFImage, int iterationTimes);

// 最終depthMap(H,W)、AIF画像(C,H,W)、I(C,HW)、blurStack(C,KHW)、MSE、GSSiterationMap(H,W)の順で返す。
// 入力は変更しない。初期画像と焦点スタックの有効な値・shape対応は呼び出し側が保証する。
// goalMSEは有限非負、epoch・FISTA初回反復数は1以上とする。
std::tuple<Eigen::MatrixXd, Eigen::Tensor<double, 3>, Eigen::MatrixXd, Eigen::MatrixXd, double, Eigen::MatrixXd>
_alternatingMinimization(const Eigen::Tensor<double, 3>& initialAIFImage, const FocalStack& focalStack);

// 焦点スタックを初期化・交互最適化し、depthMap(H,W)とAIF画像(C,H,W)を返す。
// 入力は変更しない。画像・光学値・設定の前提条件は各補助関数と同じで呼び出し側が保証する。
std::tuple<Eigen::MatrixXd, Eigen::Tensor<double, 3>, Eigen::MatrixXd> 
depthFromDefocus(const FocalStack& focalStack);

namespace Input {

// RGBの(K,C=3,H,W)画像と、同じ辞書順の拡張子付きファイル名（ディレクトリなし）を返す。
// 拡張子はドット省略可・大文字小文字を区別しない。正規化やリサイズは行わない。
// 返却直前に軸順を変換済みのため、そのままFocalStackへ渡せる。
std::pair<Eigen::Tensor<double, 4>, std::vector<std::string>> loadImagesFromDirectory(const std::string& directoryPath,
                                                const std::string& extension);

// ディレクトリ直下のparams.jsonから、焦点距離・合焦距離配列・開口径・画素幅を返す。
// 値・単位と配列順を保持する。I/O・JSON・必須キー・型の不正はstd::runtime_error。
std::tuple<double, Eigen::VectorXd, double, double>
loadOpticalParametersFromDirectory(const std::string& directoryPath);

std::__1::pair<Eigen::Tensor<double, 4>, std::__1::vector<std::__1::string>> 
loadResizeImagesFromDirectory(const std::__1::string &directoryPath, const std::__1::string &extension);

std::tuple <Eigen::Tensor<double, 4>, Eigen::Index, Eigen::Index, Eigen::Index, Eigen::Index>
makeVirtualFocalStackImages (const Eigen::Tensor<double, 3>& AIFImage, const Eigen::MatrixXd& trueDepthMap, double focalLength, const Eigen::VectorXd& focusDistance, double apertureDiameter, double pixelSize, int kernelSize) ;

} // namespace Input

namespace Output {

// AIF画像とTURBO深度画像を指定ディレクトリへ共通の連番でPNG保存する。
// 画像はRGBの(3,H,W)、深度は(H,W)。表示範囲は現在のDfDDefaultsを使用。
// 入力は変更せず、既存エントリを上書きしない。入力不正・I/O失敗は日本語例外。
void saveDepthFromDefocusImages(
    const Eigen::MatrixXd& depthMap,
    const Eigen::Tensor<double, 3>& AIFImage,
    const std::string& directoryPath);

// 深度(H,W)と有限な0<nearDepth<farDepthから、RGB画像(3,H,W)、
// 色インデックス行列(H,W)、反転TURBO適用直後のBGR画像(3,H,W)を返す。
// TURBOの色対応表を反転し、近い深度を青系、遠い深度を赤系で表す。
// 深度は正の有限値。範囲外の深度は端の色へ制限する。入力は変更しない。
std::tuple<Eigen::Tensor<std::uint8_t, 3>, Eigen::MatrixXi,
           Eigen::Tensor<std::uint8_t, 3>> _makeDepthColorImage(
    const Eigen::MatrixXd& depthMap, double nearDepth, double farDepth);

} // namespace Output



} // namespace DfD

// 小文字のdfdからも同じ関数・クラス・設定値を参照できるようにする。
namespace dfd = DfD;
