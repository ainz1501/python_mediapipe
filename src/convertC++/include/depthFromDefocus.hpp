#pragma once

#include <Eigen/Core>
#include <unsupported/Eigen/CXX11/Tensor>
#include <tuple>
#include <utility>

// muは0より大きい有限の標準偏差。入力条件は呼び出し側で保証する。
// 半径ceil(2 * mu)、各辺2 * 半径 + 1の正規化済み2次元重みを返す。
Eigen::MatrixXd makeGaussianWeight(double mu);

// 入力は高さ・幅が1以上で、全要素が0以上1以下の有限値である行列。
// muは0より大きい有限値。入力条件は呼び出し側で保証する。
// 画像外の寄与を0としたsharpness、生成したgaussianWeightの順で返す。
std::pair<Eigen::MatrixXd, Eigen::MatrixXd> calcGaussianWeightedSharpness(
    const Eigen::MatrixXd& pixelGradientStrength, double mu = 13.0);

// 入力は(C, H, W)の正規化画像。各次元は1以上、全要素は0以上1以下の有限値。
// 入力条件は呼び出し側で保証する。
// pixelGradientStrength、S、channelGradientStrength、gradientX、gradientYの順で返す。
std::tuple<Eigen::MatrixXd, Eigen::MatrixXd, Eigen::Tensor<double, 3>,
           Eigen::Tensor<double, 3>, Eigen::Tensor<double, 3>>
calcPixelGradientStrength(const Eigen::Tensor<double, 3>& normalizedImage);
