#pragma once

#include <Eigen/Core>

// muは0より大きい有限の標準偏差。入力条件は呼び出し側で保証する。
// 半径ceil(2 * mu)、各辺2 * 半径 + 1の正規化済み2次元重みを返す。
Eigen::MatrixXd makeGaussianWeight(double mu);
