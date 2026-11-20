#include <iostream>

#include "depthFromDefocus.hpp"

int main() {
	// 標準偏差muを指定してGaussian重みを生成し、結果を表示する。
	const double mu = 1.0;
	const Eigen::MatrixXd gaussianWeight = makeGaussianWeight(mu);
	std::cout << gaussianWeight << std::endl;
	return 0;
}
