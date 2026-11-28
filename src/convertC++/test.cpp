#include <iomanip>
#include <iostream>

#include "include/depthFromDefocus.hpp"

int main() {
    // 入力準備: AIF画像(C, H, W) = (2, 3, 3)を作成する。
    Eigen::Tensor<double, 3> AIFImage(2, 3, 3);
    AIFImage.setValues({
        {{0, 0, 0}, {10, 10, 10}, {0, 0, 0}},
        {{10, 10, 10}, {0, 0, 0}, {10, 10, 10}}
    });

	// 入力準備: 真値となる深度マップ(H, W) = (3, 3)を作成する。
	Eigen::MatrixXd trueDepthMap(3, 3);
	trueDepthMap << 5.0, 5.0, 5.0,
					2.5, 2.5, 2.5,
					5.0, 5.0, 5.0;

    // 入力準備: これまでと同じ光学パラメータで2画像分のFocalStackを構築する。
    const double focalLength = 0.05;       // 焦点距離 [m]
    Eigen::VectorXd focusDistance(2);      // 各画像の合焦距離 [m]
    focusDistance << 1.0, 5.0;
    const double apertureDiameter = 0.01;  // レンズ開口径 [m]
    const double pixelSize = 0.000005;     // ピクセルの実寸幅 [m/pixel]

	// 入力準備: FocalStackに入力する画像を生成する。
	Eigen::Tensor<double, 4> imgs(2, 2, 3, 3); // (K, C, H, W)
	for (int k = 0; k < focusDistance.size(); ++k) {
		double Zf = focusDistance(k);
		// 各光学パラメータとAIF画像、深度マップを用いて、ガウシアンぼかしカーネルを作成する。
		for (int x=0; x < AIFImage.dimension(2); ++x) {
			for (int y=0; y < AIFImage.dimension(1); ++y) {
				// 該当画素位置の深度を取得
				double depth = trueDepthMap(y, x);
				// ガウシアンぼかしカーネルを生成
				const auto result = makeGaussianBlurKernel(depth, focalLength, Zf, apertureDiameter, pixelSize, 3);
				Eigen::MatrixXd kernel = std::get<0>(result);
				// カーネルを用いてぼかし画像の作成
				const auto blurPixelResult = calcBlurPixel(AIFImage, kernel, x, y);
				// 計算結果をimgsに格納
				for (int c=0; c < AIFImage.dimension(0); ++c) {
					imgs(k, c, y, x) = blurPixelResult(c);
				}
			}
		}
	}

    // 生成したぼかし画像を、画像・チャネルごとに3×3の行列として表示する。
    std::cout << std::fixed << std::setprecision(6);
    for (Eigen::Index k = 0; k < imgs.dimension(0); ++k) {
        std::cout << "画像 K=" << k << "（合焦距離 " << focusDistance(k) << " m）\n";
        for (Eigen::Index c = 0; c < imgs.dimension(1); ++c) {
            std::cout << "C=" << c << '\n';
            for (Eigen::Index y = 0; y < imgs.dimension(2); ++y) {
                for (Eigen::Index x = 0; x < imgs.dimension(3); ++x) {
                    std::cout << std::setw(12) << imgs(k, c, y, x);
                }
                std::cout << '\n';
            }
            std::cout << '\n';
        }
    }


    // // 対象の実行: AIF画像と焦点スタックを渡し、深度マップと最後の画素の探索区間を取得する。
    // const auto [depthMap, optNear, optFar, MSE] = optimizeDepthMap(AIFImage, focalStack);

    // // 関数の戻り値だけを表示する。
    // std::cout << std::setprecision(17)
    //           << "depthMap:\n" << depthMap << '\n'
    //           << "optNear: " << optNear << '\n'
    //           << "optFar: " << optFar << '\n'
    //           << "MSE: " << MSE << '\n';

    return 0;
}
