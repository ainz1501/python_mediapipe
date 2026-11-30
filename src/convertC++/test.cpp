#include "include/depthFromDefocus.hpp"
#include <iostream>

int main() {
    // 入力準備: 現在の真値深度マップ(H, W) = (3, 3)を使用する。
    Eigen::MatrixXd trueDepthMap(3, 3);
    trueDepthMap << 5.0, 5.0, 5.0,
                    2.5, 2.5, 2.5,
                    5.0, 5.0, 5.0;
    
    // 真値のAIF画像
    Eigen::Tensor<double, 3> trueAIFImage(2, 3, 3);
    trueAIFImage.setValues({
        {{0, 0, 0}, {10, 10, 10}, {0, 0, 0}},
        {{10, 10, 10}, {0, 0, 0}, {10, 10, 10}}
    });

    // 入力準備: 現在の焦点スタック画像を、丸めずに固定値として保持する。
    Eigen::Tensor<double, 4> imgs(2, 2, 3, 3);
    imgs.setValues({
        {{{2.222117751473311, 3.3330199505492315, 2.222117751473311}, {2.2231508598235772, 3.3344476239563434, 2.2231508598235772}, {2.222117751473311, 3.3330199505492315, 2.222117751473311}},
         {{2.2227445465041447, 3.3339600989015352, 2.2227445465041447}, {4.4440729521545945, 6.6655523760436557, 4.4440729521545945}, {2.2227445465041447, 3.3339600989015352, 2.2227445465041447}}},
        {{{0, 0, 0}, {2.2313105613753477, 3.3442322131821665, 2.2313105613753477}, {0, 0, 0}},
         {{10, 10, 10}, {4.4408055452157367, 6.6557677868178349, 4.4408055452157367}, {10, 10, 10}}}
    });

    // 入力準備: 焦点スタックの光学パラメータを保持する。
    const double focalLength = 0.05;       // 焦点距離 [m]
    Eigen::VectorXd focusDistance(2);      // 各画像の合焦距離 [m]
    focusDistance << 1.0, 5.0;
    const double apertureDiameter = 0.01;  // レンズ開口径 [m]
    const double pixelSize = 0.000005;     // ピクセルの実寸幅 [m/pixel]
    const FocalStack focalStack(imgs, focalLength, focusDistance,
                                apertureDiameter, pixelSize);
    depthFromDefocusDefaults::maxKernelSize = 3;
    depthFromDefocusDefaults::mu = 0.5;

    // 対象関数を呼び出し、戻り値を定義順に受け取る。
    const auto [depthMap, AIFImage] = depthFromDefocus(focalStack);

    // 各出力の形状と要素を表示する。
    std::cout << "depthMap (" << depthMap.rows() << ", "
              << depthMap.cols() << "):\n" << depthMap << "\n\n";
    std::cout << "AIFImage (" << AIFImage.dimension(0) << ", "
              << AIFImage.dimension(1) << ", " << AIFImage.dimension(2)
              << "):\n";
    for (Eigen::Index c = 0; c < AIFImage.dimension(0); ++c) {
        std::cout << "C=" << c << '\n';
        for (Eigen::Index y = 0; y < AIFImage.dimension(1); ++y) {
            for (Eigen::Index x = 0; x < AIFImage.dimension(2); ++x) {
                if (x > 0) std::cout << ' ';
                std::cout << AIFImage(c, y, x);
            }
            std::cout << '\n';
        }
    }
    return 0;
}
