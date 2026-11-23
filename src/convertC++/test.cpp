#include <iostream>

#include "include/depthFromDefocus.hpp"

int main() {
    // 焦点スタック画像: (K, C, H, W) = (2, 2, 3, 3)、画素値は0〜255。
    Eigen::Tensor<double, 4> img(2, 2, 3, 3);
    img.setValues({
        {
            {{1, 2, 3}, {4, 5, 6}, {7, 8, 9}},
            {{10, 11, 12}, {13, 14, 15}, {16, 17, 18}}
        },
        {
            {{19, 20, 21}, {22, 23, 24}, {25, 26, 27}},
            {{28, 29, 30}, {31, 32, 33}, {34, 35, 36}}
        }
    });

    // 撮影時の光学パラメータを用意する。
    const double focalLength = 0.05;       // 焦点距離 [m]
    Eigen::VectorXd focusDistance(2);      // 各画像の合焦距離 [m]、Kと同じ2要素
    focusDistance << 1.0, 2.0;
    const double apertureDiameter = 0.01;  // レンズ開口径 [m]
    const double pixelSize = 0.000005;     // ピクセルの実寸幅 [m/pixel]

    // 用意した画像と光学パラメータを渡し、焦点スタックのインスタンスを作成する。
    FocalStack focalStack(img, focalLength, focusDistance, apertureDiameter, pixelSize);

    // imgは画像ごと・チャネルごとの行列として全要素を表示する。
    std::cout << "img (K, C, H, W) = (" << focalStack.img.dimension(0)
              << ", " << focalStack.img.dimension(1)
              << ", " << focalStack.img.dimension(2)
              << ", " << focalStack.img.dimension(3) << ")\n";
    for (Eigen::Index k = 0; k < focalStack.img.dimension(0); ++k) {
        Eigen::Tensor<double, 3> image = focalStack.img.chip(k, 0);
        for (Eigen::Index c = 0; c < focalStack.img.dimension(1); ++c) {
            Eigen::Tensor<double, 2> matrix = image.chip(c, 0);
            std::cout << "K=" << k << ", C=" << c << '\n' << matrix << "\n\n";
        }
    }

    // 連結画像と、保存された全光学パラメータ・高さ・幅を表示する。
    std::cout << "allImg (C, K*H*W) = (" << focalStack.allImg.rows()
              << ", " << focalStack.allImg.cols() << ")\n"
              << focalStack.allImg << "\n\n";
    std::cout << "focalLength [m]: " << focalStack.focalLength << '\n';
    std::cout << "focusDistance [m]:\n" << focalStack.focusDistance << '\n';
    std::cout << "apertureDiameter [m]: " << focalStack.apertureDiameter << '\n';
    std::cout << "pixelSize [m/pixel]: " << focalStack.pixelSize << '\n';
    std::cout << "imageHeight [pixel]: " << focalStack.imageHeight << '\n';
    std::cout << "imageWidth [pixel]: " << focalStack.imageWidth << '\n';

    return 0;
}
