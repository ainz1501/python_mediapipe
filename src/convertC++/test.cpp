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

    return 0;
}
