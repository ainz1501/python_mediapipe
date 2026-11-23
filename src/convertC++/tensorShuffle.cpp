#include <iostream>
#include <unsupported/Eigen/CXX11/Tensor>

int main() {
    // (C, H, W) = (2, 2, 3)の配列へ、位置を判別しやすい連番を設定する。
    Eigen::Tensor<double, 3> input(2, 2, 3);
    input.setValues({
        {{1, 2, 3}, {4, 5, 6}},
        {{7, 8, 9}, {10, 11, 12}}
    });

    // 軸を(1, 2, 0)の順に並べ、(H, W, C) = (2, 3, 2)へ変換する。
    const Eigen::array<int, 3> axes = {1, 2, 0};
    Eigen::Tensor<double, 3> output = input.shuffle(axes);

    // 変換前の全要素を、チャネルごとに添字付きで表示する。
    std::cout << "変換前: input(C, H, W) = ("
              << input.dimension(0) << ", " << input.dimension(1)
              << ", " << input.dimension(2) << ")\n";
    for (Eigen::Index c = 0; c < input.dimension(0); ++c) {
        std::cout << "チャネル c=" << c << '\n';
        for (Eigen::Index y = 0; y < input.dimension(1); ++y) {
            for (Eigen::Index x = 0; x < input.dimension(2); ++x) {
                std::cout << "input(" << c << ", " << y << ", " << x
                          << ")=" << input(c, y, x) << "  ";
            }
            std::cout << '\n';
        }
    }

    // 変換後は各画素に対応するチャネル値を並べ、全要素の添字と値を表示する。
    std::cout << "\n軸順: {1, 2, 0}\n"
              << "変換後: output(H, W, C) = ("
              << output.dimension(0) << ", " << output.dimension(1)
              << ", " << output.dimension(2) << ")\n"
              << "対応関係: output(y, x, c) = input(c, y, x)\n";
    for (Eigen::Index y = 0; y < output.dimension(0); ++y) {
        for (Eigen::Index x = 0; x < output.dimension(1); ++x) {
            for (Eigen::Index c = 0; c < output.dimension(2); ++c) {
                std::cout << "output(" << y << ", " << x << ", " << c
                          << ")=" << output(y, x, c) << "  ";
            }
            std::cout << '\n';
        }
    }
    return 0;
}
