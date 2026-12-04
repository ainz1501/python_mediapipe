"""実行方法: .venv/bin/python このファイル.py <ビルド済み実行ファイル>。"""

import json
from pathlib import Path
import subprocess
import sys
import tempfile

from PIL import Image


# 実装ファイル内の設定と同じ相対パスへ、各ケースの入力を準備する。
INPUT_DIRECTORY = Path("data/inputs/focalStacks/focusRange_1.00-1.40m_step_0.10m")


def run_tests(binary):
    project = Path(__file__).resolve().parents[3]
    test_root = project / "data" / "test_results" / "evaluateDepthFromDefocusAccuracy"
    test_root.mkdir(parents=True, exist_ok=True)
    passed = {"個別テスト": 0, "統合テスト": 0, "異常系テスト": 0}
    totals = {"個別テスト": 0, "統合テスト": 1, "異常系テスト": 5}
    params = dict(focalLength=0.0625, focusDistance=[1.0, 2.0],
                  apertureDiameter=0.125, pixelSize=0.0000152587890625)
    with tempfile.TemporaryDirectory(prefix="inputs_", dir=test_root) as temporary:
        root = Path(temporary)
        # 入力準備: 実写データに触れず、ケースごとの作業ディレクトリに既知の入力を作成する。
        for name in ("normal", "missing", "empty", "no_params", "mismatch", "bad_json"):
            work = root / name
            work.mkdir()
            if name == "missing":
                continue
            directory = work / INPUT_DIRECTORY
            directory.mkdir(parents=True)
            if name != "empty":
                # 2行2列の既知画像。作成順と辞書順を逆にして画像名の順序も確認する。
                image = Image.new("RGB", (2, 2), (10, 20, 30))
                for filename in ("z.JPG", "a.JPG"):
                    image.save(directory / filename, format="JPEG")
            if name != "no_params":
                case_params = dict(params)
                if name == "mismatch":
                    case_params["focusDistance"] = [1.0]
                contents = "invalid json" if name == "bad_json" else json.dumps(case_params)
                (directory / "params.json").write_text(contents, encoding="utf-8")

        # [統合テスト 1] main(): ファイル内設定を用い、引数なしで画像と全光学値を取得する。
        # 期待結果: shape・全光学値・辞書順の画像と合焦距離の対応を文字列全体で比較する。
        expected_stdout = (
            "画像shape (K, C, H, W): (2, 3, 2, 2)\n"
            "焦点距離 [m]: 0.0625\n"
            "開口径 [m]: 0.125\n"
            "画素幅 [m/pixel]: 1.52587890625e-05\n"
            "画像: a.JPG, 合焦距離 [m]: 1\n"
            "画像: z.JPG, 合焦距離 [m]: 2\n"
        )
        cases = [("統合テスト", 1, "引数なしで画像・光学値を読み込む", "normal",
                  (0, expected_stdout, ""))]
        # [異常系テスト 1] main(): 設定された相対パスにディレクトリがない場合を確認する。
        cases.append(("異常系テスト", 1, "ディレクトリなし", "missing",
                      (1, "", f"読み込みエラー: 画像ディレクトリを開けません: {INPUT_DIRECTORY}\n")))
        # [異常系テスト 2] main(): 対象画像のないディレクトリを入力する。
        cases.append(("異常系テスト", 2, "対象画像なし", "empty",
                      (1, "", "読み込みエラー: 指定した拡張子の画像がありません: jpg\n")))
        # [異常系テスト 3] main(): 画像のみ存在し、params.jsonがない場合を確認する。
        cases.append(("異常系テスト", 3, "params.jsonなし", "no_params",
                      (1, "", f"読み込みエラー: 光学パラメータファイルを読み込めません: {INPUT_DIRECTORY / 'params.json'}\n")))
        # [異常系テスト 4] main(): 正常なJSONの合焦距離の要素数だけを不正にする。
        cases.append(("異常系テスト", 4, "画像枚数と合焦距離の要素数不一致", "mismatch",
                      (1, "", "読み込みエラー: 画像枚数と合焦距離の要素数が一致しません\n")))
        # [異常系テスト 5] main(): 不正なJSONで既存Inputの例外を確認する。
        cases.append(("異常系テスト", 5, "不正なJSON", "bad_json",
                      (1, "", f"読み込みエラー: 光学パラメータのJSONが不正です: {INPUT_DIRECTORY / 'params.json'}\n")))

        for kind, number, name, case_directory, expected in cases:
            command = [str(binary)]
            work = root / case_directory
            case_params = dict(params)
            if case_directory == "mismatch":
                case_params["focusDistance"] = [1.0]
            json_input = {"no_params": "なし", "bad_json": "invalid json"}.get(case_directory, case_params)
            images_input = "なし" if case_directory in ("missing", "empty") else "RGB 2×2 JPEG: a.JPG, z.JPG"
            print(f"[{kind} {number}] {name}", flush=True)
            print("対象関数: main()")
            print("テスト内容の概要: 実行ファイルを引数なしで実行し、終了コードと全出力を比較する")
            print(f"入力: 引数なし, 作業ディレクトリ={work}, 画像={images_input}, JSON={json_input!r}")
            print(f"実行したコード: subprocess.run({command!r}, cwd={str(work)!r}, capture_output=True, text=True)")
            print("期待条件: (終了コード, 標準出力, 標準エラー)が期待値と完全一致")
            print(f"期待出力: {expected!r}", flush=True)
            # 対象の実行: 各ケースの入力をそのまま実装へ渡し、実装や戻り値は差し替えない。
            result = subprocess.run(command, cwd=work, capture_output=True, text=True)
            actual = (result.returncode, result.stdout, result.stderr)
            print(f"実際の出力: {actual!r}")
            # 期待結果との比較: エラー時に後続表示が実行されないことも確認する。
            success = actual == expected
            print("期待出力との比較: " + ("一致" if success else "不一致"))
            print("判定: " + ("合格" if success else "不合格"), flush=True)
            if not success:
                print("最初の不合格により停止。後続ケースは未実行。")
                break
            passed[kind] += 1

    for kind in totals:
        print(f"{kind}: {passed[kind]}/{totals[kind]}件合格")
    print(f"全体: {sum(passed.values())}/{sum(totals.values())}件合格")
    return 0 if passed == totals else 1


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("使用方法: .venv/bin/python evaluateDepthFromDefocusAccuracyTest.py <実行ファイル>")
    raise SystemExit(run_tests(Path(sys.argv[1]).resolve()))
