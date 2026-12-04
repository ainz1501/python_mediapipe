"""実行方法: .venv/bin/python このファイル.py <ビルド済み実行ファイル>。"""

import json
from pathlib import Path
import subprocess
import sys
import tempfile

from PIL import Image


INPUT_DIRECTORY = Path("data/inputs/focalStacks/focusRange_1.00-1.40m_step_0.10m")
OUTPUT_DIRECTORY = Path("data/outputs/evaluation/evaluateDepthFromDefocusAccuracy")


def run_tests(binary):
    project = Path(__file__).resolve().parents[3]
    test_root = project / "data" / "test_results" / "evaluateDepthFromDefocusAccuracy"
    test_root.mkdir(parents=True, exist_ok=True)
    passed = {"統合テスト": 0, "異常系テスト": 0}
    totals = {"統合テスト": 2, "異常系テスト": 6}
    # 入力準備: 画像は2×2、光学値は既存推定処理の前提条件を満たす既知値を使用する。
    params = dict(focalLength=0.05, focusDistance=[1.0, 2.0], apertureDiameter=0.01, pixelSize=1.0)
    png_info = {"format": "PNG", "mode": "RGB", "size": (2, 2)}
    first_names = ["AIFImage_0001.png", "depthColor_0001.png"]
    second_names = first_names + ["AIFImage_0002.png", "depthColor_0002.png"]
    with tempfile.TemporaryDirectory(prefix="inputs_", dir=test_root) as temporary:
        root = Path(temporary)
        for name in ("normal", "missing", "empty", "no_params", "mismatch", "bad_json", "output_file"):
            work = root / name
            work.mkdir()
            if name == "missing":
                continue
            directory = work / INPUT_DIRECTORY
            directory.mkdir(parents=True)
            if name != "empty":
                for filename in ("z.JPG", "a.JPG"):
                    Image.new("RGB", (2, 2), (10, 20, 30)).save(directory / filename, format="JPEG")
            if name != "no_params":
                case_params = dict(params)
                if name == "mismatch":
                    case_params["focusDistance"] = [1.0]
                contents = "invalid json" if name == "bad_json" else json.dumps(case_params)
                (directory / "params.json").write_text(contents, encoding="utf-8")
            if name == "output_file":
                output = work / OUTPUT_DIRECTORY
                output.parent.mkdir(parents=True)
                output.write_bytes(b"existing output file")

        # [統合テスト 1] main(): 実読み込み・実推定・実保存を引数なしで実行する。
        cases = [("統合テスト", 1, "読み込みからPNG2枚の保存", "normal", 0, "", first_names)]
        # [統合テスト 2] main(): 同じ出力先へ再実行し、次の連番と既存画像保持を確認する。
        cases.append(("統合テスト", 2, "再実行の連番と非上書き", "normal", 0, "", second_names))
        # [異常系テスト 1] main(): 入力ディレクトリがない場合を確認する。
        cases.append(("異常系テスト", 1, "ディレクトリなし", "missing", 1,
                      f"画像ディレクトリを開けません: {INPUT_DIRECTORY}", []))
        # [異常系テスト 2] main(): 対象画像がない場合を確認する。
        cases.append(("異常系テスト", 2, "対象画像なし", "empty", 1,
                      "指定した拡張子の画像がありません: jpg", []))
        # [異常系テスト 3] main(): 光学パラメータファイルがない場合を確認する。
        cases.append(("異常系テスト", 3, "params.jsonなし", "no_params", 1,
                      f"光学パラメータファイルを読み込めません: {INPUT_DIRECTORY / 'params.json'}", []))
        # [異常系テスト 4] main(): 合焦距離の要素数だけを不正にする。
        cases.append(("異常系テスト", 4, "合焦距離の要素数不一致", "mismatch", 1,
                      "画像枚数と合焦距離の要素数が一致しません", []))
        # [異常系テスト 5] main(): 不正なJSONを入力する。
        cases.append(("異常系テスト", 5, "不正なJSON", "bad_json", 1,
                      f"光学パラメータのJSONが不正です: {INPUT_DIRECTORY / 'params.json'}", []))
        # [異常系テスト 6] main(): 保存先に通常ファイルを置き、保存エラーの伝播を確認する。
        cases.append(("異常系テスト", 6, "保存先が通常ファイル", "output_file", 1,
                      f"保存ディレクトリを使用できません: {OUTPUT_DIRECTORY}", []))

        for kind, number, title, directory_name, code, error, names in cases:
            work = root / directory_name
            output = work / OUTPUT_DIRECTORY
            # 比較用準備: 既存画像・既存ファイルと入力データをバイト列で記録する。
            previous = {path.name: path.read_bytes() for path in output.iterdir()} if output.is_dir() else {}
            previous_file = output.read_bytes() if output.is_file() else None
            input_dir = work / INPUT_DIRECTORY
            input_before = {path.name: path.read_bytes() for path in input_dir.iterdir()} if input_dir.exists() else {}
            expected = {"returncode": code, "stderr": f"評価処理エラー: {error}\n" if error else "",
                        "images": {name: png_info for name in sorted(names)},
                        "existing_files_unchanged": True, "inputs_unchanged": True,
                        "output_exists": code == 0 or directory_name == "output_file"}
            case_params = dict(params)
            if directory_name == "mismatch":
                case_params["focusDistance"] = [1.0]
            json_input = {"missing": "なし", "no_params": "なし", "bad_json": "invalid json"}.get(directory_name, case_params)
            jpeg_input = "なし" if directory_name in ("missing", "empty") else "2×2 RGB=(10,20,30)のJPEG画像2枚"
            print(f"[{kind} {number}] {title}", flush=True)
            print("対象関数: main()")
            print("テスト内容の概要: 実行ファイルを引数なしで実行し、終了・PNG形式・サイズ・非上書きを確認する")
            print(f"入力: cwd={work}, JPEG={jpeg_input}, JSON={json_input!r}, ケース={directory_name}")
            print(f"実行したコード: subprocess.run([{str(binary)!r}], cwd={str(work)!r}, capture_output=True, text=True)")
            print("期待条件: 終了コード・標準エラー・PNG2枚の追加と連番・既存ファイルと入力の保持")
            print(f"期待出力: {expected!r}", flush=True)
            # 対象の実行: 実装の差し替えや引数・推定結果の書き換えは行わない。
            result = subprocess.run([str(binary)], cwd=work, capture_output=True, text=True)
            images = {}
            if output.is_dir():
                for path in sorted(output.iterdir()):
                    with Image.open(path) as image:
                        image.load()
                        images[path.name] = {"format": image.format, "mode": image.mode, "size": image.size}
            input_after = {path.name: path.read_bytes() for path in input_dir.iterdir()} if input_dir.exists() else {}
            retained = all((output / name).is_file() and (output / name).read_bytes() == value
                           for name, value in previous.items())
            if previous_file is not None:
                retained = retained and output.is_file() and output.read_bytes() == previous_file
            actual = {"returncode": result.returncode, "stderr": result.stderr, "images": images,
                      "existing_files_unchanged": retained, "inputs_unchanged": input_before == input_after,
                      "output_exists": output.exists()}
            print(f"実際の出力: {actual!r}")
            print(f"実際の標準出力（既存モジュールの進捗表示）: {result.stdout!r}")
            # 期待結果との比較: 進捗表示は合否に使用せず、実際に保存された画像を検証する。
            success = actual == expected
            print("期待出力との比較: " + ("一致" if success else "不一致"))
            print("判定: " + ("合格" if success else "不合格"), flush=True)
            if not success:
                print("最初の不合格で停止。後続ケースは未実行。")
                break
            passed[kind] += 1

    print("個別テスト: 0/0件合格（C++専用テストで別途確認）")
    for kind in totals:
        print(f"{kind}: {passed[kind]}/{totals[kind]}件合格")
    print(f"全体: {sum(passed.values())}/{sum(totals.values())}件合格")
    return 0 if passed == totals else 1


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("使用方法: .venv/bin/python evaluateDepthFromDefocusAccuracyTest.py <実行ファイル>")
    raise SystemExit(run_tests(Path(sys.argv[1]).resolve()))
