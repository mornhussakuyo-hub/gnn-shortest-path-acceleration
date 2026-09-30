import shutil
import csv
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

from scripts.export_cpp_online_benchmark import load_frozen_selections


ROOT_DIR = Path(__file__).resolve().parents[1]


class CppOnlineBenchmarkTest(unittest.TestCase):
    def test_cpp_self_test_is_exact(self) -> None:
        if shutil.which("g++") is None:
            self.skipTest("g++ is not installed")
        with tempfile.TemporaryDirectory() as directory:
            binary = Path(directory) / "benchmark"
            subprocess.run(
                [
                    "g++",
                    "-std=c++20",
                    "-O2",
                    str(ROOT_DIR / "cpp/aic_cpp_online_benchmark.cpp"),
                    "-o",
                    str(binary),
                ],
                check=True,
                cwd=ROOT_DIR,
                capture_output=True,
                text=True,
            )
            completed = subprocess.run(
                [str(binary), "--self-test"],
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertIn("all 36 OD pairs exact", completed.stdout)
            input_path = Path(directory) / "toy.bin"
            with input_path.open("wb") as file:
                file.write(b"AICCPP1\0")
                file.write(struct.pack("<IIQ", 1, 6, 10))
                file.write(struct.pack("<6q", *range(6)))
                for node in range(5):
                    file.write(struct.pack("<IId", node, node + 1, 1.25))
                    file.write(struct.pack("<IId", node + 1, node, 1.25))
                file.write(struct.pack("<IIII", 1, 7, 4, 2))
                file.write(struct.pack("<6I", 1, 2, 3, 4, 1, 4))
                file.write(struct.pack("<IH", 1, 3) + b"toy")
                file.write(struct.pack("<III", 1, 7, 1))
                file.write(struct.pack("<H", 9) + b"current_y")
                file.write(struct.pack("<I", 36))
                for source in range(6):
                    for target in range(6):
                        file.write(struct.pack("<qII", source * 6 + target, source, target))
            summary = Path(directory) / "summary.csv"
            subprocess.run([str(binary), "--input", str(input_path), "--output", str(summary),
                            "--warmup", "0", "--repetitions", "2", "--details", "--serialize"],
                           check=True, capture_output=True, text=True)
            with summary.open() as file:
                row = next(csv.DictReader(file))
            self.assertEqual(float(row["correctness_rate"]), 1.)
            self.assertEqual(int(row["index_bytes"]), Path(str(summary) + ".toy.index.bin").stat().st_size)
            with Path(str(summary) + ".details.csv").open() as file:
                details = list(csv.DictReader(file))
            self.assertEqual(len(details), 36)
            self.assertEqual(len({r["query_id"] for r in details}), 36)

    def test_selection_loader_requires_complete_rank_order(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "selections.csv"
            path.write_text(
                "method,k,rank,region_id\n"
                "z0,2,2,12\n"
                "z0,2,1,11\n",
                encoding="utf-8",
            )
            self.assertEqual(
                load_frozen_selections((path,), methods=("z0",), k=2),
                {"z0": [11, 12]},
            )
            with self.assertRaises(ValueError):
                load_frozen_selections((path,), methods=("z0",), k=3)


if __name__ == "__main__":
    unittest.main()
