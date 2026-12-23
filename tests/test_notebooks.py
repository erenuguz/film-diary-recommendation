from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


class NotebookTests(unittest.TestCase):
    def test_ordered_notebooks_run_with_fresh_namespaces(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "src" / "film_diary_recommendation").mkdir(parents=True)
            (root / "pyproject.toml").write_text("# Test workspace", encoding="utf-8")
            shutil.copytree(ROOT / "results" / "historical", root / "results" / "historical")
            data = root / "data" / "ml-1m"
            data.mkdir(parents=True)
            ratings = "\n".join(
                f"{u}::{i}::{1 + (u + i) % 5}::{1000 + i}"
                for u in range(1, 5) for i in range(1, 61)
            ) + "\n"
            (data / "ratings.dat").write_text(ratings, encoding="utf-8")
            (data / "movies.dat").write_text("\n".join(
                f"{i}::Film {i} (2000)::Drama" for i in range(1, 66)
            ) + "\n", encoding="latin-1")
            initial_model = selected_model = None
            saved_cwd = Path.cwd()
            try:
                os.chdir(root)
                for filename in ["01_bireysel_oneri.ipynb", "02_siralama_ve_referans.ipynb",
                                 "03_boyut_deneyleri.ipynb", "04_test_ve_oneri.ipynb"]:
                    notebook = json.loads((ROOT / "notebooks" / "collaborative" / filename).read_text(encoding="utf-8"))
                    namespace = {"display": lambda *args, **kwargs: None}
                    for number, cell in enumerate(notebook["cells"]):
                        if cell["cell_type"] != "code":
                            continue
                        source = "".join(cell["source"])
                        source = source.replace("EGITIMI_CALISTIR = False", "EGITIMI_CALISTIR = True")
                        source = source.replace("TESTI_CALISTIR = False", "TESTI_CALISTIR = True")
                        if filename.startswith("02"):
                            source = source.replace("MODEL_KLASORU = None", f"MODEL_KLASORU = Path({str(initial_model)!r})")
                        if filename.startswith("04"):
                            source = source.replace('MODEL_KLASORU = MODELS_DIR / "mf_16_boyut_epoch_25"',
                                                    f"MODEL_KLASORU = Path({str(selected_model)!r})")
                        with redirect_stdout(io.StringIO()):
                            exec(compile(source, f"{filename}:cell{number + 1}", "exec"), namespace)
                        if "from film_diary_recommendation.config import" in source:
                            namespace.update(DATA_DIR=data, MODELS_DIR=root / "models",
                                             RESULTS_DIR=root / "results" / "runs")
                    if filename.startswith("01"):
                        initial_model = namespace["ilk_model_klasoru"]
                        self.assertTrue((initial_model / "parametreler.npz").is_file())
                    elif filename.startswith("02"):
                        self.assertEqual(len(namespace["sonuclar"]), 3)
                    elif filename.startswith("03"):
                        self.assertEqual(set(namespace["boyut_deneyleri"]), {4, 8, 16})
                        selected_model = namespace["model_yollari"][namespace["secilen_boyut"]]
                    else:
                        self.assertEqual(len(namespace["test_siralama_sonuclari"]), 2)
                        self.assertTrue((namespace["sonuc_klasoru"] / "protokol.json").is_file())
            finally:
                os.chdir(saved_cwd)


if __name__ == "__main__":
    unittest.main()

