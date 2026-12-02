import importlib.util
import subprocess
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "mutants.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("mutants_script", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_failure_log_hides_machine_specific_paths() -> None:
    folder = "/private/var/folders/ab/cd_ef/T/pytest-of-alice/pytest-3/t0"
    result = subprocess.CompletedProcess(
        args=[], returncode=1, stdout=f"tmp_path = PosixPath('{folder}')\n", stderr=""
    )
    text = _load_script()._pytest_output(result)
    assert text == "tmp_path = PosixPath('/tmp/pytest-of-user/pytest-3/t0')\n"


def test_failure_log_hides_the_temp_folder_of_tracebacks() -> None:
    folder = "/var/folders/ab/cd_ef/T/diffplace_mut_x1/src/diffplace/sa.py"
    result = subprocess.CompletedProcess(
        args=[], returncode=1, stdout=f"{folder}:105: IndexError\n", stderr=""
    )
    text = _load_script()._pytest_output(result)
    assert text == "/tmp/diffplace_mut_x1/src/diffplace/sa.py:105: IndexError\n"
