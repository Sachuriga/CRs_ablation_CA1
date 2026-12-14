"""Rules of this repository, as tests.

The forbidden strings are assembled from pieces so that this file passes its own rules.
"""
import ast
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
PACKAGES = {"cr_ca1_analysis", "cr_ca1_figures"}
UNTRACKED_DIRS = {".git", ".venv", "venv", "__pycache__", ".pytest_cache", ".ruff_cache", "build",
                  "dist"}
REVIEW_WORDING = re.compile(
    r"reviewer|response letter|response-letter|response to (the )?review|\brevision\b|\brevised\b|rebuttal|resubmi"
    r"|point-by-point|\bR[1-9]\.[0-9]|\bR[1-9] (minor|major)\b|\bFig\.? ?R[0-9]", re.I)
# Names of writing and coding tools, and the vocabulary of working sessions (pieces, see the docstring).
TOOL_WORDING = re.compile(
    "|".join([
        "gem" + "ini", "anti" + "gravity", "clau" + "de", "anth" + "ropic", "chat" + "gpt", "open" + "ai",
        "co" + "pilot", "cur" + "sor ai", r"\bL" + r"LMs?\b", "language " + "model", r"\bcode" + "x\\b",
        "au" + "dit", "foren" + "sic", r"\bscr" + r"atch\b", r"\bbatch ?[0-9]", "pre_" + "schomburg", r"\.back" + "up",
    ]), re.I)
# Upper case only: the two-letter abbreviation, and the words for an automated helper.
TOOL_WORDING_CASED = re.compile(r"\bA" + r"I\b|\bAI[- ](tool|assist|generated)|\b[Aa]ssist" + r"ant\b|\b[Aa]ge" + r"nt\b")
BINARY_SUFFIXES = {".pyc", ".pyo"}
# fig3, suppfig5, and the modules for some panels of a figure: suppfig3_cd, suppfig5_ls
FIGURE_MODULE = re.compile(r"^(supp)?fig\d+(_[a-z]+)?$")


def _tracked_files():
    """Files tracked by git; without git, every file outside caches and environments."""
    try:
        listing = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True)
        names = [n for n in listing.stdout.decode("utf-8").split("\0") if n]
        if names:
            # a file removed from the work tree but not yet from the index is not checked
            return sorted(ROOT / n for n in names if (ROOT / n).is_file())
    except (OSError, subprocess.CalledProcessError):
        pass
    found = []
    for path in ROOT.rglob("*"):
        parts = set(path.relative_to(ROOT).parts)
        if parts & UNTRACKED_DIRS or any(p.endswith(".egg-info") for p in parts):
            continue
        if path.is_file() and path.name != "paths.json":
            found.append(path)
    return sorted(found)


FILES = _tracked_files()


NOT_TEXT = []


def _text_files():
    out = []
    for path in FILES:
        if path.suffix in BINARY_SUFFIXES:
            continue
        try:
            out.append((path, path.read_text(encoding="utf-8")))
        except UnicodeDecodeError:
            NOT_TEXT.append(str(path.relative_to(ROOT)))
    return out


TEXTS = _text_files()


def test_every_file_is_utf8_text():
    assert NOT_TEXT == []


def _rel(path):
    return str(path.relative_to(ROOT))


def _hits(pattern, flags=0):
    regex = re.compile(pattern, flags)
    found = []
    for path, text in TEXTS:
        for number, line in enumerate(text.splitlines(), 1):
            if regex.search(line):
                found.append(f"{_rel(path)}:{number}: {line.strip()[:120]}")
    return found


def test_src_holds_exactly_the_two_packages():
    tracked = {p.relative_to(SRC).parts[0] for p in FILES if SRC in p.parents}
    assert tracked == PACKAGES
    # on disk, only what git ignores may sit next to the two packages
    ignored = {"__pycache__", ".DS_Store"}
    on_disk = {p.name for p in SRC.iterdir() if not p.name.endswith(".egg-info") and p.name not in ignored}
    assert on_disk == PACKAGES
    for package in PACKAGES:
        assert (SRC / package / "__init__.py").is_file()


def test_every_file_under_src_is_tracked():
    """A package folder caught by .gitignore exists here and is missing from a clone."""
    try:
        listing = subprocess.run(["git", "ls-files", "-z", "src"], cwd=ROOT, capture_output=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("not a git work tree")
    tracked = {n for n in listing.stdout.decode("utf-8").split("\0") if n}
    if not tracked:
        pytest.skip("not a git work tree")
    on_disk = {p.relative_to(ROOT).as_posix() for p in SRC.rglob("*")
               if p.is_file() and "__pycache__" not in p.parts and p.suffix not in BINARY_SUFFIXES
               and not any(part.endswith(".egg-info") for part in p.parts)  # written by pip install -e
               and p.name not in (".DS_Store", "Thumbs.db")}  # files the operating system leaves behind
    assert sorted(on_disk - tracked) == []


def test_no_wording_from_the_review_process():
    hits = []
    for path, text in TEXTS:
        if path == Path(__file__).resolve():
            continue
        for number, line in enumerate(text.splitlines(), 1):
            if REVIEW_WORDING.search(line):
                hits.append(f"{path.relative_to(ROOT)}:{number}")
    assert hits == []


def test_no_wording_from_tools_or_working_sessions():
    """No name of a writing or coding tool and no vocabulary of a working session, in any text file."""
    hits = []
    for path, text in TEXTS:
        if path == Path(__file__).resolve():
            continue
        for number, line in enumerate(text.splitlines(), 1):
            if TOOL_WORDING.search(line) or TOOL_WORDING_CASED.search(line):
                hits.append(f"{path.relative_to(ROOT)}:{number}: {line.strip()[:100]}")
    assert hits == []


def test_no_code_for_documents_of_the_manuscript():
    """No module reads or writes Word documents or spreadsheets of the manuscript."""
    pattern = re.compile(r"\.docx|python-docx|\bdocx\b|lxml|zipfile|load_workbook|Statistics_PLOS|PyPDF2\.PdfMerger")
    hits = []
    for path, text in TEXTS:
        if path.suffix != ".py" or path == Path(__file__).resolve():
            continue
        for number, line in enumerate(text.splitlines(), 1):
            if pattern.search(line):
                hits.append(f"{path.relative_to(ROOT)}:{number}: {line.strip()[:100]}")
    assert hits == []


def test_no_notebooks():
    assert [_rel(p) for p in FILES if p.suffix == ".ipynb"] == []


def test_no_cjk_characters():
    # CJK radicals to unified ideographs, compatibility ideographs, CJK punctuation, full-width forms
    assert _hits("[\u2e80-\u9fff\uf900-\ufaff\u3000-\u303f\uff00-\uffef]") == []


ABSOLUTE_PATHS = [
    "/" + "Users" + "/",
    "/" + "home" + "/",
    "/" + "Volumes" + "/",
    "/" + "tmp" + "/",
    "/" + "mnt" + "/",
    "/" + "opt" + "/",
    "/" + "srv" + "/",
    "/" + "media" + "/",
    "/" + "cluster" + "/",
    "/" + "root" + "/",
    "~" + "/",
    # Windows drive letter followed by a separator (a URL scheme such as https does not match)
    r"(?<![A-Za-z0-9])[A-Za-z]:[\\/](?!/)",
    # UNC shares (two backslashes, server, backslash, share)
    r"\\\\[A-Za-z0-9_.-]+\\[A-Za-z0-9_$.-]+",
]


@pytest.mark.parametrize("pattern", ABSOLUTE_PATHS)
def test_no_absolute_path(pattern):
    assert _hits(pattern) == []


# host, share, code-folder and user-folder names found in the source of this repository
MACHINE_NAMES = [
    "cr" + "hip",
    "nt" + "nu",
    "id" + "un_",
    "sachuriga" + "_python",
    "quattrocolo" + "-nwb",
    "quattrocolo" + "/",
    "kavili" + "_jc",
    "desktop" + "/",
    "back_up4" + "_cr",
    "dizzi" + "lilier",
]


@pytest.mark.parametrize("name", MACHINE_NAMES)
def test_no_machine_or_share_name(name):
    assert _hits(re.escape(name), re.IGNORECASE) == []


FORBIDDEN_NAMES = [
    r"^notes\.md$", r"^comment\.md$", r"^FigR", r"^response_to_reviewers", r"BACKUP", r"^\.DS_Store$",
    r"^Thumbs\.db$",
]
FORBIDDEN_DIRS = {".ipynb_checkpoints"}
FORBIDDEN_SUFFIXES = {
    # rendered figures and images
    ".png", ".pdf", ".gif", ".jpg", ".jpeg", ".svg", ".eps", ".tif", ".tiff", ".bmp",
    # data and caches
    ".npy", ".npz", ".pkl", ".pickle", ".mat", ".h5", ".hdf5", ".nwb", ".dat", ".bin", ".csv",
    ".tsv", ".xlsx", ".xls", ".avi", ".mp4", ".zip", ".stl",
}


def test_no_forbidden_file():
    bad = []
    for path in FILES:
        rel = path.relative_to(ROOT)
        if any(re.search(p, path.name, re.IGNORECASE) for p in FORBIDDEN_NAMES):
            bad.append(str(rel))
        if set(rel.parts) & FORBIDDEN_DIRS:
            bad.append(str(rel))
        if path.suffix.lower() in FORBIDDEN_SUFFIXES:
            bad.append(str(rel))
        if path.stat().st_size == 0:
            bad.append(f"{rel} (empty file)")
    assert bad == []


# What may be tracked: these kinds of file, and these entries at the top of the repository.
TRACKED_SUFFIXES = {".py", ".md", ".toml", ".yml", ".json", ".prb", ".cff"}
TRACKED_WITHOUT_SUFFIX = {"LICENSE", ".gitignore"}
TOP_LEVEL = {".github", ".gitignore", "CITATION.cff", "LICENSE", "README.md", "paths.example.json",
             "pyproject.toml", "src", "tests"}
ONLY_HERE = {  # kinds of file with one allowed place
    ".md": {"README.md"},
    ".json": {"paths.example.json"},
    ".cff": {"CITATION.cff"},
    ".toml": {"pyproject.toml"},
    ".yml": {".github/workflows/ci.yml"},
    ".prb": {"src/cr_ca1_analysis/data/ASSY-236-F.prb"},
}


def test_only_listed_kinds_of_file_are_tracked():
    bad = []
    for path in FILES:
        rel = path.relative_to(ROOT)
        if rel.parts[0] not in TOP_LEVEL:
            bad.append(f"{rel} (top-level entry)")
        elif path.suffix not in TRACKED_SUFFIXES and path.name not in TRACKED_WITHOUT_SUFFIX:
            bad.append(f"{rel} (kind of file)")
        elif path.suffix in ONLY_HERE and rel.as_posix() not in ONLY_HERE[path.suffix]:
            bad.append(f"{rel} (place)")
        elif rel.parts[0] == "tests" and not re.fullmatch(r"test_\w+\.py", path.name):
            bad.append(f"{rel} (not a test module)")
    assert bad == []


def test_licence_and_author():
    lines = (ROOT / "LICENSE").read_text(encoding="utf-8").splitlines()
    assert lines[0] == "MIT License"
    assert lines[2] == "Copyright (c) 2024 Sachuriga"
    assert [line for line in lines if line.startswith("Copyright")] == [lines[2]]
    project = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'license = { file = "LICENSE" }' in project
    assert 'authors = [{ name = "Sachuriga" }]' in project
    assert "MIT, see `LICENSE`." in (ROOT / "README.md").read_text(encoding="utf-8")


# Characters outside ASCII that the text uses: dashes, signs, Greek letters of units and bands,
# and the letters of a place name.
OTHER_CHARACTERS = set("—–−’±°×≥πγβμµæø")


def test_no_other_script_or_symbol():
    hits = []
    for path, text in TEXTS:
        for number, line in enumerate(text.splitlines(), 1):
            if any(ord(c) > 127 and c not in OTHER_CHARACTERS for c in line):
                hits.append(f"{_rel(path)}:{number}")
    assert hits == []


# The one address is part of the copyright notice of the circular statistics in place_fields.
KNOWN_ADDRESSES = {"berens" + "@" + "tuebingen.mpg.de"}


def test_no_mail_address():
    hits = []
    for path, text in TEXTS:
        for number, line in enumerate(text.splitlines(), 1):
            for address in re.findall(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+", line):
                if address not in KNOWN_ADDRESSES:
                    hits.append(f"{_rel(path)}:{number}")
    assert hits == []


def _module_files(package):
    return {f"{package}.{path.stem}": path for path in sorted((SRC / package).glob("*.py"))
            if path.stem != "__init__"}


def _figure_modules():
    return {name: path for name, path in _module_files("cr_ca1_figures").items()
            if FIGURE_MODULE.match(path.stem)}


def _tree(path):
    return ast.parse(path.read_text(encoding="utf-8"))


def _steps(path):
    """The steps a module of cr_ca1_analysis declares in STEPS; None when it declares none."""
    for node in _tree(path).body:
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "STEPS":
            return tuple(ast.literal_eval(node.value))
    return None


def _is_guard(node):
    return isinstance(node, ast.If) and "__name__" in ast.dump(node.test)


def _is_constant(node):
    """An assignment of literals; the only calls allowed build a path or a range and touch nothing."""
    if not isinstance(node, ast.Assign):
        return False
    builders = re.compile(
        r"^((repo_)?paths\.(data|project|output|temp|probe_file)|os\.path\.join|dict|np\.arange)$")
    return all(builders.match(ast.unparse(call.func))
               for call in ast.walk(node.value) if isinstance(call, ast.Call))


def _runs_on_import(path):
    """Line numbers of the statements of a module that do more than define."""
    lines = []
    for node in _tree(path).body:
        is_docstring = isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
        if not (is_docstring or _is_guard(node) or _is_constant(node) or isinstance(
                node, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.ClassDef))):
            lines.append(node.lineno)
    return lines


def test_both_packages_are_flat():
    for package in sorted(PACKAGES):
        folders = {p.relative_to(SRC / package).parts[0] for p in FILES
                   if SRC / package in p.parents and p.parent != SRC / package}
        assert folders == ({"data"} if package == "cr_ca1_analysis" else set()), package
    assert len(_module_files("cr_ca1_analysis")) <= 12
    assert set(_module_files("cr_ca1_figures")) == set(_figure_modules())


def test_no_module_runs_anything_on_import():
    for package in sorted(PACKAGES):
        for path in sorted((SRC / package).glob("*.py")):
            assert _runs_on_import(path) == [], f"{_rel(path)} runs on import"


def test_figure_modules_define_main():
    modules = _figure_modules()
    assert modules, "no figure module found"
    for dotted, path in modules.items():
        body = _tree(path).body
        assert "main" in [n.name for n in body if isinstance(n, ast.FunctionDef)], f"{dotted} defines no main()"
        assert _is_guard(body[-1]) and ast.unparse(body[-1].body) == "main()", (
            f"{dotted} cannot be run with python -m"
        )


def test_analysis_modules_define_their_steps():
    """Each module lists its steps, has run_<step>() for each, and ends by handing over to the command line."""
    modules = _module_files("cr_ca1_analysis")
    assert _steps(modules.pop("cr_ca1_analysis.paths")) is None
    assert modules, "no analysis module found"
    seen = []
    for dotted, path in modules.items():
        steps = _steps(path)
        assert steps, f"{dotted} lists no steps"
        body = _tree(path).body
        functions = [n.name for n in body if isinstance(n, ast.FunctionDef)]
        assert "main" not in functions, f"{dotted} defines main()"
        for step in steps:
            assert functions.count(f"run_{step}") == 1, f"{dotted} has no single run_{step}()"
        stem = dotted.rsplit(".", 1)[1]
        assert _is_guard(body[-1]) and f"command_line({stem!r})" in ast.unparse(body[-1]), (
            f"{dotted} cannot be run with python -m"
        )
        seen.extend(steps)
    assert len(seen) == len(set(seen)), "a step name is used twice"


def test_command_line_lists_and_runs_steps(capsys, monkeypatch):
    import sys

    import cr_ca1_analysis
    from cr_ca1_analysis import statistics

    path = SRC / "cr_ca1_analysis" / "statistics.py"
    assert statistics.STEPS == _steps(path)
    assert cr_ca1_analysis.command_line("statistics", []) == 0
    listed = capsys.readouterr().out.split("steps:")[1].split()
    assert tuple(listed) == statistics.STEPS
    assert cr_ca1_analysis.command_line("statistics", ["no_such_step"]) == 2
    called = []
    monkeypatch.setattr(statistics, "run_crs_counting", lambda: called.append(list(sys.argv[1:])))
    monkeypatch.setattr(sys, "argv", ["x"])
    assert cr_ca1_analysis.command_line("statistics", ["crs_counting", "a"]) == 0
    assert called == [["a"]]


def test_pipeline_runs_without_a_step_name_and_lists_its_stages(capsys, monkeypatch):
    """`python -m cr_ca1_analysis.pipeline --list` needs no step name and no data."""
    import sys

    import cr_ca1_analysis
    from cr_ca1_analysis import pipeline

    assert pipeline.DEFAULT_STEP in pipeline.STEPS
    monkeypatch.setattr(sys, "argv", ["x"])
    assert cr_ca1_analysis.command_line("pipeline", ["--list"]) == 0
    out = capsys.readouterr().out
    numbers = [number for number, _, _, _ in pipeline.STAGES]
    assert numbers == list(range(1, len(numbers) + 1))
    for number, name, reads, writes in pipeline.STAGES:
        assert f"{number:2d}  {name}" in out and reads in out and writes in out
        assert callable(getattr(pipeline, f"stage_{name}")), f"stage {name} has no function"


# In the README a module is written `cr_ca1_figures.fig3` and a step `cr_ca1_analysis.lfp lfp`:
# what follows "python -m".
MODULE_NAME = re.compile(r"`(cr_ca1_(?:figures|analysis)\.\w+)(?: (\w+))?`")
DOTTED_BELOW_MODULE = re.compile(r"cr_ca1_(?:figures|analysis)\.\w+\.\w+")

# What the paper uses: the figure modules, the statistics, the cell counts and the conversion to NWB.
ROOTS = [
    ("cr_ca1_figures.fig3", None),
    ("cr_ca1_figures.fig4", None),
    ("cr_ca1_figures.suppfig3", None),
    ("cr_ca1_figures.suppfig4", None),
    ("cr_ca1_figures.suppfig5", None),
    ("cr_ca1_figures.suppfig5_ls", None),
    ("cr_ca1_figures.suppfig6", None),
    ("cr_ca1_analysis.statistics", "mixed_effects_stats"),
    ("cr_ca1_analysis.statistics", "speed_coding_stats"),
    ("cr_ca1_analysis.statistics", "speed_coding_stats_rows"),
    ("cr_ca1_analysis.statistics", "generate_stats_tables"),
    ("cr_ca1_analysis.statistics", "lfp_band_decomposition"),
    ("cr_ca1_analysis.statistics", "sensitivity_stats_rows"),
    ("cr_ca1_analysis.statistics", "spike_gamma_stats_rows"),
    ("cr_ca1_analysis.statistics", "crs_counting"),
    ("cr_ca1_analysis.lfp", "gamma_bands_session_a"),
    ("cr_ca1_analysis.nwb_conversion", "main_create_nwb"),
]


def _modules():
    found = {}
    for package in sorted(PACKAGES):
        found.update(_module_files(package))
    return found


def _exists(module, step, modules):
    return module in modules and (step is None or step in (_steps(modules[module]) or ()))


def _readme_section(title):
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    match = re.search(rf"^## {re.escape(title)}\n(.*?)(?=^## |\Z)", readme, re.M | re.S)
    assert match, f"README has no section {title!r}"
    return match.group(1)


def _named_in_readme():
    """Modules and steps named in the table of figures and in the list of pipeline steps."""
    figures = _readme_section("Figures and tables of the paper")
    table = "\n".join(line for line in figures.splitlines() if line.startswith("|"))
    steps = "\n".join(re.findall(r"^\d+\. .*(?:\n(?!\d+\. |\n).*)*", _readme_section("Pipeline"), re.M))
    assert table and steps, "README has no table of figures or no list of pipeline steps"
    return set(MODULE_NAME.findall(table)), set(MODULE_NAME.findall(steps))


def test_readme_names_only_what_exists():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    modules = _modules()
    named = set(MODULE_NAME.findall(readme))
    assert sorted(n for n in named if not _exists(n[0], n[1] or None, modules)) == []
    assert DOTTED_BELOW_MODULE.findall(readme) == []
    listed_figures = {m for m, _ in named if m.startswith("cr_ca1_figures.")}
    assert listed_figures == set(_figure_modules())


def test_roots_exist_and_are_in_the_readme_table():
    modules = _modules()
    in_table, _ = _named_in_readme()
    assert [root for root in ROOTS if not _exists(root[0], root[1], modules)] == []
    assert [root for root in ROOTS if (root[0], root[1] or "") not in in_table] == []


def _imports(path, modules):
    """Modules of the two packages that this module imports, anywhere in its code."""
    found = set()
    for node in ast.walk(_tree(path)):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and not node.level:
            found.add(node.module)
            found.update(f"{node.module}.{alias.name}" for alias in node.names)
    return {name for name in found if name in modules}


def test_nothing_that_the_paper_does_not_use():
    """Every step is named in the README's table of figures or list of pipeline steps, and every
    module holds such a step or is imported, directly or not, by a module that does."""
    modules = _modules()
    in_table, in_steps = _named_in_readme()
    named = in_table | in_steps
    unnamed = [f"{module} {step}" for module, path in _module_files("cr_ca1_analysis").items()
               for step in (_steps(path) or ()) if (module, step) not in named]
    assert unnamed == []
    used = set()
    queue = [module for module, _ in named if module in modules]
    while queue:
        name = queue.pop()
        if name not in used:
            used.add(name)
            queue.extend(_imports(modules[name], modules))
    assert sorted(set(modules) - used) == []


def test_every_python_file_compiles():
    for path, text in TEXTS:
        if path.suffix == ".py":
            compile(text, str(path), "exec")
