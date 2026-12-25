"""The path filters of the two live-eval workflows must cover what the evals run.

WHY THIS EXISTS:
    ``eval.yml`` (document evals) and ``deny-honesty.yml`` (Deny-honesty eval)
    make paid model calls, so each starts only when a file it executes has
    changed. A filter is a hand-written list. If a new module joins an eval's
    import chain and the list is not updated, a change to that module would skip
    the eval without any sign. These tests read the imports from the source
    (``ast``, no code is run) and fail when a file an eval executes is not
    matched by that workflow's ``paths``.

    Hermetic: no network, no model call, no YAML library (the ``paths`` block is
    read with a small line parser, so the test has no extra dependency).
"""
import ast
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
WORKFLOWS = REPO / ".github" / "workflows"

# Where each eval starts. ``evaluation.py`` is the command-line entry of both.
DOCUMENT_EVAL_ENTRY = [
    "agentforge/evaluation.py",
    "agentforge/config.py",
    "agentforge/rag/document_store.py",
    "agentforge/rag/qa.py",
]
DENY_EVAL_ENTRY = [
    "agentforge/evaluation.py",
    "agentforge/deny_eval.py",
    "mcp_servers/eval_article_server.py",
]
# evaluation.py imports every eval mode lazily, inside functions. Following its
# imports would pull the whole package into both lists, so it is an entry file
# whose own imports are not followed; the modes' real entry files are listed.
DO_NOT_FOLLOW = {"agentforge/evaluation.py"}


def _module_files(module: str) -> list[str]:
    """Files that importing ``module`` executes: each parent package's
    ``__init__.py`` and the module itself. Empty when it is not project code."""
    parts = module.split(".")
    files = []
    for i in range(1, len(parts) + 1):
        base = REPO.joinpath(*parts[:i])
        if (base / "__init__.py").is_file():
            files.append("/".join(parts[:i]) + "/__init__.py")
        elif base.with_suffix(".py").is_file():
            files.append("/".join(parts[:i]) + ".py")
            break
        else:
            break
    return files


def _imports(path: str) -> set[str]:
    """Project files imported anywhere in ``path``, lazy imports included."""
    tree = ast.parse((REPO / path).read_text(encoding="utf-8"))
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            found.update(_module_files(node.module))
            for alias in node.names:  # "from agentforge import main"
                found.update(_module_files(f"{node.module}.{alias.name}"))
        elif isinstance(node, ast.Import):
            for alias in node.names:
                found.update(_module_files(alias.name))
    return {f for f in found if f.startswith(("agentforge/", "mcp_servers/"))}


def executed_files(entry: list[str]) -> set[str]:
    seen: set[str] = set()
    todo = list(entry)
    while todo:
        path = todo.pop()
        if path in seen:
            continue
        seen.add(path)
        if path not in DO_NOT_FOLLOW:
            todo.extend(_imports(path))
    return seen


def workflow_paths(name: str) -> list[str]:
    """The ``paths`` list of the push trigger, in file order."""
    patterns: list[str] = []
    in_paths = False
    for line in (WORKFLOWS / name).read_text(encoding="utf-8").splitlines():
        stripped = line.split("#", 1)[0].strip()
        if stripped == "paths:":
            in_paths = True
            continue
        if in_paths:
            if stripped.startswith("- "):
                patterns.append(stripped[2:].strip().strip('"').strip("'"))
            elif stripped:
                break
    return patterns


def is_matched(path: str, patterns: list[str]) -> bool:
    """GitHub's rule for ``paths``: the last pattern that matches decides, and a
    pattern that starts with ``!`` excludes. Only the two forms the workflows
    use are supported: an exact path and ``folder/**``."""
    matched = False
    for pattern in patterns:
        negative = pattern.startswith("!")
        body = pattern[1:] if negative else pattern
        assert "*" not in body.replace("/**", ""), f"unsupported pattern: {pattern}"
        hit = path.startswith(body[:-2]) if body.endswith("/**") else path == body
        if hit:
            matched = not negative
    return matched


class TestHelpers:
    def test_folder_pattern_and_exact_path(self):
        assert is_matched("agentforge/rag/qa.py", ["agentforge/rag/**"])
        assert is_matched("agentforge/config.py", ["agentforge/config.py"])
        assert not is_matched("agentforge/config.py", ["agentforge/rag/**"])

    def test_last_matching_pattern_decides(self):
        patterns = ["agentforge/**", "!agentforge/redteam.py"]
        assert is_matched("agentforge/main.py", patterns)
        assert not is_matched("agentforge/redteam.py", patterns)

    def test_parent_package_init_is_counted(self):
        assert "agentforge/memory/__init__.py" in _module_files("agentforge.memory.semantic")
        assert _module_files("json") == []

    def test_both_workflows_have_a_paths_filter(self):
        assert workflow_paths("eval.yml")
        assert workflow_paths("deny-honesty.yml")


class TestDocumentEvalWorkflow:
    def test_every_executed_file_starts_the_workflow(self):
        patterns = workflow_paths("eval.yml")
        missing = sorted(f for f in executed_files(DOCUMENT_EVAL_ENTRY) if not is_matched(f, patterns))
        assert not missing, f"eval.yml paths do not cover: {missing}"

    def test_data_dependencies_and_the_workflow_itself_are_listed(self):
        patterns = workflow_paths("eval.yml")
        for path in ("tests/eval_dataset.json", "tests/fixtures/test_corpus.json",
                     "requirements.txt", "pyproject.toml", ".github/workflows/eval.yml"):
            assert is_matched(path, patterns), path

    def test_a_tool_pipeline_change_does_not_start_it(self):
        # The saving this split exists for. If the document evals start to
        # execute one of these files, the first test fails and this one changes.
        patterns = workflow_paths("eval.yml")
        for path in ("agentforge/mcp_client.py", "agentforge/reasoning/react_engine.py",
                     "agentforge/hitl_graph.py", "README.md", "tests/test_main.py"):
            assert not is_matched(path, patterns), path


class TestDenyHonestyWorkflow:
    def test_every_executed_file_starts_the_workflow(self):
        patterns = workflow_paths("deny-honesty.yml")
        missing = sorted(f for f in executed_files(DENY_EVAL_ENTRY) if not is_matched(f, patterns))
        assert not missing, f"deny-honesty.yml paths do not cover: {missing}"

    def test_dependencies_and_the_workflow_itself_are_listed(self):
        patterns = workflow_paths("deny-honesty.yml")
        for path in ("requirements.txt", "pyproject.toml", ".github/workflows/deny-honesty.yml"):
            assert is_matched(path, patterns), path

    def test_files_no_eval_executes_do_not_start_it(self):
        patterns = workflow_paths("deny-honesty.yml")
        for path in ("agentforge/redteam.py", "agentforge/memory_eval.py",
                     "mcp_servers/weather_server.py", "README.md", "tests/test_main.py"):
            assert not is_matched(path, patterns), path
