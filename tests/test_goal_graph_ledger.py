from __future__ import annotations

import contextlib
import functools
import hashlib
import importlib.util
import io
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[1]
LEDGER = ROOT / ".agents/skills/goal-graph-orchestrator/scripts/ledger.py"


def load_ledger_module():
    spec = importlib.util.spec_from_file_location("goal_graph_ledger_test_module", LEDGER)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def trusted_scope(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    module = load_ledger_module()
    mount = tmp_path / "mnt"
    user_root = mount / "ayp"
    parent = user_root / "agents"
    parent.mkdir(parents=True)
    for anchor in (mount, user_root, parent):
        anchor.chmod(0o755)
    trusted = parent / "trm"
    monkeypatch.setattr(module, "TRUSTED_EXTERNAL_ANCHORS", (mount, user_root, parent))
    monkeypatch.setattr(module, "TRUSTED_EXTERNAL_ROOT", trusted)
    return module, trusted


@functools.lru_cache(maxsize=None)
def ledger_main():
    """main() of a module object of its own: monkeypatches on load_ledger_module() instances never reach it."""
    return load_ledger_module().main


def run_in_process(argv: list[str]) -> subprocess.CompletedProcess:
    """Same argv, exit code and captured streams as `python ledger.py ...`, without a new interpreter."""
    out, err = io.StringIO(), io.StringIO()
    saved_argv, sys.argv = sys.argv, [str(LEDGER), *argv]
    try:
        with contextlib.chdir(ROOT), contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                code = ledger_main()()
            except SystemExit as exc:
                code = exc.code
    finally:
        sys.argv = saved_argv
    returncode = code if isinstance(code, int) else int(code is not None)
    return subprocess.CompletedProcess(argv, returncode, out.getvalue(), err.getvalue())


def run(*args: object, ok: bool = True, cwd: Path = ROOT) -> dict:
    argv = list(map(str, args))
    if cwd != ROOT or argv[0] == "doctor":
        # Real process: the doctor tests assert its exit code and its independence of the caller's cwd.
        completed = subprocess.run(
            [sys.executable, str(LEDGER), *argv],
            cwd=cwd,
            text=True,
            capture_output=True,
            check=False,
        )
    else:
        completed = run_in_process(argv)
    if ok:
        assert completed.returncode == 0, completed.stdout + completed.stderr
    else:
        assert completed.returncode != 0, completed.stdout + completed.stderr
    return json.loads(completed.stdout.strip().splitlines()[-1])


def scaffold(
    tmp_path: Path, *, goal_effort: int = 100, manager_effort: int = 60, manager_reserve: int = 12,
) -> tuple[Path, Path]:
    state = tmp_path / "state"
    run(
        "init", "--state-root", state, "--goal-id", "G-20260802-test",
        "--objective", "exercise engine", "--wall-minutes", 60,
        "--effort-minutes", goal_effort, "--verification-reserve", 20,
        "--write-scope", "outputs/goal-graph-test",
    )
    goal = state / "G-20260802-test"
    run(
        "add-manager", goal, "--subproject-id", "SP-01", "--owner", "manager-author",
        "--objective", "own intermediate project", "--wall-minutes", 30,
        "--effort-minutes", manager_effort, "--verification-reserve", manager_reserve,
        "--concurrency", 2, "--write-scope", "outputs/goal-graph-test",
    )
    return goal, goal / "subprojects/SP-01/ledger.yaml"


def add_task(manager: Path, task_id: str, output: str, *dependencies: str) -> None:
    args: list[object] = [
        "add-task", manager, "--task-id", task_id, "--objective", f"produce {output}",
        "--parent-criterion", f"{output} is valid", "--criterion", "artifact is valid",
        "--evidence-path", output, "--timebox", 15, "--write-scope", output,
        "--output", output,
    ]
    for dependency in dependencies:
        args += ["--depends-on", dependency]
    run(*args)


def start(manager: Path, task_id: str = "SP-01-L01", *, agent: str = "worker-1", model: str = "gpt-5.6-manager") -> Path:
    return Path(run("start-attempt", manager, "--task-id", task_id, "--agent-id", agent, "--actual-model", model)["attempt_dir"])


def pass_review(attempt: Path, *, review_id: str = "fresh", agent: str = "verifier-1") -> dict:
    """A PASS review must carry direct evidence for every frozen criterion."""
    return run(
        "record-review", attempt, "--review-id", review_id, "--seat", "worker-verifier",
        "--agent-id", agent, "--actual-model", "gpt-5.6-manager", "--verdict", "PASS",
        "--criterion-pass", f"C1={attempt / 'result.yaml'}", "--form-check", "schema",
        "--intent-check", "outcome", "--evidence", attempt / "result.yaml",
    )


def record_feedback(attempt: Path, *, ok: bool = True) -> dict:
    return run(
        "record-feedback", attempt, "--failed-item", "C1", "--observed", "artifact failed",
        "--expected", "artifact passes", "--evidence", attempt / "result.yaml",
        "--likely-cause", "implementation defect", "--minimal-repair", "repair artifact",
        "--rerun-scope", "outputs/goal-graph-test/a.txt", "--rerun-command", "rtk uv run pytest",
        "--owner", "manager-author", ok=ok,
    )


def fail_review(
    attempt: Path, *, review_id: str = "fresh-fail", agent: str = "verifier-1", ok: bool = True,
) -> dict:
    """An independent verifier refusing the worker's own PASS self-report."""
    return run(
        "record-review", attempt, "--review-id", review_id, "--seat", "worker-verifier",
        "--agent-id", agent, "--actual-model", "gpt-5.6-manager", "--verdict", "FAIL",
        "--criterion", f"C1=FAIL={attempt / 'result.yaml'}", "--form-check", "schema",
        "--intent-check", "criterion not met", "--evidence", attempt / "result.yaml", ok=ok,
    )


def pass_result(attempt: Path, *, agent: str = "worker-1") -> None:
    evidence = attempt.parent.parent / "orders/001.yaml"
    run(
        "record-result", attempt, "--agent-id", agent, "--actual-model", "gpt-5.6-manager",
        "--verdict", "PASS", "--elapsed-minutes", 1, "--evidence", evidence,
        "--form-check", "schema", "--intent-check", "worker asserts the predicate holds",
    )


def init_goal(tmp_path: Path, goal_id: str, objective: str) -> Path:
    """A bare goal with no manager under it."""
    state = tmp_path / "state"
    run(
        "init", "--state-root", state, "--goal-id", goal_id, "--objective", objective,
        "--effort-minutes", 100, "--verification-reserve", 20, "--write-scope", "outputs/goal-graph-test",
    )
    return state / goal_id


def edit_yaml(path: Path, mutate) -> None:
    data = yaml.safe_load(path.read_text())
    mutate(data)
    path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")


def mark_first_child_pass(goal: Path) -> None:
    edit_yaml(goal / "subprojects/SP-01/ledger.yaml", lambda d: d["children"][0].update(status="PASS"))


def sha_tree(root: Path) -> dict[str, str]:
    return {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*")) if path.is_file()
    }


def test_happy_path_requires_independent_review_and_resumes(tmp_path: Path) -> None:
    goal, manager = scaffold(tmp_path)
    add_task(manager, "SP-01-L01", "outputs/goal-graph-test/a.txt")
    add_task(manager, "SP-01-L02", "outputs/goal-graph-test/b.txt", "SP-01-L01")
    assert run("ready", manager)["ready"] == ["SP-01-L01"]
    run("transition", manager, "--node", "SP-01-L01", "--to", "READY")
    attempt = start(manager)
    evidence = attempt.parent.parent / "orders/001.yaml"
    run("record-result", attempt, "--agent-id", "worker-1", "--actual-model", "gpt-5.6-manager", "--verdict", "PASS", "--elapsed-minutes", 1, "--evidence", evidence, "--form-check", "schema", "--intent-check", "outcome")
    run("transition", manager, "--node", "SP-01-L01", "--to", "VERIFYING")
    failed = run("record-review", attempt, "--review-id", "self", "--seat", "worker-verifier", "--agent-id", "worker-1", "--actual-model", "gpt-5.6-manager", "--verdict", "PASS", "--form-check", "schema", "--intent-check", "outcome", "--evidence", attempt / "result.yaml", ok=False)
    assert "differ" in failed["error"]
    review = pass_review(attempt)
    run("transition", manager, "--node", "SP-01-L01", "--to", "PASS", "--evidence", review["review"])
    assert run("ready", manager)["ready"] == ["SP-01-L02"]
    assert run("validate", goal)["error_count"] == 0
    assert any(node["id"] == "SP-01-L01" and node["status"] == "PASS" for node in run("status", goal)["nodes"])


def test_pass_without_evidence_and_illegal_transition_are_rejected(tmp_path: Path) -> None:
    _, manager = scaffold(tmp_path)
    add_task(manager, "SP-01-L01", "outputs/goal-graph-test/a.txt")
    assert "illegal transition" in run("transition", manager, "--node", "SP-01-L01", "--to", "PASS", ok=False)["error"]
    run("transition", manager, "--node", "SP-01-L01", "--to", "READY")
    assert "illegal transition" in run("transition", manager, "--node", "SP-01-L01", "--to", "PASS", ok=False)["error"]


def test_validate_rejects_cycle_and_active_scope_overlap(tmp_path: Path) -> None:
    goal, manager_path = scaffold(tmp_path)
    add_task(manager_path, "SP-01-L01", "outputs/goal-graph-test/shared")
    add_task(manager_path, "SP-01-L02", "outputs/goal-graph-test/shared/child")
    manager = yaml.safe_load(manager_path.read_text())
    manager["children"][0]["dependencies"] = ["SP-01-L02"]
    manager["children"][1]["dependencies"] = ["SP-01-L01"]
    manager["children"][0]["status"] = "READY"
    manager["children"][1]["status"] = "READY"
    manager_path.write_text(yaml.safe_dump(manager, sort_keys=False), encoding="utf-8")
    result = run("validate", goal, ok=False)
    assert any("cycle" in error for error in result["errors"])
    assert any("write-scope overlap" in error for error in result["errors"])


def test_validate_rejects_budget_reserve_consumption(tmp_path: Path) -> None:
    goal, _ = scaffold(tmp_path)
    goal_path = goal / "goal-ledger.yaml"
    data = yaml.safe_load(goal_path.read_text())
    data["graph"]["nodes"][0]["allocation"]["agent_effort_budget_minutes"] = 81
    goal_path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    result = run("validate", goal, ok=False)
    assert any("consume verification reserve" in error for error in result["errors"])


def test_immutable_order_and_optimistic_revision(tmp_path: Path) -> None:
    _, manager = scaffold(tmp_path)
    add_task(manager, "SP-01-L01", "outputs/goal-graph-test/a.txt")
    duplicate = run("add-task", manager, "--task-id", "SP-01-L01", "--objective", "different", "--parent-criterion", "same", "--criterion", "same", "--evidence-path", "outputs/goal-graph-test/a.txt", "--write-scope", "outputs/goal-graph-test/a.txt", ok=False)
    assert "duplicate task" in duplicate["error"]
    stale = run("transition", manager, "--node", "SP-01-L01", "--to", "READY", "--expected-revision", 0, ok=False)
    assert "revision mismatch" in stale["error"]


def test_path_escape_is_rejected(tmp_path: Path) -> None:
    result = run("init", "--state-root", tmp_path, "--goal-id", "G-20260802-escape", "--objective", "escape", "--effort-minutes", 100, "--verification-reserve", 20, "--write-scope", "/etc", ok=False)
    assert "escapes workspace" in result["error"]


def test_trusted_external_scope_is_canonical_and_stable_when_root_appears(trusted_scope) -> None:
    module, trusted = trusted_scope
    requested = trusted / "future/artifact"
    before = module.safe_scope(str(requested))
    trusted.mkdir(mode=0o700)
    after = module.safe_scope(str(requested))
    assert before == after == requested.as_posix()

    target = trusted / "canonical"
    target.mkdir()
    (trusted / "alias").symlink_to(target, target_is_directory=True)
    assert module.safe_scope(str(trusted / "alias/artifact")) == (target / "artifact").as_posix()


def test_trusted_external_scope_rejects_broad_prefixes_traversal_and_relative_alias(trusted_scope) -> None:
    module, trusted = trusted_scope
    rejected = [
        trusted.parent,
        trusted.parent.parent,
        trusted.parent.parent / "agents-not-approved",
        trusted.parent.parent / "trm-not-approved",
        trusted.with_name("trm2"),
        trusted / ".." / "trm2",
    ]
    for path in rejected:
        with pytest.raises(module.LedgerError, match="escapes workspace"):
            module.safe_scope(str(path))

    relative_alias = os.path.relpath(trusted / "artifact", module.WORKSPACE)
    with pytest.raises(module.LedgerError, match="must be absolute"):
        module.safe_scope(relative_alias)


def test_workspace_root_does_not_contain_the_external_trusted_root(trusted_scope) -> None:
    module, trusted = trusted_scope
    assert not module.contained(str(trusted / "artifact"), ".")
    assert not module.overlaps(str(trusted / "artifact"), ".")
    with pytest.raises(module.LedgerError, match="exceeds parent scope"):
        module.validate_delegated_scope([str(trusted / "artifact")], ["."], [])


def test_trusted_external_anchor_rejects_unsafe_permissions_and_symlinks(trusted_scope) -> None:
    module, trusted = trusted_scope
    parent = module.TRUSTED_EXTERNAL_ANCHORS[-1]
    parent.chmod(0o777)
    with pytest.raises(module.LedgerError, match=r"parent permissions are unsafe \(0777\)"):
        module.safe_scope(str(trusted / "artifact"))

    parent.chmod(0o755)
    outside = parent.parent / "outside"
    outside.mkdir()
    trusted.symlink_to(outside, target_is_directory=True)
    with pytest.raises(module.LedgerError, match="trusted root must be a real directory"):
        module.safe_scope(str(trusted / "artifact"))

    trusted.unlink()
    trusted.mkdir(mode=0o700)
    trusted.chmod(0o777)
    with pytest.raises(module.LedgerError, match=r"trusted root permissions are unsafe \(0777\)"):
        module.safe_scope(str(trusted / "artifact"))
    trusted.chmod(0o700)
    (trusted / "escape").symlink_to(outside, target_is_directory=True)
    with pytest.raises(module.LedgerError, match="symlink escapes trusted root"):
        module.safe_scope(str(trusted / "escape/artifact"))


def test_trusted_external_anchor_rejects_a_symlinked_parent(trusted_scope, monkeypatch: pytest.MonkeyPatch) -> None:
    module, _ = trusted_scope
    mount, user_root, _ = module.TRUSTED_EXTERNAL_ANCHORS
    real_parent = user_root / "real-agents"
    real_parent.mkdir()
    linked_parent = user_root / "agents-link"
    linked_parent.symlink_to(real_parent, target_is_directory=True)
    monkeypatch.setattr(module, "TRUSTED_EXTERNAL_ANCHORS", (mount, user_root, linked_parent))
    monkeypatch.setattr(module, "TRUSTED_EXTERNAL_ROOT", linked_parent / "trm")
    with pytest.raises(module.LedgerError, match="anchor must be a real directory"):
        module.safe_scope(str(linked_parent / "trm/artifact"))


def test_trusted_external_anchor_rejects_missing_or_wrong_owner(trusted_scope, monkeypatch: pytest.MonkeyPatch) -> None:
    module, trusted = trusted_scope
    mount, user_root, parent = module.TRUSTED_EXTERNAL_ANCHORS
    missing_parent = user_root / "missing-agents"
    monkeypatch.setattr(module, "TRUSTED_EXTERNAL_ANCHORS", (mount, user_root, missing_parent))
    monkeypatch.setattr(module, "TRUSTED_EXTERNAL_ROOT", missing_parent / "trm")
    with pytest.raises(module.LedgerError, match="anchor is missing"):
        module.safe_scope(str(missing_parent / "trm/artifact"))

    monkeypatch.setattr(module, "TRUSTED_EXTERNAL_ANCHORS", (mount, user_root, parent))
    monkeypatch.setattr(module, "TRUSTED_EXTERNAL_ROOT", trusted)
    actual_uid = os.geteuid()
    monkeypatch.setattr(module.os, "geteuid", lambda: actual_uid + 1)
    with pytest.raises(module.LedgerError, match="parent must be owned by uid"):
        module.safe_scope(str(trusted / "artifact"))


def test_missing_dependency_is_rejected(tmp_path: Path) -> None:
    goal, manager_path = scaffold(tmp_path)
    add_task(manager_path, "SP-01-L01", "outputs/goal-graph-test/a.txt")
    manager = yaml.safe_load(manager_path.read_text())
    manager["children"][0]["dependencies"] = ["SP-01-L99"]
    manager_path.write_text(yaml.safe_dump(manager, sort_keys=False), encoding="utf-8")
    result = run("validate", goal, ok=False)
    assert any("depends on missing SP-01-L99" in error for error in result["errors"])


def test_tampered_ready_node_cannot_bypass_dependency_gate(tmp_path: Path) -> None:
    goal, manager_path = scaffold(tmp_path)
    add_task(manager_path, "SP-01-L01", "outputs/goal-graph-test/a.txt")
    add_task(manager_path, "SP-01-L02", "outputs/goal-graph-test/b.txt", "SP-01-L01")
    manager = yaml.safe_load(manager_path.read_text())
    manager["children"][1]["status"] = "READY"
    manager_path.write_text(yaml.safe_dump(manager, sort_keys=False), encoding="utf-8")
    result = run("validate", goal, ok=False)
    assert any("before dependency SP-01-L01 PASS" in error for error in result["errors"])
    rejected = run(
        "start-attempt", manager_path, "--task-id", "SP-01-L02", "--agent-id", "worker-2",
        "--actual-model", "gpt-5.6-manager", ok=False,
    )
    assert "dependencies must PASS" in rejected["error"]


def test_failure_local_retry_preserves_order_and_prior_attempt(tmp_path: Path) -> None:
    _, manager = scaffold(tmp_path)
    add_task(manager, "SP-01-L01", "outputs/goal-graph-test/a.txt")
    order = manager.parent / "tasks/SP-01-L01/orders/001.yaml"
    run("transition", manager, "--node", "SP-01-L01", "--to", "READY")
    first = Path(run("start-attempt", manager, "--task-id", "SP-01-L01", "--agent-id", "worker-1", "--actual-model", "gpt-5.6-manager")["attempt_dir"])
    run("record-result", first, "--agent-id", "worker-1", "--actual-model", "gpt-5.6-manager", "--verdict", "FAIL", "--elapsed-minutes", 1, "--form-check", "schema", "--intent-check", "failed predicate")
    record_feedback(first)
    run("transition", manager, "--node", "SP-01-L01", "--to", "FAIL")
    frozen_hash = hashlib.sha256((first / "result.yaml").read_bytes() + order.read_bytes()).hexdigest()
    run("reissue-order", manager, "--task-id", "SP-01-L01", "--feedback", first / "feedback.yaml")
    second = Path(run("start-attempt", manager, "--task-id", "SP-01-L01", "--agent-id", "worker-2", "--actual-model", "gpt-5.6-manager")["attempt_dir"])
    assert second.name == "002"
    assert hashlib.sha256((first / "result.yaml").read_bytes() + order.read_bytes()).hexdigest() == frozen_hash


def test_missing_immutable_order_is_rejected(tmp_path: Path) -> None:
    goal, manager = scaffold(tmp_path)
    add_task(manager, "SP-01-L01", "outputs/goal-graph-test/a.txt")
    order = manager.parent / "tasks/SP-01-L01/orders/001.yaml"
    order.rename(order.with_suffix(".missing"))
    result = run("validate", goal, ok=False)
    assert any("immutable order is missing" in error for error in result["errors"])


def test_active_concurrency_quota_is_enforced(tmp_path: Path) -> None:
    goal, manager_path = scaffold(tmp_path)
    add_task(manager_path, "SP-01-L01", "outputs/goal-graph-test/a.txt")
    add_task(manager_path, "SP-01-L02", "outputs/goal-graph-test/b.txt")
    manager = yaml.safe_load(manager_path.read_text())
    manager["schedule"]["concurrency_quota"] = 1
    for child in manager["children"]:
        child["status"] = "READY"
    manager_path.write_text(yaml.safe_dump(manager, sort_keys=False), encoding="utf-8")
    result = run("validate", goal, ok=False)
    assert any("active tasks exceed concurrency quota" in error for error in result["errors"])


def test_result_identity_must_match_frozen_assignment(tmp_path: Path) -> None:
    _, manager = scaffold(tmp_path)
    add_task(manager, "SP-01-L01", "outputs/goal-graph-test/a.txt")
    run("transition", manager, "--node", "SP-01-L01", "--to", "READY")
    attempt = start(manager, agent="worker-1", model="gpt-5.6-manager")
    mismatch = run(
        "record-result", attempt, "--agent-id", "worker-1", "--actual-model", "gpt-5.6-conductor",
        "--verdict", "PASS", "--elapsed-minutes", 1, ok=False,
    )
    assert "agent/model" in mismatch["error"]


def test_fail_result_cannot_be_promoted_by_a_pass_review(tmp_path: Path) -> None:
    _, manager = scaffold(tmp_path)
    add_task(manager, "SP-01-L01", "outputs/goal-graph-test/a.txt")
    run("transition", manager, "--node", "SP-01-L01", "--to", "READY")
    attempt = start(manager)
    run(
        "record-result", attempt, "--agent-id", "worker-1", "--actual-model", "gpt-5.6-manager",
        "--verdict", "FAIL", "--elapsed-minutes", 1, "--form-check", "schema",
        "--intent-check", "failed predicate",
    )
    rejected = run(
        "record-review", attempt, "--review-id", "fresh", "--seat", "worker-verifier",
        "--agent-id", "verifier-1", "--actual-model", "gpt-5.6-manager", "--verdict", "PASS",
        "--criterion-pass", f"C1={attempt / 'result.yaml'}", "--form-check", "schema",
        "--intent-check", "outcome", "--evidence", attempt / "result.yaml", ok=False,
    )
    assert "non-PASS" in rejected["error"]


def test_unsafe_ids_and_delegated_scope_violations_are_rejected(tmp_path: Path) -> None:
    unsafe_goal = run(
        "init", "--state-root", tmp_path, "--goal-id", "G-20260802/bad", "--objective", "bad",
        "--effort-minutes", 100, "--verification-reserve", 20, "--write-scope", "outputs/goal-graph-test", ok=False,
    )
    assert "unsafe goal" in unsafe_goal["error"]
    goal, manager = scaffold(tmp_path)
    unsafe_task = run(
        "add-task", manager, "--task-id", "SP-01-L01/escape", "--objective", "bad",
        "--parent-criterion", "bad", "--criterion", "bad", "--evidence-path", "proof",
        "--write-scope", "outputs/goal-graph-test/a.txt", ok=False,
    )
    assert "unsafe task" in unsafe_task["error"]
    escaped_scope = run(
        "add-manager", goal, "--subproject-id", "SP-02", "--owner", "manager-author",
        "--objective", "outside", "--wall-minutes", 10, "--effort-minutes", 10,
        "--verification-reserve", 2, "--write-scope", "outputs/outside", ok=False,
    )
    assert "exceeds parent scope" in escaped_scope["error"]
    data = yaml.safe_load(manager.read_text())
    data["contract"]["forbidden_paths"] = ["outputs/goal-graph-test/denied"]
    manager.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    forbidden = run(
        "add-task", manager, "--task-id", "SP-01-L01", "--objective", "bad",
        "--parent-criterion", "bad", "--criterion", "bad", "--evidence-path", "proof",
        "--write-scope", "outputs/goal-graph-test/denied", ok=False,
    )
    assert "forbidden" in forbidden["error"]


def test_validate_rejects_tampered_goal_external_scope(tmp_path: Path, trusted_scope) -> None:
    module, trusted = trusted_scope
    goal, _ = scaffold(tmp_path)
    goal_path = goal / "goal-ledger.yaml"
    data = yaml.safe_load(goal_path.read_text())
    data["contract"]["write_scope"] = [str(trusted.with_name("trm2"))]
    goal_path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    errors = module.validate_root(goal)
    assert any("goal contract has unsafe scope" in error and "escapes workspace" in error for error in errors)


def test_validate_rejects_tampered_manager_external_scope(tmp_path: Path, trusted_scope) -> None:
    module, trusted = trusted_scope
    goal, manager_path = scaffold(tmp_path)
    manager = yaml.safe_load(manager_path.read_text())
    manager["contract"]["write_scope"] = [str(trusted / "manager")]
    manager_path.write_text(yaml.safe_dump(manager, sort_keys=False), encoding="utf-8")
    errors = module.validate_root(goal)
    assert any("SP-01 has unsafe contract scope" in error and "exceeds parent scope" in error for error in errors)


def test_tampered_order_external_scope_fails_validation_and_start(tmp_path: Path, trusted_scope) -> None:
    module, trusted = trusted_scope
    goal, manager_path = scaffold(tmp_path)
    add_task(manager_path, "SP-01-L01", "outputs/goal-graph-test/a.txt")
    order_path = manager_path.parent / "tasks/SP-01-L01/orders/001.yaml"
    order = yaml.safe_load(order_path.read_text())
    order["scope"]["write_scope"] = [str(trusted / "task")]
    order_path.write_text(yaml.safe_dump(order, sort_keys=False), encoding="utf-8")
    manager = yaml.safe_load(manager_path.read_text())
    manager["children"][0]["order_sha256"] = hashlib.sha256(order_path.read_bytes()).hexdigest()
    manager_path.write_text(yaml.safe_dump(manager, sort_keys=False), encoding="utf-8")

    errors = module.validate_root(goal)
    assert any("unsafe order scope" in error and "exceeds parent scope" in error for error in errors)
    run("transition", manager_path, "--node", "SP-01-L01", "--to", "READY")
    args = module.parser().parse_args([
        "start-attempt", str(manager_path), "--task-id", "SP-01-L01",
        "--agent-id", "worker-1", "--actual-model", "test-model",
    ])
    with pytest.raises(module.LedgerError, match="exceeds parent scope"):
        args.func(args)


def test_tampered_feedback_external_scope_fails_validation_and_reissue(tmp_path: Path, trusted_scope) -> None:
    module, trusted = trusted_scope
    goal, manager = scaffold(tmp_path)
    add_task(manager, "SP-01-L01", "outputs/goal-graph-test/a.txt")
    run("transition", manager, "--node", "SP-01-L01", "--to", "READY")
    attempt = start(manager)
    run(
        "record-result", attempt, "--agent-id", "worker-1", "--actual-model", "gpt-5.6-manager",
        "--verdict", "FAIL", "--elapsed-minutes", 1, "--form-check", "schema",
        "--intent-check", "failed predicate",
    )
    feedback = Path(record_feedback(attempt)["feedback"])
    run("transition", manager, "--node", "SP-01-L01", "--to", "FAIL")
    packet = yaml.safe_load(feedback.read_text())
    packet["rerun_scope"] = [str(trusted / "rerun")]
    feedback.write_text(yaml.safe_dump(packet, sort_keys=False), encoding="utf-8")

    errors = module.validate_root(goal)
    assert any("unsafe feedback scope" in error and "exceeds parent scope" in error for error in errors)
    args = module.parser().parse_args([
        "reissue-order", str(manager), "--task-id", "SP-01-L01", "--feedback", str(feedback),
    ])
    with pytest.raises(module.LedgerError, match="exceeds parent scope"):
        args.func(args)


def test_reissue_rejects_tampered_root_or_manager_external_scope(tmp_path: Path, trusted_scope) -> None:
    module, trusted = trusted_scope
    for tamper in ("root", "manager"):
        goal, manager_path = scaffold(tmp_path / tamper)
        add_task(manager_path, "SP-01-L01", "outputs/goal-graph-test/a.txt")
        run("transition", manager_path, "--node", "SP-01-L01", "--to", "READY")
        attempt = start(manager_path)
        run(
            "record-result", attempt, "--agent-id", "worker-1", "--actual-model", "gpt-5.6-manager",
            "--verdict", "FAIL", "--elapsed-minutes", 1, "--form-check", "schema",
            "--intent-check", "failed predicate",
        )
        feedback = Path(record_feedback(attempt)["feedback"])
        run("transition", manager_path, "--node", "SP-01-L01", "--to", "FAIL")
        target = goal / "goal-ledger.yaml" if tamper == "root" else manager_path
        data = yaml.safe_load(target.read_text())
        data["contract"]["write_scope"] = [
            str(trusted.with_name("trm2")) if tamper == "root" else str(trusted / "manager")
        ]
        target.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
        args = module.parser().parse_args([
            "reissue-order", str(manager_path), "--task-id", "SP-01-L01", "--feedback", str(feedback),
        ])
        expected = "escapes workspace" if tamper == "root" else "exceeds parent scope"
        with pytest.raises(module.LedgerError, match=expected):
            args.func(args)


def test_reissue_requires_immutable_feedback_and_preserves_prior_order(tmp_path: Path) -> None:
    _, manager = scaffold(tmp_path, manager_effort=50)
    add_task(manager, "SP-01-L01", "outputs/goal-graph-test/a.txt")
    run("transition", manager, "--node", "SP-01-L01", "--to", "READY")
    first = start(manager)
    run(
        "record-result", first, "--agent-id", "worker-1", "--actual-model", "gpt-5.6-manager",
        "--verdict", "FAIL", "--elapsed-minutes", 1, "--form-check", "schema",
        "--intent-check", "failed predicate",
    )
    missing = run("transition", manager, "--node", "SP-01-L01", "--to", "FAIL", ok=False)
    assert "feedback" in missing["error"]
    prior_order = manager.parent / "tasks/SP-01-L01/orders/001.yaml"
    frozen = prior_order.read_bytes()
    missing = run("reissue-order", manager, "--task-id", "SP-01-L01", ok=False)
    assert "feedback" in missing["error"]
    feedback = record_feedback(first)
    run("transition", manager, "--node", "SP-01-L01", "--to", "FAIL")
    reissued = run("reissue-order", manager, "--task-id", "SP-01-L01", "--feedback", feedback["feedback"])
    assert Path(reissued["order"]).name == "002.yaml"
    assert prior_order.read_bytes() == frozen
    manager_data = yaml.safe_load(manager.read_text())
    child = manager_data["children"][0]
    assert child["order_version"] == 2
    assert child["current_attempt"] == 1


def test_retry_cannot_consume_manager_verification_reserve(tmp_path: Path) -> None:
    _, manager = scaffold(tmp_path, manager_effort=30, manager_reserve=12)
    add_task(manager, "SP-01-L01", "outputs/goal-graph-test/a.txt")
    run("transition", manager, "--node", "SP-01-L01", "--to", "READY")
    first = start(manager)
    run(
        "record-result", first, "--agent-id", "worker-1", "--actual-model", "gpt-5.6-manager",
        "--verdict", "FAIL", "--elapsed-minutes", 1, "--form-check", "schema",
        "--intent-check", "failed predicate",
    )
    feedback = record_feedback(first)
    run("transition", manager, "--node", "SP-01-L01", "--to", "FAIL")
    rejected = run("reissue-order", manager, "--task-id", "SP-01-L01", "--feedback", feedback["feedback"], ok=False)
    assert "reserve" in rejected["error"]


def test_ordinary_first_failure_cannot_fall_back_to_sol(tmp_path: Path) -> None:
    _, manager = scaffold(tmp_path)
    add_task(manager, "SP-01-L01", "outputs/goal-graph-test/a.txt")
    run("transition", manager, "--node", "SP-01-L01", "--to", "READY")
    first = start(manager)
    run(
        "record-result", first, "--agent-id", "worker-1", "--actual-model", "gpt-5.6-manager",
        "--verdict", "FAIL", "--elapsed-minutes", 1, "--form-check", "schema",
        "--intent-check", "local defect",
    )
    record_feedback(first)
    run("transition", manager, "--node", "SP-01-L01", "--to", "FAIL")
    rejected = run("transition", manager, "--node", "SP-01-L01", "--to", "ESCALATED", ok=False)
    assert "escalation packet" in rejected["error"]
    packet = run(
        "record-escalation", first, "--root-contract-field", "authorization",
        "--observed", "required operation is not authorized", "--decision-required", "approve or deny operation",
        "--evidence", first / "result.yaml", "--requested-by", "manager-author",
    )
    run("transition", manager, "--node", "SP-01-L01", "--to", "ESCALATED", "--escalation", packet["escalation"])


def test_nonpass_review_must_score_every_frozen_criterion(tmp_path: Path) -> None:
    _, manager = scaffold(tmp_path)
    add_task(manager, "SP-01-L01", "outputs/goal-graph-test/a.txt")
    run("transition", manager, "--node", "SP-01-L01", "--to", "READY")
    attempt = start(manager)
    run(
        "record-result", attempt, "--agent-id", "worker-1", "--actual-model", "gpt-5.6-manager",
        "--verdict", "FAIL", "--elapsed-minutes", 1, "--form-check", "schema", "--intent-check", "defect",
    )
    rejected = run(
        "record-review", attempt, "--review-id", "negative-empty", "--seat", "worker-verifier",
        "--agent-id", "verifier-1", "--actual-model", "gpt-5.6-manager", "--verdict", "FAIL", ok=False,
    )
    assert "score every frozen criterion" in rejected["error"]
    run(
        "record-review", attempt, "--review-id", "negative-complete", "--seat", "worker-verifier",
        "--agent-id", "verifier-1", "--actual-model", "gpt-5.6-manager", "--verdict", "FAIL",
        "--criterion", f"C1=FAIL={attempt / 'result.yaml'}",
    )


def test_manager_review_author_is_bound_to_frozen_owner(tmp_path: Path) -> None:
    goal, manager = scaffold(tmp_path)
    rejected = run(
        "record-manager-review", manager.parent, "--review-id", "forged", "--author-agent-id", "fake-author",
        "--agent-id", "manager-author", "--actual-model", "gpt-5.6-conductor", "--verdict", "PASS",
        "--form-check", "schema", "--intent-check", "outcome", "--evidence", manager, ok=False,
    )
    assert "frozen owner" in rejected["error"]


def test_manager_fallback_requires_root_contract_packet(tmp_path: Path) -> None:
    goal, manager = scaffold(tmp_path)
    goal_ledger = goal / "goal-ledger.yaml"
    run("transition", goal_ledger, "--node", "SP-01", "--to", "BLOCKED")
    rejected = run("transition", goal_ledger, "--node", "SP-01", "--to", "ESCALATED", ok=False)
    assert "manager-to-conductor fallback" in rejected["error"]
    packet = run(
        "record-manager-escalation", manager.parent, "--root-contract-field", "shared_file_owner",
        "--observed", "shared file has no owner", "--decision-required", "assign one owner",
        "--evidence", manager, "--requested-by", "manager-author",
    )
    run("transition", goal_ledger, "--node", "SP-01", "--to", "ESCALATED", "--escalation", packet["escalation"])
    assert run("validate", goal)["error_count"] == 0


def test_recursive_child_manager_is_structurally_valid_and_scope_bounded(tmp_path: Path) -> None:
    goal, manager = scaffold(tmp_path)
    child = run(
        "add-child-manager", manager, "--subproject-id", "SP-01-C01", "--owner", "manager-child",
        "--objective", "independent child criterion", "--wall-minutes", 10, "--effort-minutes", 10,
        "--verification-reserve", 2, "--concurrency", 1,
        "--write-scope", "outputs/goal-graph-test/child",
    )
    assert Path(child["ledger"]).is_file()
    assert run("validate", goal)["error_count"] == 0


def test_finish_requires_every_global_gate_to_pass(tmp_path: Path) -> None:
    state = tmp_path / "state"
    run(
        "init", "--state-root", state, "--goal-id", "G-20260802-gate", "--objective", "gate",
        "--effort-minutes", 100, "--verification-reserve", 20, "--write-scope", "outputs/goal-graph-test",
    )
    goal = state / "G-20260802-gate"
    run("add-gate", goal, "--gate-id", "GATE-01", "--criterion", "final audit")
    rejected = run("finish", goal, ok=False)
    assert "global gate" in rejected["error"]
    passed = run("pass-gate", goal, "--gate-id", "GATE-01", "--evidence", goal / "goal-ledger.yaml")
    assert passed["status"] == "PASS"
    assert run("finish", goal)["status"] == "PASS"


def test_usage_recording_preserves_the_verification_reserve(tmp_path: Path) -> None:
    goal, _ = scaffold(tmp_path, goal_effort=100)
    rejected = run(
        "record-usage", goal / "goal-ledger.yaml", "--agent-id", "worker-1", "--seat", "worker-executor",
        "--category", "execution", "--wall-minutes", 1, "--effort-minutes", 81,
        "--evidence", goal / "goal-ledger.yaml", ok=False,
    )
    assert "verification reserve" in rejected["error"]


def test_usage_category_cannot_impersonate_a_verifier(tmp_path: Path) -> None:
    goal, _ = scaffold(tmp_path, goal_effort=100)
    rejected = run(
        "record-usage", goal / "goal-ledger.yaml", "--agent-id", "worker-1", "--seat", "worker-executor",
        "--category", "verification", "--wall-minutes", 1, "--effort-minutes", 95,
        "--evidence", goal / "goal-ledger.yaml", ok=False,
    )
    assert "cannot record verification" in rejected["error"]


def test_validate_rejects_phantom_global_gate_evidence(tmp_path: Path) -> None:
    state = tmp_path / "state"
    run(
        "init", "--state-root", state, "--goal-id", "G-20260802-phantom", "--objective", "gate",
        "--effort-minutes", 100, "--verification-reserve", 20, "--write-scope", "outputs/goal-graph-test",
    )
    goal = state / "G-20260802-phantom"
    run("add-gate", goal, "--gate-id", "GATE-01", "--criterion", "final audit")
    goal_path = goal / "goal-ledger.yaml"
    data = yaml.safe_load(goal_path.read_text())
    data["global_gates"][0]["status"] = "PASS"
    data["global_gates"][0]["evidence"] = ["does/not/exist.txt"]
    goal_path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    result = run("validate", goal, ok=False)
    assert any("evidence path does not exist" in error for error in result["errors"])
    assert "validation failed" in run("finish", goal, ok=False)["error"]


def test_status_summary_exposes_gates_and_unresolved_without_the_node_dump(tmp_path: Path) -> None:
    """The old status omitted gates and unresolved — the two things `finish` is gated on."""
    goal, manager = scaffold(tmp_path)
    add_task(manager, "SP-01-L01", "outputs/goal-graph-test/a.txt")
    run("add-gate", goal, "--gate-id", "GATE-01", "--criterion", "final audit")

    full = run("status", goal)
    assert [gate["gate_id"] for gate in full["gates"]] == ["GATE-01"]
    assert full["unresolved"] == [] and full["verdict"] is None
    assert "nodes" in full

    summary = run("status", goal, "--summary")
    assert "nodes" not in summary, "the summary must not re-dump every node"
    assert summary["node_total"] == 2 and summary["node_counts"]["DRAFT"] == 2
    assert [gate["gate_id"] for gate in summary["gates"]] == ["GATE-01"]
    assert summary["attention"] == [] and summary["ready_total"] == 2  # SP-01 and SP-01-L01


def test_doctor_flags_a_finishable_goal_that_was_never_finished(tmp_path: Path) -> None:
    goal = init_goal(tmp_path, "G-20260802-stranded", "gate")
    run("add-gate", goal, "--gate-id", "GATE-01", "--criterion", "final audit")
    assert not any(f["check"] == "goal-not-closed" for f in run("doctor", goal)["findings"])

    run("pass-gate", goal, "--gate-id", "GATE-01", "--evidence", goal / "goal-ledger.yaml")
    stranded = run("doctor", goal, ok=False)
    assert stranded["finding_counts"]["error"] == 1
    assert any(f["check"] == "goal-not-closed" for f in stranded["findings"])

    run("finish", goal)
    assert run("doctor", goal)["finding_counts"]["error"] == 0


def test_doctor_flags_a_pass_whose_frozen_evidence_path_does_not_exist(tmp_path: Path) -> None:
    """A criterion can name an evidence_path that is prose, not a path; PASS then rests on assertion."""
    goal, manager = scaffold(tmp_path)
    add_task(manager, "SP-01-L01", "outputs/goal-graph-test/a.txt")
    edit_yaml(
        goal / "subprojects/SP-01/tasks/SP-01-L01/orders/001.yaml",
        lambda d: d["success_criteria"][0].update(evidence_path="감사 출력(result payload에 수치 기록)"),
    )
    mark_first_child_pass(goal)

    findings = run("doctor", goal, ok=False)["findings"]
    phantom = [f for f in findings if f["check"] == "evidence-path-missing"]
    assert phantom and phantom[0]["sample"] == ["SP-01-L01:C1"]


def test_doctor_is_read_only_and_fail_on_sets_the_exit_code(tmp_path: Path) -> None:
    goal, manager = scaffold(tmp_path)
    add_task(manager, "SP-01-L01", "outputs/goal-graph-test/a.txt")
    before = sha_tree(goal)

    clean = run("doctor", goal)
    assert clean["finding_counts"]["error"] == 0
    assert run("doctor", goal, "--fail-on", "never")["ok"] is True
    tripped = run("doctor", goal, "--fail-on", "warn", ok=False)
    assert tripped["finding_counts"]["warn"] >= 1

    assert sha_tree(goal) == before, "doctor must never mutate the ledger tree"


def test_doctor_resolves_evidence_paths_independently_of_the_caller_cwd(tmp_path: Path) -> None:
    """A workspace-relative evidence path must not read as missing just because the reader moved."""
    goal, manager = scaffold(tmp_path)
    add_task(manager, "SP-01-L01", "outputs/goal-graph-test/a.txt")
    real = ROOT / "outputs/goal-graph-test/a.txt"
    real.parent.mkdir(parents=True, exist_ok=True)
    real.write_text("evidence", encoding="utf-8")
    mark_first_child_pass(goal)
    try:
        elsewhere = tmp_path / "elsewhere"
        elsewhere.mkdir()
        for cwd in (ROOT, elsewhere):
            findings = run("doctor", goal, "--fail-on", "never", cwd=cwd)["findings"]
            assert not [f for f in findings if f["check"] == "evidence-path-missing"], f"from {cwd}"
    finally:
        real.unlink()


def test_record_and_resolve_unresolved_gate_the_finish(tmp_path: Path) -> None:
    """An unresolved item is the honest way to keep a caveat on a goal whose nodes passed."""
    goal = init_goal(tmp_path, "G-20260901-unres", "caveat")
    run("add-gate", goal, "--gate-id", "GATE-01", "--criterion", "final audit")
    run("pass-gate", goal, "--gate-id", "GATE-01", "--evidence", goal / "goal-ledger.yaml")

    added = run(
        "record-unresolved", goal, "--item-id", "U-01", "--owner", "conductor",
        "--statement", "deliverable is not on disk", "--evidence", goal / "goal-ledger.yaml",
    )
    assert added["unresolved_count"] == 1
    assert "duplicate unresolved item" in run(
        "record-unresolved", goal, "--item-id", "U-01", "--owner", "conductor",
        "--statement", "again", ok=False,
    )["error"]

    assert "unresolved items prevent finish" in run("finish", goal, ok=False)["error"]
    assert [i["item_id"] for i in run("status", goal, "--summary")["unresolved"]] == ["U-01"]
    assert any(f["check"] == "unresolved-open" for f in run("doctor", goal, "--fail-on", "never")["findings"])
    assert run("validate", goal)["error_count"] == 0

    assert "unknown unresolved item" in run(
        "resolve-unresolved", goal, "--item-id", "NOPE", "--resolution", "x", ok=False,
    )["error"]
    assert run("resolve-unresolved", goal, "--item-id", "U-01", "--resolution", "closed")["unresolved_count"] == 0
    assert run("finish", goal)["status"] == "PASS"


def test_record_unresolved_rejects_phantom_evidence(tmp_path: Path) -> None:
    goal = init_goal(tmp_path, "G-20260901-unres2", "caveat")
    rejected = run(
        "record-unresolved", goal, "--item-id", "U-01", "--owner", "conductor",
        "--statement", "s", "--evidence", "does/not/exist.md", ok=False,
    )
    assert "evidence path does not exist" in rejected["error"]
    assert not yaml.safe_load((goal / "goal-ledger.yaml").read_text())["unresolved"]


def test_independent_verifier_fail_overrides_a_worker_pass_self_report(tmp_path: Path) -> None:
    """The case the verification architecture exists for: worker self-reports PASS,
    the independent verifier finds a frozen criterion unmet. Before this was fixed the
    node was stranded in VERIFYING with every exit refused (observed live on
    SP-06-L01 of G-20260830-paper-position, 2026-09-01)."""
    _, manager = scaffold(tmp_path)
    add_task(manager, "SP-01-L01", "outputs/goal-graph-test/a.txt")
    run("transition", manager, "--node", "SP-01-L01", "--to", "READY")
    attempt = start(manager)
    pass_result(attempt)
    fail_review(attempt)

    # PASS must still be refused -- the gate itself was never the problem.
    assert run(
        "transition", manager, "--node", "SP-01-L01", "--to", "VERIFYING",
        "--evidence", attempt / "result.yaml",
    )["new"] == "VERIFYING"
    blocked = run(
        "transition", manager, "--node", "SP-01-L01", "--to", "PASS",
        "--evidence", attempt / "result.yaml", ok=False,
    )
    assert "independent passing" in blocked["error"]

    # The verifier's FAIL must open the repair loop.
    record_feedback(attempt)
    run("transition", manager, "--node", "SP-01-L01", "--to", "FAIL")
    run("reissue-order", manager, "--task-id", "SP-01-L01", "--feedback", attempt / "feedback.yaml")
    second = start(manager, agent="worker-2")
    assert second.name == "002"


def test_worker_pass_with_only_passing_reviews_still_cannot_be_failed(tmp_path: Path) -> None:
    """The new demotion path must not become a general escape hatch."""
    _, manager = scaffold(tmp_path)
    add_task(manager, "SP-01-L01", "outputs/goal-graph-test/a.txt")
    run("transition", manager, "--node", "SP-01-L01", "--to", "READY")
    attempt = start(manager)
    pass_result(attempt)
    pass_review(attempt)
    rejected = record_feedback(attempt, ok=False)
    assert "PASS attempts" in rejected["error"]


def test_worker_cannot_self_demote_with_its_own_fail_review(tmp_path: Path) -> None:
    """Demotion requires a DISTINCT reviewer, mirroring the promotion path."""
    _, manager = scaffold(tmp_path)
    add_task(manager, "SP-01-L01", "outputs/goal-graph-test/a.txt")
    run("transition", manager, "--node", "SP-01-L01", "--to", "READY")
    attempt = start(manager)
    pass_result(attempt)
    rejected = fail_review(attempt, review_id="self-fail", agent="worker-1", ok=False)
    assert "must differ from author" in rejected["error"]
    # No review exists, so the demotion path stays shut.
    still_shut = record_feedback(attempt, ok=False)
    assert "PASS attempts" in still_shut["error"]


# ---------------------------------------------------------------------------
# amend-schedule (DU-01 (a1), PPC 2026-11-03): schedule-amend verb with a durable record
# ---------------------------------------------------------------------------

def _amend(target: Path, *extra: object, ok: bool = True) -> dict:
    return run("amend-schedule", target, *extra, ok=ok)


def test_amend_schedule_manager_updates_both_books_and_records(tmp_path: Path) -> None:
    goal, manager = scaffold(tmp_path)
    result = _amend(manager, "--expected-revision", 0, "--expected-parent-revision", 1,
                    "--effort-minutes", 70, "--verification-reserve", 14, "--reason", "round 2 sizing")
    assert result["revision"] == 1 and result["parent"]["revision_to"] == 2
    t = yaml.safe_load(manager.read_text())
    g = yaml.safe_load((goal / "goal-ledger.yaml").read_text())
    assert t["schedule"]["agent_effort_budget_minutes"] == 70
    assert t["schedule"]["verification_reserve_minutes"] == 14
    assert g["graph"]["nodes"][0]["allocation"]["agent_effort_budget_minutes"] == 70
    (record,) = t["schedule_amendments"]
    assert record["fields"]["agent_effort_budget_minutes"] == {"from": 60, "to": 70}
    assert record["reason"] == "round 2 sizing" and record["revision_from"] == 0 and record["revision_to"] == 1
    assert record["parent"] == {"ledger_id": "G-20260802-test", "revision_from": 1, "revision_to": 2}
    run("validate", goal)


def test_amend_schedule_goal_level_records_on_goal(tmp_path: Path) -> None:
    goal, _ = scaffold(tmp_path)
    result = _amend(goal, "--expected-revision", 1, "--effort-minutes", 150, "--verification-reserve", 30,
                    "--deadline", "2026-12-01T00:00:00+00:00", "--reason", "goal headroom")
    assert result["parent"] is None
    g = yaml.safe_load((goal / "goal-ledger.yaml").read_text())
    assert g["schedule"]["agent_effort_budget_minutes"] == 150 and g["revision"] == 2
    assert g["schedule_amendments"][0]["fields"]["deadline_at"]["to"] == "2026-12-01T00:00:00+00:00"
    run("validate", goal)


def test_amend_schedule_revision_guards_write_nothing(tmp_path: Path) -> None:
    goal, manager = scaffold(tmp_path)
    before = {p: p.read_bytes() for p in (manager, goal / "goal-ledger.yaml")}
    stale = _amend(manager, "--expected-revision", 5, "--expected-parent-revision", 1,
                   "--effort-minutes", 70, "--reason", "x", ok=False)
    assert "revision mismatch" in stale["error"]
    missing = _amend(manager, "--expected-revision", 0, "--effort-minutes", 70, "--reason", "x", ok=False)
    assert "--expected-parent-revision" in missing["error"]
    no_rev = _amend(manager, "--effort-minutes", 70, "--reason", "x", ok=False)
    assert "--expected-revision" in no_rev["error"]
    blank = _amend(manager, "--expected-revision", 0, "--deadline", "2026-12-01T00:00:00+00:00", "--reason", " ", ok=False)
    assert "reason" in blank["error"]
    same = _amend(manager, "--expected-revision", 0, "--expected-parent-revision", 1,
                  "--effort-minutes", 60, "--reason", "x", ok=False)
    assert "no field changes" in same["error"]
    assert all(p.read_bytes() == data for p, data in before.items())
    # deadline-only manager amendment touches no mirrored allocation, so no parent revision is needed
    _amend(manager, "--expected-revision", 0, "--deadline", "2026-12-01T00:00:00+00:00", "--reason", "x")
    assert (goal / "goal-ledger.yaml").read_bytes() == before[goal / "goal-ledger.yaml"]


@pytest.mark.parametrize("extra, fragment", [
    (("--effort-minutes", 100, "--verification-reserve", 20), "subproject effort allocations consume verification reserve"),
    (("--verification-reserve", 5), "verification reserve is below 20%"),
])
def test_amend_schedule_refuses_new_validate_errors_and_restores(tmp_path: Path, extra, fragment) -> None:
    goal, manager = scaffold(tmp_path)
    before = {p: p.read_bytes() for p in (manager, goal / "goal-ledger.yaml")}
    refused = _amend(manager, "--expected-revision", 0, "--expected-parent-revision", 1, *extra,
                     "--reason", "over-allocate", ok=False)
    assert "files restored" in refused["error"] and fragment in refused["error"]
    assert all(p.read_bytes() == data for p, data in before.items())


def test_amend_schedule_refuses_manager_deadline_past_goal(tmp_path: Path) -> None:
    goal, manager = scaffold(tmp_path)
    _amend(goal, "--expected-revision", 1, "--deadline", "2026-10-01T00:00:00+00:00", "--reason", "goal deadline")
    before = manager.read_bytes()
    refused = _amend(manager, "--expected-revision", 0, "--deadline", "2026-10-22T00:00:00+00:00", "--reason", "late", ok=False)
    assert "deadline exceeds goal" in refused["error"]
    assert manager.read_bytes() == before


def test_amend_schedule_refuses_pass_node(tmp_path: Path) -> None:
    goal, manager = scaffold(tmp_path)
    goal_path = goal / "goal-ledger.yaml"
    data = yaml.safe_load(goal_path.read_text())
    data["graph"]["nodes"][0]["status"] = "PASS"
    goal_path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    refused = _amend(manager, "--expected-revision", 0, "--deadline", "2026-12-01T00:00:00+00:00", "--reason", "x", ok=False)
    assert "frozen" in refused["error"]


def test_amend_schedule_clears_child_overflow_rehearsal(tmp_path: Path) -> None:
    """The PPC round-2 shape: orders overflow a manager's execution budget; the amendment clears it."""
    goal, manager = scaffold(tmp_path, manager_effort=40, manager_reserve=8)
    goal_path = goal / "goal-ledger.yaml"
    for index in range(1, 4):
        add_task(manager, f"SP-01-L0{index}", f"outputs/goal-graph-test/{index}.txt")
    overflow = run("validate", goal, ok=False)
    assert any("child effort consumes verification reserve" in e for e in overflow["errors"])
    t_rev = yaml.safe_load(manager.read_text())["revision"]
    g_rev = yaml.safe_load(goal_path.read_text())["revision"]
    result = _amend(manager, "--expected-revision", t_rev, "--expected-parent-revision", g_rev,
                    "--effort-minutes", 60, "--verification-reserve", 12, "--reason", "fit round-2 orders")
    assert any("child effort consumes verification reserve" in e for e in result["cleared_errors"])
    run("validate", goal)


def test_amend_schedule_input_guards(tmp_path: Path) -> None:
    goal, manager = scaffold(tmp_path)
    before = {p: p.read_bytes() for p in (manager, goal / "goal-ledger.yaml")}
    zero = _amend(manager, "--expected-revision", 0, "--verification-reserve", 0, "--reason", "x", ok=False)
    assert ">= 1" in zero["error"]
    bad = _amend(manager, "--expected-revision", 0, "--deadline", "next tuesday", "--reason", "x", ok=False)
    assert "invalid ISO-8601" in bad["error"]
    stale_parent = _amend(manager, "--expected-revision", 0, "--expected-parent-revision", 9,
                          "--effort-minutes", 70, "--reason", "x", ok=False)
    assert "revision mismatch" in stale_parent["error"]
    assert all(p.read_bytes() == data for p, data in before.items())


def test_amend_schedule_refuses_pass_goal(tmp_path: Path) -> None:
    goal, _ = scaffold(tmp_path)
    goal_path = goal / "goal-ledger.yaml"
    data = yaml.safe_load(goal_path.read_text())
    data["status"] = "PASS"
    goal_path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    refused = _amend(goal, "--expected-revision", 1, "--effort-minutes", 150, "--reason", "x", ok=False)
    assert "frozen" in refused["error"]


def test_amend_schedule_nested_child_manager_mirrors_parent_manager(tmp_path: Path) -> None:
    goal, manager = scaffold(tmp_path)
    run("add-child-manager", manager, "--subproject-id", "SP-01-T01", "--owner", "manager-child",
        "--objective", "nested", "--wall-minutes", 20, "--effort-minutes", 20, "--verification-reserve", 4,
        "--write-scope", "outputs/goal-graph-test")
    child = next(goal.glob("subprojects/**/SP-01-T01/ledger.yaml"))
    p_rev = yaml.safe_load(manager.read_text())["revision"]
    goal_before = (goal / "goal-ledger.yaml").read_bytes()
    result = _amend(child, "--expected-revision", 0, "--expected-parent-revision", p_rev,
                    "--effort-minutes", 25, "--verification-reserve", 5, "--reason", "nested")
    assert result["parent"]["ledger_id"] == "SP-01"
    parent = yaml.safe_load(manager.read_text())
    entry = next(c for c in parent["children"] if c.get("subproject_id") == "SP-01-T01")
    assert entry["allocation"]["agent_effort_budget_minutes"] == 25
    assert (goal / "goal-ledger.yaml").read_bytes() == goal_before


def test_amend_schedule_restores_both_files_when_parent_write_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    goal, manager = scaffold(tmp_path)
    goal_path = goal / "goal-ledger.yaml"
    before = {p: p.read_bytes() for p in (manager, goal_path)}
    module = load_ledger_module()
    real = module.atomic_yaml
    calls = {"n": 0}

    def flaky(path, data, **kw):
        calls["n"] += 1
        if calls["n"] == 2:
            raise OSError("simulated parent write failure")
        return real(path, data, **kw)

    monkeypatch.setattr(module, "atomic_yaml", flaky)
    args = module.parser().parse_args([
        "amend-schedule", str(manager), "--expected-revision", "0", "--expected-parent-revision", "1",
        "--effort-minutes", "70", "--verification-reserve", "14", "--reason", "x"])
    with pytest.raises(OSError):
        args.func(args)
    assert all(p.read_bytes() == data for p, data in before.items())


# ---------------------------------------------------------------------------
# supersede + amend-gate (PPC 2026-11-05, user ruling "D-27 중단, DU-06 (i), P1로 간다"):
# spec §13 SKIPPED made reachable with a durable record; gate criterion amendment with a record.
# Only PASS satisfies a dependency (spec §13) — unchanged.
# ---------------------------------------------------------------------------

def _supersede(manager: Path, node: str, *extra: object, rev: int = 1, ok: bool = True) -> dict:
    return run("supersede", manager, "--expected-revision", rev, "--node", node,
               "--reason", "user ruling", "--impact", "no downstream output", *extra, ok=ok)


def test_supersede_draft_task_records_and_validates(tmp_path: Path) -> None:
    goal, manager = scaffold(tmp_path)
    add_task(manager, "SP-01-L01", "outputs/goal-graph-test/a.txt")
    result = _supersede(manager, "SP-01-L01", "--evidence", goal / "goal-ledger.yaml")
    assert result["old"] == "DRAFT" and result["new"] == "SKIPPED" and result["revision"] == 2
    t = yaml.safe_load(manager.read_text())
    assert t["children"][0]["status"] == "SKIPPED"
    (rec,) = t["supersessions"]
    assert rec["node_id"] == "SP-01-L01" and rec["from_status"] == "DRAFT" and rec["node_type"] == "worker"
    assert rec["superseded_by"] is None and rec["revision_from"] == 1 and rec["revision_to"] == 2
    assert rec["impact"] == "no downstream output"
    assert run("validate", goal)["error_count"] == 0


def test_supersede_guards_write_nothing(tmp_path: Path) -> None:
    goal, manager = scaffold(tmp_path)
    add_task(manager, "SP-01-L01", "outputs/goal-graph-test/a.txt")
    before = manager.read_bytes()
    ev = ("--evidence", goal / "goal-ledger.yaml")
    assert "revision" in _supersede(manager, "SP-01-L01", *ev, rev=7, ok=False)["error"]
    assert "--evidence" in _supersede(manager, "SP-01-L01", ok=False)["error"]
    assert "unknown child" in _supersede(manager, "SP-01-L99", *ev, ok=False)["error"]
    assert "itself" in _supersede(manager, "SP-01-L01", *ev, "--superseded-by", "SP-01-L01", ok=False)["error"]
    assert "missing" in _supersede(manager, "SP-01-L01", *ev, "--superseded-by", "SP-01-L77", ok=False)["error"]
    blank = run("supersede", manager, "--expected-revision", 1, "--node", "SP-01-L01", "--reason", " ",
                "--impact", "x", *ev, ok=False)
    assert "--reason" in blank["error"]
    assert manager.read_bytes() == before


def test_supersede_refuses_started_or_finished_children(tmp_path: Path) -> None:
    goal, manager = scaffold(tmp_path)
    add_task(manager, "SP-01-L01", "outputs/goal-graph-test/a.txt")
    run("transition", manager, "--expected-revision", 1, "--node", "SP-01-L01", "--to", "READY")
    start(manager)
    rejected = _supersede(manager, "SP-01-L01", "--evidence", goal / "goal-ledger.yaml", rev=3, ok=False)
    assert "only DRAFT/READY/BLOCKED" in rejected["error"]


def test_skipped_never_satisfies_a_dependency(tmp_path: Path) -> None:
    goal, manager = scaffold(tmp_path)
    add_task(manager, "SP-01-L01", "outputs/goal-graph-test/a.txt")
    add_task(manager, "SP-01-L02", "outputs/goal-graph-test/b.txt", "SP-01-L01")
    _supersede(manager, "SP-01-L01", "--evidence", goal / "goal-ledger.yaml", rev=2)
    assert "SP-01-L02" not in run("ready", manager)["ready"]
    refused = run("transition", manager, "--expected-revision", 3, "--node", "SP-01-L02", "--to", "READY", ok=False)
    assert "dependencies must PASS" in refused["error"]


def test_supersede_with_replacement_records_successor(tmp_path: Path) -> None:
    goal, manager = scaffold(tmp_path)
    add_task(manager, "SP-01-L01", "outputs/goal-graph-test/a.txt")
    add_task(manager, "SP-01-L01R", "outputs/goal-graph-test/a2.txt")
    _supersede(manager, "SP-01-L01", "--evidence", goal / "goal-ledger.yaml", "--superseded-by", "SP-01-L01R", rev=2)
    t = yaml.safe_load(manager.read_text())
    assert t["supersessions"][0]["superseded_by"] == "SP-01-L01R"
    refused = _supersede(manager, "SP-01-L01R", "--evidence", goal / "goal-ledger.yaml",
                         "--superseded-by", "SP-01-L01", rev=3, ok=False)
    assert "SKIPPED" in refused["error"]
    assert run("validate", goal)["error_count"] == 0


def test_validate_flags_skipped_without_record_and_orphan_record(tmp_path: Path) -> None:
    goal, manager = scaffold(tmp_path)
    add_task(manager, "SP-01-L01", "outputs/goal-graph-test/a.txt")
    add_task(manager, "SP-01-L02", "outputs/goal-graph-test/b.txt")
    t = yaml.safe_load(manager.read_text())
    t["children"][0]["status"] = "SKIPPED"
    t["supersessions"] = [{
        "superseded_at": "2026-11-05T00:00:00+00:00", "node_id": "SP-01-L02", "node_type": "worker",
        "from_status": "DRAFT", "reason": "r", "impact": "i", "evidence": ["x"], "superseded_by": None,
        "revision_from": 1, "revision_to": 2,
    }]
    manager.write_text(yaml.safe_dump(t, sort_keys=False))
    errors = run("validate", goal, ok=False)["errors"]
    assert any("SP-01-L01 is SKIPPED without a supersession record" in e for e in errors)
    assert any("supersession record for SP-01-L02 does not match" in e for e in errors)


def test_subproject_pass_accepts_recorded_skip_only(tmp_path: Path) -> None:
    goal, manager = scaffold(tmp_path)
    add_task(manager, "SP-01-L01", "outputs/goal-graph-test/a.txt")
    gl = goal / "goal-ledger.yaml"
    for rev, to in ((1, "READY"), (2, "RUNNING"), (3, "VERIFYING")):
        run("transition", gl, "--expected-revision", rev, "--node", "SP-01", "--to", to)
    run("record-manager-review", manager.parent, "--review-id", "r1", "--agent-id", "manager-verifier-1",
        "--actual-model", "m", "--verdict", "PASS", "--form-check", "f", "--intent-check", "i", "--evidence", gl)
    review = manager.parent / "reports/manager-review-r1.yaml"
    blocked = run("transition", gl, "--expected-revision", 4, "--node", "SP-01", "--to", "PASS",
                  "--evidence", review, ok=False)
    assert "every child" in blocked["error"]
    _supersede(manager, "SP-01-L01", "--evidence", gl)
    assert run("transition", gl, "--expected-revision", 4, "--node", "SP-01", "--to", "PASS",
               "--evidence", review)["new"] == "PASS"
    assert run("validate", goal)["error_count"] == 0


def test_supersede_restores_file_when_validate_gains_an_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    goal, manager = scaffold(tmp_path)
    add_task(manager, "SP-01-L01", "outputs/goal-graph-test/a.txt")
    module = load_ledger_module()
    real = module.validate_root
    calls = {"n": 0}

    def fake(root):
        calls["n"] += 1
        return real(root) + (["injected"] if calls["n"] > 1 else [])

    monkeypatch.setattr(module, "validate_root", fake)
    before = manager.read_bytes()
    args = module.parser().parse_args(["supersede", str(manager), "--expected-revision", "1", "--node", "SP-01-L01",
                                       "--reason", "r", "--impact", "i", "--evidence", str(goal / "goal-ledger.yaml")])
    with pytest.raises(module.LedgerError, match="injected"):
        args.func(args)
    assert manager.read_bytes() == before


def test_amend_gate_records_and_keeps_dependencies(tmp_path: Path) -> None:
    state = tmp_path / "state"
    run("init", "--state-root", state, "--goal-id", "G-20260802-gate", "--objective", "gate",
        "--effort-minutes", 100, "--verification-reserve", 20, "--write-scope", "outputs/goal-graph-test")
    goal = state / "G-20260802-gate"
    gl = goal / "goal-ledger.yaml"
    run("add-gate", goal, "--gate-id", "GATE-01", "--criterion", "first")
    run("add-gate", goal, "--gate-id", "GATE-02", "--criterion", "check ran once", "--depends-on", "GATE-01")
    rev = yaml.safe_load(gl.read_text())["revision"]
    result = run("amend-gate", goal, "--expected-revision", rev, "--gate-id", "GATE-02",
                 "--criterion", "stop recorded", "--reason", "user ruling", "--evidence", gl)
    g = yaml.safe_load(gl.read_text())
    gate = next(x for x in g["global_gates"] if x["gate_id"] == "GATE-02")
    assert gate["criterion"] == "stop recorded" and gate["status"] == "DRAFT" and gate["dependencies"] == ["GATE-01"]
    (rec,) = g["gate_amendments"]
    assert rec["criterion"] == {"from": "check ran once", "to": "stop recorded"} and rec["revision_to"] == result["revision"]
    assert "dependencies must PASS" in run("pass-gate", goal, "--expected-revision", result["revision"],
                                           "--gate-id", "GATE-02", "--evidence", gl, ok=False)["error"]
    assert run("validate", goal)["error_count"] == 0


def test_amend_gate_guards(tmp_path: Path) -> None:
    state = tmp_path / "state"
    run("init", "--state-root", state, "--goal-id", "G-20260802-gate", "--objective", "gate",
        "--effort-minutes", 100, "--verification-reserve", 20, "--write-scope", "outputs/goal-graph-test")
    goal = state / "G-20260802-gate"
    gl = goal / "goal-ledger.yaml"
    run("add-gate", goal, "--gate-id", "GATE-01", "--criterion", "first")
    rev = yaml.safe_load(gl.read_text())["revision"]
    before = gl.read_bytes()
    base = ("amend-gate", goal, "--gate-id", "GATE-01", "--reason", "r")
    assert "--evidence" in run(*base, "--expected-revision", rev, "--criterion", "x", ok=False)["error"]
    assert "unchanged" in run(*base, "--expected-revision", rev, "--criterion", "first", "--evidence", gl, ok=False)["error"]
    assert "unknown global gate" in run("amend-gate", goal, "--gate-id", "GATE-09", "--reason", "r", "--expected-revision", rev,
                                        "--criterion", "x", "--evidence", gl, ok=False)["error"]
    assert gl.read_bytes() == before
    run("pass-gate", goal, "--expected-revision", rev, "--gate-id", "GATE-01", "--evidence", gl)
    assert "only a DRAFT gate" in run(*base, "--expected-revision", rev + 1, "--criterion", "x", "--evidence", gl, ok=False)["error"]


def test_supersede_refuses_a_node_with_attempt_history(tmp_path: Path) -> None:
    goal, manager = scaffold(tmp_path)
    add_task(manager, "SP-01-L01", "outputs/goal-graph-test/a.txt")
    t = yaml.safe_load(manager.read_text())
    t["children"][0]["status"] = "READY"
    t["children"][0]["current_attempt"] = 1
    manager.write_text(yaml.safe_dump(t, sort_keys=False))
    rejected = _supersede(manager, "SP-01-L01", "--evidence", goal / "goal-ledger.yaml", ok=False)
    assert "attempt history" in rejected["error"]


# --- Rename 2026-12-03 (option B): Sol/Terra/Luna -> conductor/manager/worker -----------------
# The legacy tree below was produced by the pre-rename engine, so these tests check the new engine
# against real legacy output rather than against a reverse mapping of its own output.

OLD_VOCABULARY = re.compile(r"(?i)terra|luna|\bsol\b")


def materialize_legacy(tmp_path: Path) -> Path:
    state = tmp_path / "state"
    goal = state / LEGACY_GOAL_ID
    for relative, text in LEGACY_TREE.items():
        path = goal / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text.replace("@STATE@", str(state)), encoding="utf-8")
    return goal


def test_legacy_vocabulary_ledger_loads_and_validates(tmp_path: Path) -> None:
    goal = materialize_legacy(tmp_path)
    manager = goal / "subprojects/SP-01/ledger.yaml"
    legacy_goal = yaml.safe_load((goal / "goal-ledger.yaml").read_text())
    legacy_manager = yaml.safe_load(manager.read_text())
    assert legacy_goal["identity"]["owner"] == "sol"
    assert "owner_terra" in legacy_goal["graph"]["nodes"][0]
    assert [child["type"] for child in legacy_manager["children"]] == ["luna", "luna", "terra"]
    assert run("validate", goal)["error_count"] == 0
    assert load_ledger_module().validate_root(goal) == []
    rows = {row["id"]: row for row in run("status", goal)["nodes"]}
    assert rows["SP-01-L01"]["status"] == "PASS" and rows["SP-01-L01"]["attempt"] == 1  # legacy "luna" read as a worker task
    assert "attempt" not in rows["SP-01-C1"]  # legacy "terra" child read as a manager node
    assert run("ready", goal / "goal-ledger.yaml")["ready"] == []  # legacy "sol" owner selects the goal graph
    assert run("doctor", goal, "--fail-on", "never")["ok"] is True

    # The aliases are load-bearing, not vacuous: a legacy task's order is still checked as a task order,
    # and a legacy seat on the wrong category is still refused.
    order = goal / "subprojects/SP-01/tasks/SP-01-L01/orders/001.yaml"
    order.write_text(order.read_text() + "# tampered\n", encoding="utf-8")
    assert "SP-01-L01 immutable order digest mismatch" in run("validate", goal, ok=False)["errors"]
    order.write_text(LEGACY_TREE["subprojects/SP-01/tasks/SP-01-L01/orders/001.yaml"], encoding="utf-8")
    edit_yaml(manager, lambda d: d["usage"]["events"][2].update(category="execution"))
    assert any("invalid seat/category: luna-verifier/execution" in error for error in run("validate", goal, ok=False)["errors"])
    manager.write_text(LEGACY_TREE["subprojects/SP-01/ledger.yaml"], encoding="utf-8")
    edit_yaml(goal / "goal-ledger.yaml", lambda d: d["graph"]["nodes"][0].update(owner_terra="someone-else"))
    assert "SP-01 PASS lacks independent manager review" in run("validate", goal, ok=False)["errors"]
    (goal / "goal-ledger.yaml").write_text(LEGACY_TREE["goal-ledger.yaml"], encoding="utf-8")

    # A write to a legacy ledger keeps its vocabulary: finish bumps updated_at (legacy owner "sol" is
    # the conductor) and touches no other file.
    before = sha_tree(goal)
    run("finish", goal)
    after = sha_tree(goal)
    assert {key for key in before if before[key] != after[key]} == {"goal-ledger.yaml"}
    finished = yaml.safe_load((goal / "goal-ledger.yaml").read_text())
    assert finished["status"] == "PASS" and finished["identity"]["owner"] == "sol"
    assert finished["revision"] == legacy_goal["revision"] + 1
    assert finished["identity"]["updated_at"] != legacy_goal["identity"]["updated_at"]  # fixture timestamp is in the past
    assert finished["graph"] == legacy_goal["graph"] and finished["usage"] == legacy_goal["usage"]
    assert run("validate", goal)["error_count"] == 0


def test_new_ledger_writes_only_new_names(tmp_path: Path) -> None:
    state = tmp_path / "state"
    run("init", "--state-root", state, "--goal-id", "G-20261203-fresh", "--objective", "fresh goal",
        "--wall-minutes", 60, "--effort-minutes", 100, "--verification-reserve", 20, "--write-scope", "outputs/goal-graph-test")
    goal = state / "G-20261203-fresh"
    assert run("add-manager", goal, "--subproject-id", "SP-01", "--owner", "mgr-author", "--objective", "fresh subproject",
               "--wall-minutes", 30, "--effort-minutes", 60, "--verification-reserve", 12, "--concurrency", 2,
               "--write-scope", "outputs/goal-graph-test")["action"] == "add-manager"
    sp = goal / "subprojects/SP-01"
    manager = sp / "ledger.yaml"
    add_task(manager, "SP-01-L01", "outputs/goal-graph-test/a.txt")
    add_task(manager, "SP-01-L02", "outputs/goal-graph-test/b.txt")
    run("transition", manager, "--node", "SP-01-L01", "--to", "READY")
    attempt = start(manager)
    pass_result(attempt)
    run("transition", manager, "--node", "SP-01-L01", "--to", "VERIFYING")
    review = pass_review(attempt)
    run("transition", manager, "--node", "SP-01-L01", "--to", "PASS", "--evidence", review["review"])
    run("supersede", manager, "--expected-revision", yaml.safe_load(manager.read_text())["revision"], "--node", "SP-01-L02",
        "--reason", "not needed", "--impact", "none", "--evidence", goal / "evidence-index.yaml")
    run("add-child-manager", manager, "--subproject-id", "SP-01-C1", "--owner", "mgr-child", "--objective", "nested",
        "--wall-minutes", 20, "--effort-minutes", 15, "--verification-reserve", 3, "--write-scope", "outputs/goal-graph-test/c")
    child = sp / "subprojects/SP-01-C1"
    run("record-manager-escalation", child, "--root-contract-field", "manager_budget", "--observed", "budget tight",
        "--decision-required", "raise budget", "--evidence", child / "ledger.yaml", "--requested-by", "mgr-child")
    for to in ("READY", "RUNNING", "VERIFYING"):
        run("transition", manager, "--node", "SP-01-C1", "--to", to)
    child_review = run("record-manager-review", child, "--review-id", "r1", "--agent-id", "check-2", "--actual-model", "model-y",
                       "--verdict", "PASS", "--form-check", "schema", "--intent-check", "outcome", "--evidence", child / "ledger.yaml")
    assert Path(child_review["review"]).name == "manager-review-r1.yaml"
    run("transition", manager, "--node", "SP-01-C1", "--to", "PASS", "--evidence", child_review["review"])
    for seat, category in (("worker-executor", "execution"), ("manager", "execution"), ("worker-verifier", "verification"),
                           ("manager-verifier", "verification"), ("manager", "integration")):
        run("record-usage", manager, "--agent-id", "acct", "--seat", seat, "--category", category,
            "--wall-minutes", 1, "--effort-minutes", 1, "--evidence", goal / "evidence-index.yaml")
    for to in ("READY", "RUNNING", "VERIFYING"):
        run("transition", goal / "goal-ledger.yaml", "--node", "SP-01", "--to", to)
    sp_review = run("record-manager-review", sp, "--review-id", "r1", "--agent-id", "check-3", "--actual-model", "model-y",
                    "--verdict", "PASS", "--form-check", "schema", "--intent-check", "outcome", "--evidence", manager)
    run("transition", goal / "goal-ledger.yaml", "--node", "SP-01", "--to", "PASS", "--evidence", sp_review["review"])
    run("record-usage", goal / "goal-ledger.yaml", "--agent-id", "acct", "--seat", "conductor", "--category", "integration",
        "--wall-minutes", 1, "--effort-minutes", 1, "--evidence", goal / "evidence-index.yaml")
    run("add-gate", goal, "--gate-id", "G1", "--criterion", "fresh goal is complete")
    run("pass-gate", goal, "--gate-id", "G1", "--evidence", goal / "evidence-index.yaml")
    run("finish", goal)
    assert run("validate", goal)["error_count"] == 0

    written = {path: path.read_text() for path in goal.rglob("*") if path.is_file()}
    assert len(written) >= 12
    offenders = {str(path.relative_to(goal)): OLD_VOCABULARY.findall(text) for path, text in written.items() if OLD_VOCABULARY.search(text)}
    assert offenders == {}
    assert not any("terra" in str(path) for path in written)
    goal_data = yaml.safe_load((goal / "goal-ledger.yaml").read_text())
    assert goal_data["identity"]["owner"] == "conductor" and "owner_manager" in goal_data["graph"]["nodes"][0]
    manager_data = yaml.safe_load(manager.read_text())
    assert manager_data["identity"]["owner"] == manager_data["identity"]["role"] == "manager"
    assert [c["type"] for c in manager_data["children"]] == ["worker", "worker", "manager"]
    assert manager_data["supersessions"][0]["node_type"] == "worker"
    assert yaml.safe_load((child / "reports/escalation.yaml").read_text())["root_contract_field"] == "manager_budget"


def test_mixed_legacy_and_new_records_and_report_files(tmp_path: Path) -> None:
    goal = materialize_legacy(tmp_path)
    goal_path = goal / "goal-ledger.yaml"
    manager = goal / "subprojects/SP-01/ledger.yaml"
    legacy_goal = yaml.safe_load(goal_path.read_text())
    legacy_manager = yaml.safe_load(manager.read_text())

    # New records in legacy ledgers: a new subproject node in the legacy goal ledger, and a new usage
    # event (legacy seat spelled on input) in the legacy manager ledger.
    run("add-manager", goal, "--subproject-id", "SP-02", "--owner", "mgr-two", "--objective", "new subproject",
        "--wall-minutes", 20, "--effort-minutes", 20, "--verification-reserve", 4, "--write-scope", "outputs/goal-graph-test/d")
    run("record-usage", manager, "--agent-id", "acct", "--seat", "luna-worker", "--category", "execution",
        "--wall-minutes", 1, "--effort-minutes", 1, "--evidence", goal / "evidence-index.yaml")
    sp2 = goal / "subprojects/SP-02"
    for to in ("READY", "RUNNING", "VERIFYING"):
        run("transition", goal_path, "--node", "SP-02", "--to", to)
    review = run("record-manager-review", sp2, "--review-id", "r2", "--agent-id", "check-4", "--actual-model", "model-y",
                 "--verdict", "PASS", "--form-check", "schema", "--intent-check", "outcome", "--evidence", sp2 / "ledger.yaml")
    run("transition", goal_path, "--node", "SP-02", "--to", "PASS", "--evidence", review["review"])
    assert run("validate", goal)["error_count"] == 0

    mixed_goal = yaml.safe_load(goal_path.read_text())
    assert mixed_goal["identity"]["owner"] == "sol"  # existing record keeps its vocabulary
    assert mixed_goal["graph"]["nodes"][0] == legacy_goal["graph"]["nodes"][0]
    assert "owner_terra" in mixed_goal["graph"]["nodes"][0] and "owner_manager" not in mixed_goal["graph"]["nodes"][0]
    assert "owner_manager" in mixed_goal["graph"]["nodes"][1] and "owner_terra" not in mixed_goal["graph"]["nodes"][1]
    mixed_manager = yaml.safe_load(manager.read_text())
    assert mixed_manager["usage"]["events"][:-1] == legacy_manager["usage"]["events"]
    assert mixed_manager["usage"]["events"][-1]["seat"] == "worker-executor"
    assert mixed_manager["children"] == legacy_manager["children"]
    assert yaml.safe_load((sp2 / "ledger.yaml").read_text())["identity"]["owner"] == "manager"

    legacy_review = goal / "subprojects/SP-01/reports/terra-review-r1.yaml"
    new_review = sp2 / "reports/manager-review-r2.yaml"
    assert legacy_review.is_file() and new_review.is_file()
    # Both report prefixes are collected and schema-validated.
    for path in (legacy_review, new_review):
        edit_yaml(path, lambda d: d.update(seat="bogus-seat"))
    errors = run("validate", goal, ok=False)["errors"]
    assert any(error.startswith(f"{legacy_review}:") for error in errors)
    assert any(error.startswith(f"{new_review}:") for error in errors)


def test_legacy_cli_aliases_still_work_and_write_new_names(tmp_path: Path) -> None:
    state = tmp_path / "state"
    run("init", "--state-root", state, "--goal-id", "G-20261203-alias", "--objective", "alias goal",
        "--wall-minutes", 60, "--effort-minutes", 100, "--verification-reserve", 20, "--write-scope", "outputs/goal-graph-test")
    goal = state / "G-20261203-alias"
    added = run("add-terra", goal, "--subproject-id", "SP-01", "--owner", "mgr-author", "--objective", "via old verb",
                "--wall-minutes", 30, "--effort-minutes", 60, "--verification-reserve", 12, "--concurrency", 2,
                "--write-scope", "outputs/goal-graph-test")
    assert added["action"] == "add-manager"
    manager = goal / "subprojects/SP-01/ledger.yaml"
    node = yaml.safe_load((goal / "goal-ledger.yaml").read_text())["graph"]["nodes"][0]
    assert node["owner_manager"] == "mgr-author" and "owner_terra" not in node
    nested = run("add-child-terra", manager, "--subproject-id", "SP-01-C1", "--owner", "mgr-child", "--objective", "nested",
                 "--wall-minutes", 20, "--effort-minutes", 20, "--verification-reserve", 4, "--write-scope", "outputs/goal-graph-test/c")
    assert nested["action"] == "add-child-manager"
    assert yaml.safe_load(manager.read_text())["children"][0]["type"] == "manager"
    child = goal / "subprojects/SP-01/subprojects/SP-01-C1"
    escalation = run("record-terra-escalation", child, "--root-contract-field", "cross_terra_scope", "--observed", "scope clash",
                     "--decision-required", "pick owner", "--evidence", child / "ledger.yaml", "--requested-by", "mgr-child")
    assert escalation["action"] == "record-manager-escalation"
    assert yaml.safe_load(Path(escalation["escalation"]).read_text())["root_contract_field"] == "cross_manager_scope"
    review = run("record-terra-review", child, "--review-id", "r1", "--agent-id", "check-2", "--actual-model", "model-y",
                 "--verdict", "FAIL", "--evidence", child / "ledger.yaml")
    assert review["action"] == "record-manager-review" and Path(review["review"]).name == "manager-review-r1.yaml"
    assert yaml.safe_load(Path(review["review"]).read_text())["seat"] == "manager-verifier"
    usage = run("record-usage", manager, "--agent-id", "acct", "--seat", "terra-verifier", "--category", "verification",
                "--wall-minutes", 1, "--effort-minutes", 1, "--evidence", goal / "evidence-index.yaml")
    assert usage["usage"]["events"][-1]["seat"] == "manager-verifier"
    add_task(manager, "SP-01-L01", "outputs/goal-graph-test/a.txt")
    run("transition", manager, "--node", "SP-01-L01", "--to", "READY")
    attempt = start(manager)
    pass_result(attempt)
    legacy_seat_review = run(
        "record-review", attempt, "--review-id", "legacy-seat", "--seat", "luna-verifier", "--agent-id", "verifier-1",
        "--actual-model", "model-y", "--verdict", "PASS", "--criterion-pass", f"C1={attempt / 'result.yaml'}",
        "--form-check", "schema", "--intent-check", "outcome", "--evidence", attempt / "result.yaml",
    )
    assert yaml.safe_load(Path(legacy_seat_review["review"]).read_text())["seat"] == "worker-verifier"
    assert run("validate", goal)["error_count"] == 0
    offenders = [path for path in goal.rglob("*") if path.is_file() and OLD_VOCABULARY.search(path.read_text())]
    assert offenders == []



def test_supersede_and_reissue_on_legacy_records_write_new_names(tmp_path: Path) -> None:
    goal, manager = scaffold(tmp_path)
    add_task(manager, "SP-01-L01", "outputs/goal-graph-test/a.txt")
    add_task(manager, "SP-01-L02", "outputs/goal-graph-test/b.txt")
    order = manager.parent / "tasks/SP-01-L01/orders/001.yaml"
    edit_yaml(order, lambda d: d["identity"].update(assigned_role="luna-worker"))  # legacy order record
    digest = hashlib.sha256(order.read_bytes()).hexdigest()

    def make_legacy(data: dict) -> None:
        for child in data["children"]:
            child["type"] = "luna"
        data["children"][0]["order_sha256"] = digest

    edit_yaml(manager, make_legacy)
    assert run("validate", goal)["error_count"] == 0
    run("supersede", manager, "--expected-revision", yaml.safe_load(manager.read_text())["revision"], "--node", "SP-01-L02",
        "--reason", "not needed", "--impact", "none", "--evidence", goal / "evidence-index.yaml")
    data = yaml.safe_load(manager.read_text())
    assert data["supersessions"][0]["node_type"] == "worker"  # new record: new name
    assert [child["type"] for child in data["children"]] == ["luna", "luna"]  # existing records untouched
    run("transition", manager, "--node", "SP-01-L01", "--to", "READY")
    first = start(manager)
    run("record-result", first, "--agent-id", "worker-1", "--actual-model", "gpt-5.6-manager", "--verdict", "FAIL",
        "--elapsed-minutes", 1, "--form-check", "schema", "--intent-check", "failed predicate")
    feedback = record_feedback(first)
    run("transition", manager, "--node", "SP-01-L01", "--to", "FAIL")
    frozen = order.read_bytes()
    reissued = Path(run("reissue-order", manager, "--task-id", "SP-01-L01", "--feedback", feedback["feedback"])["order"])
    assert order.read_bytes() == frozen
    assert yaml.safe_load(order.read_text())["identity"]["assigned_role"] == "luna-worker"
    assert yaml.safe_load(reissued.read_text())["identity"]["assigned_role"] == "worker-executor"
    assert run("validate", goal)["error_count"] == 0


LEGACY_GOAL_ID = "G-20260101-legacy"
# Generated by the pre-rename engine (backup lab/99_Archive/2026-12-03_goal-graph-rename/orig/ledger.py);
# every file is byte-exact so order digests still match. @STATE@ is the state root.
LEGACY_TREE = {
    'evidence-index.yaml': '''schema_version: 1
goal_id: G-20260101-legacy
revision: 0
evidence: []
''',
    'goal-ledger.yaml': '''schema_version: 1
revision: 8
identity:
  goal_id: G-20260101-legacy
  owner: sol
  parent_ledger_id: null
  created_at: '2026-12-03T04:52:08+00:00'
  updated_at: '2026-12-03T04:52:12+00:00'
contract:
  objective: legacy fixture
  assumptions: []
  inputs: []
  outputs: []
  write_scope:
  - outputs/goal-graph-test
  forbidden_paths: []
  authorization_scope: []
schedule:
  planned_start_at: '2026-12-03T04:52:08+00:00'
  deadline_at: null
  wall_clock_budget_minutes: 60
  agent_effort_budget_minutes: 100
  verification_reserve_minutes: 20
  max_concurrency: 4
  observation_interval_minutes: 15
usage:
  wall_clock_elapsed_minutes: 1
  agent_effort_minutes: 1
  verification_effort_minutes: 1
  events:
  - recorded_at: '2026-12-03T04:52:12+00:00'
    agent_id: acct
    seat: sol
    category: integration
    wall_clock_minutes: 1
    agent_effort_minutes: 1
    evidence: evidence-index.yaml
graph:
  nodes:
  - subproject_id: SP-01
    owner_terra: mgr-author
    objective: legacy subproject
    dependencies: []
    status: PASS
    allocation:
      wall_clock_budget_minutes: 30
      agent_effort_budget_minutes: 60
      concurrency_quota: 2
    ledger_path: subprojects/SP-01/ledger.yaml
    latest_report_path: null
    write_scope:
    - outputs/goal-graph-test
    evidence:
    - subprojects/SP-01/reports/terra-review-r1.yaml
global_gates:
- gate_id: G1
  criterion: fixture is complete
  dependencies: []
  status: PASS
  evidence:
  - evidence-index.yaml
status: DRAFT
verdict: null
unresolved: []
''',
    'subprojects/SP-01/ledger.yaml': '''schema_version: 1
revision: 17
identity:
  ledger_id: SP-01
  parent_ledger_id: G-20260101-legacy
  owner: terra
  role: terra
  depth: 1
contract:
  objective: legacy subproject
  assumptions: []
  inputs: []
  outputs: []
  write_scope:
  - outputs/goal-graph-test
  forbidden_paths: []
  dependencies: []
  provides: []
schedule:
  phase: 0
  wall_clock_budget_minutes: 30
  agent_effort_budget_minutes: 60
  deadline_at: null
  checkpoint_interval_minutes: 15
  concurrency_quota: 2
  verification_reserve_minutes: 12
usage:
  wall_clock_elapsed_minutes: 5
  agent_effort_minutes: 5
  verification_effort_minutes: 3
  events:
  - recorded_at: '2026-12-03T04:52:11+00:00'
    agent_id: acct
    seat: luna-worker
    category: execution
    wall_clock_minutes: 1
    agent_effort_minutes: 1
    evidence: evidence-index.yaml
  - recorded_at: '2026-12-03T04:52:11+00:00'
    agent_id: acct
    seat: terra-manager
    category: execution
    wall_clock_minutes: 1
    agent_effort_minutes: 1
    evidence: evidence-index.yaml
  - recorded_at: '2026-12-03T04:52:11+00:00'
    agent_id: acct
    seat: luna-verifier
    category: verification
    wall_clock_minutes: 1
    agent_effort_minutes: 1
    evidence: evidence-index.yaml
  - recorded_at: '2026-12-03T04:52:11+00:00'
    agent_id: acct
    seat: terra-verifier
    category: verification
    wall_clock_minutes: 1
    agent_effort_minutes: 1
    evidence: evidence-index.yaml
  - recorded_at: '2026-12-03T04:52:11+00:00'
    agent_id: acct
    seat: terra-manager
    category: integration
    wall_clock_minutes: 1
    agent_effort_minutes: 1
    evidence: evidence-index.yaml
children:
- task_id: SP-01-L01
  type: luna
  objective: produce a
  dependencies: []
  order_path: tasks/SP-01-L01/orders/001.yaml
  order_version: 1
  order_sha256: 9666df04b1e53844d5accd140300972c1716c87c098548df9f3f8a40402fa0fa
  write_scope:
  - outputs/goal-graph-test/a.txt
  status: PASS
  current_attempt: 1
  max_attempts: 2
  evidence:
  - subprojects/SP-01/tasks/SP-01-L01/attempts/001/reviews/rv1.yaml
- task_id: SP-01-L02
  type: luna
  objective: produce b
  dependencies: []
  order_path: tasks/SP-01-L02/orders/001.yaml
  order_version: 1
  order_sha256: 13a47e7711f1702896e5ee8aff79e2cc8cdba8babf20efad46f8f704a2b0b12f
  write_scope:
  - outputs/goal-graph-test/b.txt
  status: SKIPPED
  current_attempt: 0
  max_attempts: 2
  evidence: []
- subproject_id: SP-01-C1
  type: terra
  owner_terra: mgr-child
  objective: nested legacy
  dependencies: []
  status: PASS
  allocation:
    wall_clock_budget_minutes: 20
    agent_effort_budget_minutes: 20
    concurrency_quota: 1
  ledger_path: subprojects/SP-01-C1/ledger.yaml
  latest_report_path: null
  write_scope:
  - outputs/goal-graph-test/c
  evidence:
  - subprojects/SP-01/subprojects/SP-01-C1/reports/terra-review-r1.yaml
verification:
  form_checks: []
  intent_checks: []
  independent_verifier: null
  verdict: null
  evidence: []
recovery:
  failed_children: []
  escalations: []
reporting:
  report_to: goal-ledger.yaml
  latest_report: null
  next_report_trigger: STARTED
supersessions:
- superseded_at: '2026-12-03T04:52:10+00:00'
  node_id: SP-01-L02
  node_type: luna
  from_status: DRAFT
  reason: not needed
  impact: none
  evidence:
  - evidence-index.yaml
  superseded_by: null
  revision_from: 6
  revision_to: 7
''',
    'subprojects/SP-01/reports/terra-review-r1.yaml': '''schema_version: 1
review_id: r1
subproject_id: SP-01
seat: terra-verifier
actual_runtime_model: model-y
agent_id: check-3
author_agent_id: mgr-author
started_at: '2026-12-03T04:52:12+00:00'
ended_at: '2026-12-03T04:52:12+00:00'
verdict: PASS
form_checks:
- schema
intent_checks:
- outcome
evidence:
- ledger.yaml
''',
    'subprojects/SP-01/subprojects/SP-01-C1/ledger.yaml': '''schema_version: 1
revision: 0
identity:
  ledger_id: SP-01-C1
  parent_ledger_id: SP-01
  owner: terra
  role: terra
  depth: 2
contract:
  objective: nested legacy
  assumptions: []
  inputs: []
  outputs: []
  write_scope:
  - outputs/goal-graph-test/c
  forbidden_paths: []
  dependencies: []
  provides: []
schedule:
  phase: 0
  wall_clock_budget_minutes: 20
  agent_effort_budget_minutes: 20
  deadline_at: null
  checkpoint_interval_minutes: 15
  concurrency_quota: 1
  verification_reserve_minutes: 4
usage:
  wall_clock_elapsed_minutes: 0
  agent_effort_minutes: 0
  verification_effort_minutes: 0
  events: []
children: []
verification:
  form_checks: []
  intent_checks: []
  independent_verifier: null
  verdict: null
  evidence: []
recovery:
  failed_children: []
  escalations: []
reporting:
  report_to: @STATE@/G-20260101-legacy/subprojects/SP-01/ledger.yaml
  latest_report: null
  next_report_trigger: STARTED
''',
    'subprojects/SP-01/subprojects/SP-01-C1/reports/escalation.yaml': '''schema_version: 1
root_contract_field: terra_budget
observed: budget tight
decision_required: raise budget
evidence:
- ledger.yaml
requested_by: mgr-child
''',
    'subprojects/SP-01/subprojects/SP-01-C1/reports/terra-review-r1.yaml': '''schema_version: 1
review_id: r1
subproject_id: SP-01-C1
seat: terra-verifier
actual_runtime_model: model-y
agent_id: check-2
author_agent_id: mgr-child
started_at: '2026-12-03T04:52:11+00:00'
ended_at: '2026-12-03T04:52:11+00:00'
verdict: PASS
form_checks:
- schema
intent_checks:
- outcome
evidence:
- ledger.yaml
''',
    'subprojects/SP-01/tasks/SP-01-L01/attempts/001/attempt.yaml': '''schema_version: 1
task_id: SP-01-L01
attempt: 1
order_version: 1
order_path: tasks/SP-01-L01/orders/001.yaml
order_sha256: 9666df04b1e53844d5accd140300972c1716c87c098548df9f3f8a40402fa0fa
seat: luna-worker
assigned_agent_id: exec-1
actual_runtime_model: model-x
started_at: '2026-12-03T04:52:09+00:00'
''',
    'subprojects/SP-01/tasks/SP-01-L01/attempts/001/evidence.txt': '''evidence
''',
    'subprojects/SP-01/tasks/SP-01-L01/attempts/001/result.yaml': '''schema_version: 1
task_id: SP-01-L01
attempt: 1
order_version: 1
seat: luna-worker
actual_runtime_model: model-x
agent_id: exec-1
started_at: '2026-12-03T04:52:09+00:00'
ended_at: '2026-12-03T04:52:09+00:00'
verdict: PASS
outputs: []
evidence:
- evidence.txt
form_checks:
- schema
intent_checks:
- outcome
elapsed_minutes: 1
unresolved: []
''',
    'subprojects/SP-01/tasks/SP-01-L01/attempts/001/reviews/rv1.yaml': '''schema_version: 1
review_id: rv1
task_id: SP-01-L01
attempt: 1
seat: luna-verifier
actual_runtime_model: model-y
agent_id: check-1
author_agent_id: exec-1
started_at: '2026-12-03T04:52:09+00:00'
ended_at: '2026-12-03T04:52:09+00:00'
verdict: PASS
form_checks:
- schema
intent_checks:
- outcome
criteria:
- criterion_id: C1
  verdict: PASS
  evidence:
  - evidence.txt
evidence:
- evidence.txt
''',
    'subprojects/SP-01/tasks/SP-01-L01/orders/001.yaml': '''schema_version: 1
identity:
  task_id: SP-01-L01
  parent_ledger_id: SP-01
  issued_by: SP-01
  assigned_role: luna-worker
  order_version: 1
objective:
  measurable_outcome: produce a
  parent_criterion: a is valid
inputs:
  exact_paths: []
  required_records: []
scope:
  write_scope:
  - outputs/goal-graph-test/a.txt
  forbidden_paths: []
  allowed_tools: []
dependencies:
  required_passes: []
outputs:
  exact_paths:
  - outputs/goal-graph-test/a.txt
  required_schema: null
success_criteria:
- id: C1
  predicate: artifact is valid
  verification_command: ''
  evidence_path: evidence.txt
time_contract:
  mode: write-execute
  timebox_minutes: 15
  checkpoint_interval_minutes: 15
  deadline_at: null
  max_extension_count: 1
  timeout_action: STOP_AND_REPORT
execution_rules:
- Read every existing file before editing it.
- Do not edit outside write_scope.
- Do not create new objectives or dependencies.
- Record direct evidence for every checklist item.
- Stop and report on missing input, scope drift, or timeout.
- Do not revert edits made by other agents; accommodate concurrent changes.
return_contract:
  result_path: attempts/001/result.yaml
  required_verdicts:
  - PASS
  - FAIL
  - BLOCKED
  - INCONCLUSIVE
''',
    'subprojects/SP-01/tasks/SP-01-L02/orders/001.yaml': '''schema_version: 1
identity:
  task_id: SP-01-L02
  parent_ledger_id: SP-01
  issued_by: SP-01
  assigned_role: luna-worker
  order_version: 1
objective:
  measurable_outcome: produce b
  parent_criterion: b is valid
inputs:
  exact_paths: []
  required_records: []
scope:
  write_scope:
  - outputs/goal-graph-test/b.txt
  forbidden_paths: []
  allowed_tools: []
dependencies:
  required_passes: []
outputs:
  exact_paths:
  - outputs/goal-graph-test/b.txt
  required_schema: null
success_criteria:
- id: C1
  predicate: artifact is valid
  verification_command: ''
  evidence_path: evidence.txt
time_contract:
  mode: write-execute
  timebox_minutes: 5
  checkpoint_interval_minutes: 15
  deadline_at: null
  max_extension_count: 1
  timeout_action: STOP_AND_REPORT
execution_rules:
- Read every existing file before editing it.
- Do not edit outside write_scope.
- Do not create new objectives or dependencies.
- Record direct evidence for every checklist item.
- Stop and report on missing input, scope drift, or timeout.
- Do not revert edits made by other agents; accommodate concurrent changes.
return_contract:
  result_path: attempts/001/result.yaml
  required_verdicts:
  - PASS
  - FAIL
  - BLOCKED
  - INCONCLUSIVE
''',
}
