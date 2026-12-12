"""Offline tests for the sandboxed tools and the ReAct loop."""
import pytest

from common.llm import FakeLLM, fake_tool_call
from p02_react_task_agent import tools
from p02_react_task_agent.agent import MAX_ERRORS_IN_A_ROW, MAX_STEPS, run
from p02_react_task_agent.tools import TOOLS, SandboxError, resolve_inside


@pytest.fixture(autouse=True)
def temp_output(tmp_path, monkeypatch):
    """Send every write to a temporary folder, so tests never touch the real output/."""
    monkeypatch.setattr(tools, "OUTPUT", tmp_path)
    return tmp_path


# ---------------------------------------------------------------- sandbox
@pytest.mark.parametrize("bad_path", ["../agent.py", "../../.env", "shop/../../tools.py", "..", ".env"])
def test_sandbox_refuses_paths_outside_or_secret(bad_path):
    with pytest.raises(SandboxError):
        resolve_inside(tools.WORKSPACE, bad_path)


def test_sandbox_refuses_absolute_paths():
    with pytest.raises(SandboxError, match="absolute"):
        resolve_inside(tools.WORKSPACE, str(tools.WORKSPACE / "README.md"))


def test_write_outside_output_is_an_error_for_the_model_not_a_crash():
    result = TOOLS.execute("write_file", '{"path": "../hacked.txt", "content": "x"}')
    assert "access denied" in result["error"]


# ---------------------------------------------------------------- tools
def test_search_finds_all_six_markers():
    todos = tools.search_text("TODO")["matches"]
    fixmes = tools.search_text("FIXME")["matches"]
    assert len(todos) == 5 and len(fixmes) == 1
    assert "shop/payments/refunds.py:5: # FIXME" in fixmes[0]


def test_read_file_numbers_lines():
    content = tools.read_file("shop/cart.py")["content"]
    assert content.startswith("1: ")


def test_list_dir_marks_folders():
    assert "shop/" in tools.list_dir(".")


def test_write_file_lands_in_output(temp_output):
    tools.write_file("report.md", "# hi")
    assert (temp_output / "report.md").read_text(encoding="utf-8") == "# hi"


# ---------------------------------------------------------------- the loop
def test_agent_explores_writes_and_answers(temp_output):
    llm = FakeLLM([
        fake_tool_call("search_text", thought="I will search for TODO markers first.", text="TODO"),
        fake_tool_call("write_file", path="todo_report.md", content="| file | line |"),
        "Wrote output/todo_report.md with 6 items.",
    ])
    result = run("make a TODO report", llm)
    assert result.stop_reason == "answered"
    assert result.tool_calls == ["search_text", "write_file"]
    assert (temp_output / "todo_report.md").exists()


def test_agent_stops_when_stuck_on_errors():
    llm = FakeLLM(responder=lambda *_: fake_tool_call("read_file", path="does/not/exist.py"))
    result = run("read a missing file forever", llm)
    assert result.stop_reason == "too_many_errors"
    assert len(result.tool_calls) == MAX_ERRORS_IN_A_ROW


def test_agent_stops_at_max_steps():
    llm = FakeLLM(responder=lambda *_: fake_tool_call("list_dir", path="."))  # succeeds, never finishes
    result = run("list forever", llm)
    assert result.stop_reason == "max_steps"
    assert len(llm.requests) == MAX_STEPS


def test_output_prefix_is_not_doubled(temp_output):
    """Regression (found by project 14): "output/report.md" used to land in output/output/report.md."""
    result = tools.write_file("output/report.md", "hi")
    assert (temp_output / "report.md").read_text() == "hi"
    assert not (temp_output / "output").exists()
    assert result["written"] == "output/report.md"
