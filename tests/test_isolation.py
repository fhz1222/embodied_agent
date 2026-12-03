"""信息隔离的静态检查（方案第五节）。

Agent 侧代码（agent/、models/、mcp_server/，以及技能契约）不得导入特权模块。
Phase 2 会再加“扫描发给大模型的全部内容”的动态检查。
"""

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AGENT_SIDE = ["agent", "models", "mcp_server", "skills/contract.py", "skills/fake", "env/observation.py"]
PRIVILEGED = ("env.privileged", "env.libero_sim", "evaluator", "skills.scripted", "skills.teleport", "libero",
              "robosuite", "mujoco")


def _imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text())
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if node.level:                                   # 相对导入换成绝对包名
                pkg = path.relative_to(ROOT).parent.parts[: len(path.relative_to(ROOT).parent.parts) - node.level + 1]
                mod = ".".join([*pkg, mod] if mod else pkg)
            out.add(mod)
    return out


def _files(rel: str):
    p = ROOT / rel
    if p.is_file():
        yield p
    elif p.is_dir():
        yield from p.rglob("*.py")


def test_agent_side_does_not_import_privileged():
    bad = []
    for rel in AGENT_SIDE:
        for f in _files(rel):
            for m in _imports(f):
                if m.startswith(PRIVILEGED):
                    bad.append(f"{f.relative_to(ROOT)} imports {m}")
    assert not bad, "\n".join(bad)


def test_agent_view_exposes_no_simulator():
    from env.adapter import AgentView
    public = {n for n in dir(AgentView) if not n.startswith("_")}
    assert public == {"get_observation", "task"}
