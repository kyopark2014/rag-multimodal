import os

import skill


def _write_skill(root, name):
    d = os.path.join(root, name)
    os.makedirs(d)
    with open(os.path.join(d, "SKILL.md"), "w", encoding="utf-8") as f:
        f.write(f"---\nname: {name}\ndescription: {name} desc\n---\nbody\n")


def test_base_skills_dir_is_scanned_once(tmp_path, monkeypatch):
    root = str(tmp_path / "skills")
    os.makedirs(root)
    for n in ("a", "b", "c"):
        _write_skill(root, n)
    monkeypatch.setattr(skill, "SKILLS_DIR", root)
    if hasattr(skill, "USER_SKILLS_DIR"):
        monkeypatch.setattr(skill, "USER_SKILLS_DIR", str(tmp_path / "nouser"))
    monkeypatch.setattr(skill, "skill_managers", {})

    reads = []
    real = skill.SkillManager._parse_skill_md
    monkeypatch.setattr(
        skill.SkillManager,
        "_parse_skill_md",
        staticmethod(lambda path: (reads.append(path), real(path))[1]),
    )
    info = skill.get_skill_info(["a", "b", "c"])
    assert sorted(i["name"] for i in info) == ["a", "b", "c"]
    assert len(reads) == 3  # one read per SKILL.md, not two
    skill.get_skill_info(["a"])  # manager is reused
    assert len(reads) == 3
