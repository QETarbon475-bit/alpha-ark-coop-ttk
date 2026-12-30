"""Put the 复奏 co-op rules into an ArkHarness portable folder, or take them out again.

    runtime\\python.exe install.py <ArkHarness folder> [--remove]

Adds harness/adapters/fuzou.py and config/fuzou.json, and a marked block at the end of harness/adapters/alpha.py. The untouched
alpha.py is kept next to it as alpha.py.fuzou-backup. Nothing else is changed.
SPDX-License-Identifier: GPL-3.0-only
"""
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TESTED = "0.7.0"
BEGIN, END = "# >>> fuzou plugin >>>", "# <<< fuzou plugin <<<"
BLOCK = f'''

{BEGIN}
try:
    from . import fuzou
    fuzou.install(AlphaPolicy, predict)
except Exception as error:
    print(f"[复奏插件] 没有启用：{{error!r}}", flush=True)
{END}
'''
# What the block and fuzou.py rely on in alpha.py.
NEEDS = ("class AlphaPolicy:", "def predict(self, st, phase, **options):", "from .economy import", "return predict(self.net(st), st, phase, **options)")


class Problem(Exception):
    pass


def without_block(text):
    head, mark, rest = text.partition(BEGIN)
    if not mark:
        return text
    if END not in rest:
        raise Problem("alpha.py 里的插件标记不完整。请用 alpha.py.fuzou-backup 覆盖它，再重新安装。")
    return head.rstrip("\n") + "\n" + rest.partition(END)[2].lstrip("\n")


def main(root, remove=False):
    target = root / "harness/adapters/alpha.py"
    module, config, backup = target.with_name("fuzou.py"), root / "config/fuzou.json", target.with_name("alpha.py.fuzou-backup")
    if not target.is_file():
        raise Problem(f"这里不是 ArkHarness 的文件夹：{root}\n请把整个插件文件夹放进 ArkHarness 文件夹（和 ArkHarness.exe 放在一起）再运行。")
    text = target.read_bytes().decode("utf-8")
    newline = "\r\n" if "\r\n" in text else "\n"
    clean = without_block(text.replace("\r\n", "\n"))
    if remove:
        if BEGIN in text:
            write(target, clean, newline)
        for path in (module, backup):
            path.unlink(missing_ok=True)
        print("已卸载。config\\fuzou.json 是你的设置，保留着，不需要可以自己删掉。")
        return
    version = "?"
    if (root / "version.json").is_file():
        version = json.loads((root / "version.json").read_text(encoding="utf-8")).get("version", "?")
    if missing := [need for need in NEEDS if need not in clean]:
        raise Problem(f"这个版本（{version}）的 alpha.py 和插件对不上，没有做任何改动。缺少：{missing[0]}")
    if version != TESTED:
        print(f"注意：插件是按 ArkHarness {TESTED} 写的，你的版本是 {version}。接口对得上，会继续安装，先打一局观察。")
    write(backup, clean, newline)
    shutil.copyfile(HERE / "fuzou.py", module)
    config.parent.mkdir(exist_ok=True)
    if not config.exists():
        shutil.copyfile(HERE / "fuzou.json", config)
    write(target, clean.rstrip("\n") + "\n" + BLOCK, newline)
    compile(target.read_text(encoding="utf-8"), str(target), "exec")
    print("安装完成。重新开始一局联合模拟，运行日志里出现“[复奏插件] … 已启用”就是生效了。")
    if not (root / "models/alpha-ark/econ-v0.3.2").is_file():
        print("提醒：没找到 models\\alpha-ark\\econ-v0.3.2，插件会改用启动器里选的模型。")


def write(path, text, newline):
    """Replace the file in one step, so that a failure leaves the old one."""
    fresh = path.with_name(path.name + ".tmp")
    fresh.write_bytes(text.replace("\n", newline).encode("utf-8"))
    fresh.replace(path)


if __name__ == "__main__":
    arguments = [a for a in sys.argv[1:] if a != "--remove"]
    try:
        main(Path(arguments[0] if arguments else HERE.parent).resolve(), "--remove" in sys.argv)
    except (Problem, OSError, ValueError, SyntaxError) as error:
        print(f"没有成功：{error}")
        sys.exit(1)
