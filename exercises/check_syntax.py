#!/usr/bin/env python3
"""
验证所有练习文件的语法正确性
"""
import ast
import sys
from pathlib import Path


def check_syntax(filepath):
    """检查 Python 文件语法"""
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            code = f.read()
        ast.parse(code)
        return True, None
    except SyntaxError as e:
        return False, str(e)


def main():
    exercises_dir = Path(__file__).parent
    py_files = sorted(exercises_dir.glob('[0-9]*.py'))

    print(f"检查 {len(py_files)} 个练习文件的语法...\n")

    errors = []
    for filepath in py_files:
        success, error = check_syntax(filepath)
        if success:
            print(f"[OK] {filepath.name}")
        else:
            print(f"[ERROR] {filepath.name}: {error}")
            errors.append((filepath.name, error))

    print(f"\n{'='*60}")
    if errors:
        print(f"发现 {len(errors)} 个错误：")
        for name, error in errors:
            print(f"  - {name}: {error}")
        sys.exit(1)
    else:
        print(f"所有 {len(py_files)} 个文件语法检查通过！")
        sys.exit(0)


if __name__ == '__main__':
    main()
