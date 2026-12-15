#!/bin/bash
# 双击运行：启动 FLAIR Lab 本地演示（macOS）。
cd "$(dirname "$0")" || exit 1
if [ ! -x ".venv/bin/python" ]; then
  echo "未找到 .venv/bin/python。请先在本目录执行："
  echo "  python3 -m venv .venv"
  echo "  .venv/bin/python -m pip install -r requirements.txt"
  read -r -p "按回车键退出..." _
  exit 1
fi
exec ".venv/bin/python" -m src serve --port "${PORT:-8765}"
