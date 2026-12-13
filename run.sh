#!/usr/bin/env bash
# 一键启动 PlugYourRM（带启动自检）
#
# 为什么要有这个脚本：直接 `python3 main.py` 出问题时，终端里往往什么都看不到。
# 这里会把"显示环境 -> 加载实现 -> 初始化 pygame -> 选界面"每一步都打一行标记，
# 并且同时写一份日志，出问题时把日志发出来就能定位。
#
# 用法：
#   bash run.sh          # 正常启动
#   bash run.sh --log    # 只打印日志路径
set -o pipefail

cd "$(dirname "$0")" || exit 1

LOG="${XDG_CACHE_HOME:-$HOME/.cache}/plugyourrm/run.log"
mkdir -p "$(dirname "$LOG")"

if [ "$1" = "--log" ]; then
  echo "$LOG"
  exit 0
fi

echo "日志：$LOG"
echo "----------------------------------------"
python3 main.py 2>&1 | tee "$LOG"
code=${PIPESTATUS[0]}
echo "----------------------------------------"
echo "退出码：$code（日志已保存到 $LOG）"
