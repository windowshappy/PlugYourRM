#!/usr/bin/env bash
# 一键启动 PlugYourRM
#
# 默认"安静启动"：终端里一行日志都不打（程序自己的日志默认也是关的），
# 但所有输出仍然写进下面这个文件，出问题时直接发它就行：
#     bash run.sh --log        # 打印日志文件路径
#     bash run.sh --verbose    # 终端里跟着滚动（等价 PYR_DEBUG=1 bash run.sh）
set -o pipefail

cd "$(dirname "$0")" || exit 1

LOG="${XDG_CACHE_HOME:-$HOME/.cache}/plugyourrm/run.log"
mkdir -p "$(dirname "$LOG")"

if [ "$1" = "--log" ]; then
  echo "$LOG"
  exit 0
fi

if [ "$1" = "--verbose" ] || [ "${PYR_DEBUG:-}" = "1" ]; then
  python3 main.py 2>&1 | tee "$LOG"
  exit "${PIPESTATUS[0]}"
fi

# 安静模式：只落盘，不回显
python3 main.py > "$LOG" 2>&1
exit $?
