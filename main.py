import os
import sys

# pygame 一 import 就会往终端打两行欢迎语，属于"噪音日志"，这里先关掉提示再导入。
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

from entrance import main

if __name__ == "__main__":
    sys.exit(main())
