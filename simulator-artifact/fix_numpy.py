"""Replace NumPy aliases removed in NumPy 2 (int, float, bool) with the built-in types."""
import glob, re
for f in glob.glob("*.py") + glob.glob("exp/main/*.py"):
    s = open(f, encoding="utf-8").read()
    t = re.sub(r"\bnp\.int\b(?![_\d])", "int", s)
    t = re.sub(r"\bnp\.float\b(?![_\d])", "float", t)
    t = re.sub(r"\bnp\.bool\b(?![_\d])", "bool", t)
    if t != s:
        open(f, "w", encoding="utf-8").write(t)
        print("fixed", f)